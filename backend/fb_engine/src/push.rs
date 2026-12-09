//! push.py: body contacts with mass and momentum, bracing, the shoulder lean, pushed off the ball.
//! (STATS are measurement only and left out.)

use crate::consts::constants::{BODY_PASSES, BODY_RADIUS, BODY_REACH_HEIGHT};
use crate::consts::push::*;
use crate::models::{BallState, GameState, Position};
use crate::num::*;
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub fn mass(strength: f64) -> f64 {
    1.0 + PUSH_MASS_SPAN * (strength - 50.0) / 100.0
}

/// front_of: the way the carrier's front is (his facing, else toward the ball, else his run).
fn front_of(st: &GameState, i: usize) -> Option<V2> {
    let p = &st.players[i];
    if crate::consts::kinematics::FACING {
        if let Some(f) = p.facing {
            return Some(f);
        }
    }
    let v = sub(st.ball.pos, sub(p.pos, p.velocity));
    let n = crt::c_hypot(v[0], v[1]);
    if n > 0.05 {
        return Some(div(v, n));
    }
    let n = crt::c_hypot(p.velocity[0], p.velocity[1]);
    if n > 1e-6 { Some(div(p.velocity, n)) } else { None }
}

#[inline]
fn side_of(facing: Option<V2>, toward: V2) -> f64 {
    match facing {
        None => 0.0,
        Some(f) => dot2(f, toward),
    }
}

#[inline]
fn brace(c: f64) -> f64 {
    1.0 + PUSH_BRACE_BACK * py_max(0.0, -c)
}

fn carrier_id(st: &GameState) -> Option<i64> {
    if st.ball.owner_id.is_some() {
        return st.ball.owner_id;
    }
    if st.ball.state == BallState::InDribble {
        return st.ball.last_dribbler_id;
    }
    None
}

/// The pairs (i < j) closer than `limit`, in np.nonzero(np.triu(...)) order (row by row).
fn close_pairs(pos: &[V2], limit: f64) -> Vec<(usize, usize)> {
    let n = pos.len();
    let mut out = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let g = sub(pos[i], pos[j]);
            if crt::c_hypot(g[0], g[1]) < limit {
                out.push((i, j));
            }
        }
    }
    out
}

/// resolve(state): physics.resolve_bodies with masses, bracing, the lean and the release.
pub fn resolve(st: &mut GameState) {
    let n_pl = st.players.len();
    let mut pos: Vec<V2> = st.players.iter().map(|p| p.pos).collect();
    let mut vel: Vec<V2> = st.players.iter().map(|p| p.velocity).collect();
    let before = vel.clone();
    let m: Vec<f64> = st.players.iter().map(|p| mass(p.strength)).collect();
    let cid = carrier_id(st);
    let is_carrier: Vec<bool> = st.players.iter().map(|p| Some(p.player_id) == cid).collect();
    let facing: Vec<Option<V2>> = (0..n_pl).map(|i| if is_carrier[i] { front_of(st, i) } else { None }).collect();
    let mut knocked = vec![0.0f64; n_pl];
    let two_r = 2.0 * BODY_RADIUS;
    let mut touched = false;
    let eff = |i: usize, toward: V2| -> f64 {
        let c = if is_carrier[i] { side_of(facing[i], toward) } else { 0.0 };
        m[i] * (if is_carrier[i] { brace(c) } else { 1.0 })
    };
    for _ in 0..BODY_PASSES {
        let pairs = close_pairs(&pos, two_r);
        if pairs.is_empty() {
            break;
        }
        touched = true;
        for (i, j) in pairs {
            let d = sub(pos[i], pos[j]);
            let n = crt::c_hypot(d[0], d[1]);
            if n >= two_r {
                continue;
            }
            let u = if n < 1e-9 {
                if st.players[i].player_id < st.players[j].player_id { [1.0, 0.0] } else { [-1.0, 0.0] }
            } else {
                div(d, n)
            };
            let mi = eff(i, neg(u));
            let mj = eff(j, u);
            let share_i = mj / (mi + mj);
            let overlap = two_r - n;
            pos[i] = add(pos[i], mul(mul(u, overlap), share_i));
            pos[j] = sub(pos[j], mul(mul(u, overlap), 1.0 - share_i));
            let rel = sub(vel[i], vel[j]);
            let closing = dot2(rel, u);
            if closing < 0.0 {
                let mred = mi * mj / (mi + mj);
                let jn = -closing * mred;
                vel[i] = add(vel[i], mul(u, jn / mi));
                vel[j] = sub(vel[j], mul(u, jn / mj));
                knocked[i] += jn / mi;
                knocked[j] += jn / mj;
                let tang = sub(rel, mul(u, closing));
                let tn = crt::c_hypot(tang[0], tang[1]);
                if tn > 1e-9 && PUSH_FRICTION > 0.0 {
                    let jt = py_min(PUSH_FRICTION * jn, tn * mred);
                    let t = div(tang, tn);
                    vel[i] = sub(vel[i], mul(t, jt / mi));
                    vel[j] = add(vel[j], mul(t, jt / mj));
                }
            }
        }
    }
    let pushers: Vec<(i64, i64)> = st.push_intents.clone();
    let low = st.ball.height <= BODY_REACH_HEIGHT;
    if PUSH_LEAN > 0.0 && (low || !pushers.is_empty()) {
        let pairs = close_pairs(&pos, two_r + PUSH_LEAN_GAP);
        for (i, j) in pairs {
            if st.players[i].team_id == st.players[j].team_id {
                continue;
            }
            let (pi, pj) = (st.players[i].player_id, st.players[j].player_id);
            let i_pushes = pushers.contains(&(pi, pj));
            let j_pushes = pushers.contains(&(pj, pi));
            if !(i_pushes || j_pushes) {
                let mid = div(add(pos[i], pos[j]), 2.0);
                let g = sub(st.ball.pos, mid);
                if !low || crt::c_hypot(g[0], g[1]) > PUSH_LEAN_BALL {
                    continue;
                }
            }
            if st.players[i].position == Position::GK || st.players[j].position == Position::GK {
                continue;
            }
            let d = sub(pos[i], pos[j]);
            let n = crt::c_hypot(d[0], d[1]);
            if n < 1e-9 {
                continue;
            }
            let u = div(d, n);
            let mut mi = eff(i, neg(u));
            let mut mj = eff(j, u);
            mi *= if i_pushes { INTENT_BRACE } else { 1.0 };
            mj *= if j_pushes { INTENT_BRACE } else { 1.0 };
            let net = PUSH_LEAN * (mj - mi) / (mi + mj);
            if net.abs() < 1e-9 {
                continue;
            }
            let (loser, winner, away) = if net > 0.0 { (i, j, u) } else { (j, i, neg(u)) };
            let step = net.abs();
            vel[loser] = add(vel[loser], mul(away, step));
            pos[loser] = add(pos[loser], mul(away, step));
            vel[winner] = add(vel[winner], mul(away, 0.5 * step));
            pos[winner] = add(pos[winner], mul(away, 0.5 * step));
            knocked[loser] += step;
            touched = true;
        }
    }
    if touched {
        for (k, p) in st.players.iter_mut().enumerate() {
            p.pos = pos[k];
            p.velocity = vel[k];
        }
    }
    for (k, p) in st.players.iter_mut().enumerate() {
        p.push_load = p.push_load * PUSH_LOAD_DECAY + knocked[k];
    }
    if st.restart_setup.is_some() || cid.is_none() {
        return;
    }
    let Some(k) = st.idx(cid.unwrap()) else { return };
    if st.players[k].position == Position::GK || st.players[k].push_load < PUSH_RELEASE {
        return;
    }
    if st.ball.owner_id == Some(st.players[k].player_id) {
        release(st, k, before[k]);
    } else {
        st.players[k].push_load = 0.0;
        st.ball.no_capture_id = Some(st.players[k].player_id);
        st.ball.no_capture_until = st.ball.no_capture_until.max(st.tick + PUSH_RELEASE_LOCKOUT);
    }
}

/// _release: the ball goes on as it was going with him; he is off it.
fn release(st: &mut GameState, k: usize, carried: V2) {
    let (tid, pid) = (st.players[k].team_id, st.players[k].player_id);
    let o = &mut st.players[k];
    o.has_ball = false;
    o.push_load = 0.0;
    o.hold_ticks = 0;
    o.first_touch_speed = 0.0;
    o.first_touch_velocity = None;
    o.first_touch_height = 0.0;
    let tick = st.tick;
    let b = &mut st.ball;
    b.owner_id = None;
    b.velocity = carried;
    let speed = crt::c_hypot(carried[0], carried[1]);
    b.state = if speed > 1e-9 { BallState::InPass } else { BallState::Stationary };
    b.last_toucher_team_id = Some(tid);
    b.last_passer_id = None;
    b.intended_receiver_id = None;
    b.is_cross = false;
    b.no_capture_id = Some(pid);
    b.no_capture_until = tick + PUSH_RELEASE_LOCKOUT;
    st.ball_prev_pos = None;
}

/// push_resolve(state): push.resolve on the canonical state; the state back.
#[pyfunction]
fn push_resolve<'py>(py: Python<'py>, d: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let mut st = crate::bridge::load(d)?;
    resolve(&mut st);
    crate::bridge::dump(py, &st)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(push_resolve, m)?)?;
    Ok(())
}
