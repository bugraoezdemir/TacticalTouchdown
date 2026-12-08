//! decisions/push_intent.py: pushing on purpose -- a box-out on a pass about to arrive, a screen on a runner's
//! marker.  Rewrites the pushers' actions in the tick's action list.  (STATS/EPISODES are measurement only.)

use crate::actions::{Action, OffBallAction};
use crate::consts::constants::BODY_RADIUS;
use crate::consts::decisions_push_intent::*;
use crate::models::{BallState, GameState, Position};
use crate::num::*;

const CONTACT: f64 = 2.0 * BODY_RADIUS + 0.02;

#[inline]
fn unit(v: V2) -> Option<V2> {
    let n = crt::c_hypot(v[0], v[1]);
    if n > 1e-9 { Some(div(v, n)) } else { None }
}

#[inline]
fn hyp(v: V2) -> f64 {
    crt::c_hypot(v[0], v[1])
}

/// decide: who pushes whom this tick ((pusher id, pushed id) in insertion order); rewrites the pushers' actions.
/// `actions[i]` is player i's action (state.players order).
pub fn decide(st: &GameState, actions: &mut [Action]) -> Vec<(i64, i64)> {
    let mut intents: Vec<(i64, i64)> = Vec::new();
    let mut busy: Vec<i64> = Vec::new();
    box_out(st, actions, &mut intents, &mut busy);
    screens(st, actions, &mut intents, &mut busy);
    intents
}

fn set_intent(intents: &mut Vec<(i64, i64)>, k: i64, v: i64) {
    match intents.iter_mut().find(|(a, _)| *a == k) {
        Some(e) => e.1 = v,
        None => intents.push((k, v)),
    }
}

fn box_out(st: &GameState, actions: &mut [Action], intents: &mut Vec<(i64, i64)>, busy: &mut Vec<i64>) {
    let b = &st.ball;
    if b.owner_id.is_some() || b.state != BallState::InPass || b.intended_receiver_id.is_none() || b.pass_target.is_none() {
        return;
    }
    let Some(ri) = st.idx(b.intended_receiver_id.unwrap()) else { return };
    let r = &st.players[ri];
    let speed = hyp(b.velocity);
    if speed < 1e-6 {
        return;
    }
    let arrival = b.pass_target.unwrap();
    if hyp(sub(arrival, b.pos)) / speed > BOX_HORIZON_TICKS as f64 {
        return;
    }
    let to_spot = sub(arrival, r.pos);
    let way = if hyp(to_spot) > 1.0 { unit(to_spot) } else { unit(sub(b.pos, r.pos)) };
    let Some(way) = way else { return };
    let spot = add(r.pos, mul(way, CONTACT));
    let mut best: Option<(f64, usize)> = None;
    for (di, d) in st.players.iter().enumerate() {
        if d.team_id == r.team_id || d.position == Position::GK {
            continue;
        }
        match &actions[di] {
            Action::Off(a) if !a.through && !a.dive => {}
            _ => continue,
        }
        if hyp(sub(d.pos, r.pos)) > BOX_RANGE {
            continue;
        }
        let reach = hyp(sub(d.pos, spot));
        if reach > BOX_REACH {
            continue;
        }
        if best.is_none() || reach < best.unwrap().0 {
            best = Some((reach, di));
        }
    }
    let Some((_, di)) = best else { return };
    let mut a = OffBallAction::to(spot, true);
    a.press_velocity = Some(r.velocity);
    a.marking_id = Some(r.player_id);
    actions[di] = Action::Off(a);
    set_intent(intents, st.players[di].player_id, r.player_id);
    busy.extend([st.players[di].player_id, r.player_id]);
}

fn screens(st: &GameState, actions: &mut [Action], intents: &mut Vec<(i64, i64)>, busy: &mut Vec<i64>) {
    let (tid, owner) = crate::runs::team_in_possession(st);
    let Some(tid) = tid else { return };
    let b = &st.ball;
    let opponents: Vec<usize> = (0..st.players.len())
        .filter(|&o| st.players[o].team_id != tid && st.players[o].position != Position::GK)
        .collect();
    for ri in st.team(tid).players.clone() {
        let runner = &st.players[ri];
        if busy.contains(&runner.player_id) || crate::runs::calling_spot(st, ri).is_none() {
            continue;
        }
        let mut marker = opponents.iter().copied().find(|&o| st.players[o].marking_id == Some(runner.player_id));
        if marker.is_none() {
            let mut best: Option<(f64, usize)> = None;
            for &o in &opponents {
                let d = hyp(sub(st.players[o].pos, runner.pos));
                if d <= SCREEN_MARKER_RANGE && (best.is_none() || d < best.unwrap().0) {
                    best = Some((d, o));
                }
            }
            marker = best.map(|x| x.1);
        }
        let Some(mi) = marker else { continue };
        let m = &st.players[mi];
        if busy.contains(&m.player_id) {
            continue;
        }
        if hyp(sub(m.pos, runner.pos)) > SCREEN_MARKER_RANGE {
            continue;
        }
        let Some(way) = unit(sub(add(runner.pos, mul(runner.velocity, 15.0)), m.pos)) else { continue };
        let spot = add(m.pos, mul(way, CONTACT));
        let mut best: Option<(f64, usize)> = None;
        for ai in st.team(tid).players.clone() {
            let a = &st.players[ai];
            if ai == ri || a.position == Position::GK || a.has_ball || busy.contains(&a.player_id) {
                continue;
            }
            if owner == Some(ai) {
                continue;
            }
            if b.intended_receiver_id == Some(a.player_id) || crate::runs::calling_spot(st, ai).is_some() {
                continue;
            }
            if b.state == BallState::InDribble && b.last_dribbler_id == Some(a.player_id) {
                continue;
            }
            match &actions[ai] {
                Action::Off(x) if !x.through => {}
                _ => continue,
            }
            if hyp(sub(a.pos, m.pos)) > SCREEN_RANGE {
                continue;
            }
            let reach = hyp(sub(a.pos, spot));
            if reach > SCREEN_REACH {
                continue;
            }
            if best.is_none() || reach < best.unwrap().0 {
                best = Some((reach, ai));
            }
        }
        let Some((_, ai)) = best else { continue };
        let mut act = OffBallAction::to(spot, true);
        act.press_velocity = Some(m.velocity);
        actions[ai] = Action::Off(act);
        set_intent(intents, st.players[ai].player_id, m.player_id);
        busy.extend([st.players[ai].player_id, m.player_id, runner.player_id]);
    }
}

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// push_intent_op(mid, actions_pre) -> (intents, [[player_id, action dict]] after the rewrite, in the given order).
#[pyfunction]
fn push_intent_op<'py>(py: Python<'py>, mid: &Bound<'py, PyDict>, actions: &Bound<'py, PyList>)
                       -> PyResult<(Vec<(i64, i64)>, Bound<'py, PyList>)> {
    let st = crate::bridge::load(mid)?;
    let mut order = Vec::new();
    let mut acts: Vec<Option<Action>> = vec![None; st.players.len()];
    for x in actions.iter() {
        let row: Vec<Bound<'py, PyAny>> = x.extract()?;
        let pid: i64 = row[0].extract()?;
        let i = st.idx(pid).unwrap();
        acts[i] = Some(crate::actions::load(&row[1].clone().cast_into::<PyDict>()?)?);
        order.push(i);
    }
    let mut acts: Vec<Action> = acts.into_iter().map(|a| a.unwrap()).collect();
    let intents = decide(&st, &mut acts);
    let out = PyList::empty(py);
    for i in order {
        let d = crate::actions::dump(py, &acts[i])?;
        out.append(PyList::new(py, [st.players[i].player_id.into_pyobject(py)?.into_any(), d.into_any()])?)?;
    }
    Ok((intents, out))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(push_intent_op, m)?)?;
    Ok(())
}
