//! restart_runs.py: goal kicks and throw-ins taken on the run.

use crate::consts::constants::*;
use crate::consts::restart_runs::*;
use crate::models::{BallState, GameState, Position, RestartSetup};
use crate::num::*;
use pyo3::prelude::*;

/// THROW_OFFER_SPOTS: ((10.0, 3.0), (0.0, 11.0)) -- a nested tuple, so not in the generated consts.
pub const THROW_OFFER_SPOTS: [(f64, f64); 2] = [(10.0, 3.0), (0.0, 11.0)];

/// The rules of 2026-12-02 (GameState.rules_restart; restart_runs.py): free kicks (kind "offside") and corners set up
/// on the run as throw-ins are; the opponents keep keep_m(kind) from the ball; played only once none is inside and,
/// at a free kick or a corner, RESTART_PREP_TICKS after the whistle.
pub const FREE_KICK_KEEP_M: f64 = 9.15;
pub const THROW_KEEP_M: f64 = 3.0;
pub const RESTART_PREP_TICKS: i64 = 60;

/// SET_KINDS: set up like a throw-in.
pub fn set_kind(kind: &str) -> bool {
    kind == "throw_in" || kind == "offside" || kind == "corner"
}

/// keep_m: how far the opponents keep from the ball at a restart of this kind.
pub fn keep_m(st: &GameState, kind: &str) -> f64 {
    if !st.rules_restart {
        return THROW_DISTANCE_M;
    }
    if kind == "throw_in" { THROW_KEEP_M } else { FREE_KICK_KEEP_M }
}

/// too_close: the opponents inside keep_m of the ball (player indices, squad order).
pub fn too_close(st: &GameState, setup: &RestartSetup) -> Vec<usize> {
    let r = keep_m(st, &setup.kind);
    (0..st.players.len())
        .filter(|&o| {
            let p = &st.players[o];
            if p.team_id == setup.team_id {
                return false;
            }
            let g = sub(p.pos, setup.spot);
            crt::c_hypot(g[0], g[1]) < r
        })
        .collect()
}

/// move_out: the safety valve -- everyone still inside keep_m set just outside it, straight away from the ball.
pub fn move_out(st: &mut GameState, setup: &RestartSetup) {
    let r = keep_m(st, &setup.kind) + 0.1;
    let dir = st.team(setup.team_id).direction as f64;
    for o in too_close(st, setup) {
        let way = sub(st.players[o].pos, setup.spot);
        let d = crt::c_hypot(way[0], way[1]);
        let u = if d > 1e-9 { div(way, d) } else { [-dir, 0.0] };
        let q = add(setup.spot, mul(u, r));
        st.players[o].pos = [np_clip(q[0], 0.0, PITCH_LENGTH), np_clip(q[1], 0.0, PITCH_WIDTH)];
        st.players[o].velocity = [0.0, 0.0];
    }
}

/// begin: the whistle -- the ball dead at `spot`, nobody has it; from the end of the beat everyone runs.
pub fn begin(st: &mut GameState, kind: &str, team_id: i64, taker: usize, spot: V2, goal_x: Option<f64>) {
    for p in st.players.iter_mut() {
        p.has_ball = false;
        p.attack_call = None;
        p.last_off_ball_target = None;
    }
    let b = &mut st.ball;
    b.owner_id = None;
    b.pos = spot;
    b.velocity = [0.0, 0.0];
    b.state = BallState::Stationary;
    b.ground();
    b.is_cross = false;
    b.restart_taker_id = None;
    b.restart_kind = None;
    st.restart_setup = Some(RestartSetup {
        kind: kind.to_string(), team_id, taker_id: st.players[taker].player_id, spot, started_tick: st.tick, goal_x,
        ready_tick: None, arrived_tick: None,
    });
}

/// targets: where everyone runs to this tick ({player_id: target} in squad order, home first).
/// `shape_anchor(state, player idx, team id)` is off_ball._shape_anchor (a throw-in's other players).
pub fn targets(st: &mut GameState, shape_anchor: &mut dyn FnMut(&mut GameState, usize, i64) -> V2) -> Vec<(i64, V2)> {
    let setup = st.restart_setup.clone().expect("no restart set-up");
    let mut out = Vec::new();
    let offers = if setup.kind == "throw_in" && THROW_OFFER { offer_targets(st, &setup) } else { Vec::new() };
    for tid in [st.home.team_id, st.away.team_id] {
        let line = if setup.kind == "goal_kick" { Some(crate::offside::offside_line(st, st.team(tid))) } else { None };
        let dir = st.team(tid).direction as f64;
        for p in st.squad(tid) {
            let pid = st.players[p].player_id;
            if pid == setup.taker_id {
                out.push((pid, setup.spot));
                continue;
            }
            if let Some((_, s)) = offers.iter().find(|(id, _)| *id == pid) {
                out.push((pid, *s));
                continue;
            }
            if set_kind(&setup.kind) {
                let a = shape_anchor(st, p, tid);
                out.push((pid, a));
                continue;
            }
            let line = line.unwrap();
            let mut t = st.players[p].assigned_pos;
            if (t[0] - line) * dir > 0.0 {
                t[0] = line;
            }
            if tid != setup.team_id {
                t = out_of_box(t, setup.goal_x.unwrap());
            }
            out.push((pid, t));
        }
    }
    out
}

/// offer_targets: a throw-in's team-mates who come to offer and where.
pub fn offer_targets(st: &GameState, setup: &RestartSetup) -> Vec<(i64, V2)> {
    let team = st.team(setup.team_id);
    let up = team.direction as f64;
    let inward = if setup.spot[1] < PITCH_WIDTH / 2.0 { 1.0 } else { -1.0 };
    let mut free: Vec<usize> = team
        .players
        .iter()
        .copied()
        .filter(|&p| st.players[p].player_id != setup.taker_id && st.players[p].position != Position::GK)
        .collect();
    let mut out = Vec::new();
    for (along, inn) in THROW_OFFER_SPOTS {
        let spot = [setup.spot[0] + along * up, setup.spot[1] + inn * inward];
        let spot = [np_clip(spot[0], 1.0, PITCH_LENGTH - 1.0), np_clip(spot[1], 1.0, PITCH_WIDTH - 1.0)];
        if free.is_empty() {
            break;
        }
        let dist = |q: usize| {
            let g = sub(st.players[q].pos, spot);
            crt::c_hypot(g[0], g[1])
        };
        let mut bi = 0;
        let mut bd = dist(free[0]);
        for (k, &q) in free.iter().enumerate().skip(1) {
            let d = dist(q);
            if d < bd {
                bd = d;
                bi = k;
            }
        }
        let p = free.remove(bi);
        out.push((st.players[p].player_id, spot));
    }
    out
}

/// throw_option: a team-mate within THROW_MAX_M of the throw with no opponent within THROW_FREE_M of him?
pub fn throw_option(st: &GameState, setup: &RestartSetup) -> bool {
    let opps: Vec<usize> = (0..st.players.len()).filter(|&o| st.players[o].team_id != setup.team_id).collect();
    for &p in &st.team(setup.team_id).players {
        let pl = &st.players[p];
        if pl.player_id == setup.taker_id || pl.position == Position::GK {
            continue;
        }
        let g = sub(pl.pos, setup.spot);
        if crt::c_hypot(g[0], g[1]) > THROW_MAX_M {
            continue;
        }
        if opps.iter().all(|&o| {
            let g = sub(st.players[o].pos, pl.pos);
            crt::c_hypot(g[0], g[1]) >= THROW_FREE_M
        }) {
            return true;
        }
    }
    false
}

/// safe: may the taker play it? (sets arrived_tick on the state's set-up, as Python does)
pub fn safe(st: &mut GameState) -> bool {
    let kind = st.restart_setup.as_ref().unwrap().kind.clone();
    if st.rules_restart && set_kind(&kind) {
        let setup = st.restart_setup.clone().unwrap();
        if !too_close(st, &setup).is_empty() {
            return false;
        }
        if kind != "throw_in" && st.tick - setup.started_tick < RESTART_PREP_TICKS {
            return false;
        }
    }
    if kind == "throw_in" && THROW_OFFER {
        let tick = st.tick;
        let setup = st.restart_setup.as_mut().unwrap();
        if setup.arrived_tick.is_none() {
            setup.arrived_tick = Some(tick);
        }
        let setup = st.restart_setup.clone().unwrap();
        return throw_option(st, &setup) || st.tick - setup.arrived_tick.unwrap() >= THROW_WAIT_TICKS;
    }
    if kind != "goal_kick" {
        return true;
    }
    let setup = st.restart_setup.as_ref().unwrap();
    let gx = setup.goal_x.unwrap();
    !st.players.iter().any(|p| p.team_id != setup.team_id && crate::physics::in_penalty_area(p.pos, gx))
}

/// go_live: he plays it -- on the ball, facing into the pitch, play is on.
pub fn go_live(st: &mut GameState, forced: bool) {
    let setup = st.restart_setup.clone().unwrap();
    let taker = st.idx(setup.taker_id).unwrap();
    if forced && setup.kind == "goal_kick" {
        crate::physics::clear_opponents_from_box(st, setup.team_id, setup.goal_x.unwrap());
    }
    if forced && st.rules_restart && set_kind(&setup.kind) {
        move_out(st, &setup);
    }
    let dir = st.team(setup.team_id).direction as f64;
    let t = &mut st.players[taker];
    t.pos = setup.spot;
    t.velocity = [0.0, 0.0];
    t.prev_move_target = None;
    if crate::consts::kinematics::FACING {
        t.facing = Some(if setup.kind == "goal_kick" || setup.kind == "offside" {
            [dir, 0.0]
        } else {
            [0.0, if setup.spot[1] < PITCH_WIDTH / 2.0 { 1.0 } else { -1.0 }]
        });
    }
    crate::physics::give_possession(st, Some(taker));
    crate::physics::mark_restart_taker(st, Some(taker), &setup.kind);
    st.ball.pos = setup.spot;
    st.restart_setup = None;
    st.restart_waits.push((setup.kind.clone(), st.tick - setup.started_tick, forced));
}

/// out_of_box: `pos` moved just outside the penalty area at `goal_x`, the shortest way.
pub fn out_of_box(pos: V2, goal_x: f64) -> V2 {
    let depth = (pos[0] - goal_x).abs();
    let inside = depth <= PENALTY_AREA_DEPTH + BOX_CLEARANCE
        && PENALTY_AREA_TOP - BOX_CLEARANCE <= pos[1]
        && pos[1] <= PENALTY_AREA_BOTTOM + BOX_CLEARANCE;
    if !inside {
        return pos;
    }
    let edge_x = if goal_x < PITCH_LENGTH / 2.0 {
        goal_x + PENALTY_AREA_DEPTH + BOX_CLEARANCE
    } else {
        goal_x - PENALTY_AREA_DEPTH - BOX_CLEARANCE
    };
    let out_x = (pos[0] - edge_x).abs();
    let top_gap = (pos[1] - (PENALTY_AREA_TOP - BOX_CLEARANCE)).abs();
    let bottom_gap = (pos[1] - (PENALTY_AREA_BOTTOM + BOX_CLEARANCE)).abs();
    let moved = if out_x <= py_min(top_gap, bottom_gap) {
        [edge_x, pos[1]]
    } else if top_gap <= bottom_gap {
        [pos[0], PENALTY_AREA_TOP - BOX_CLEARANCE]
    } else {
        [pos[0], PENALTY_AREA_BOTTOM + BOX_CLEARANCE]
    };
    [np_clip(moved[0], 0.0, PITCH_LENGTH), np_clip(moved[1], 0.0, PITCH_WIDTH)]
}

pub fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
