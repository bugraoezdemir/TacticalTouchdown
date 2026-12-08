//! signals.py: runway signals and attack calls (clear / expire / emit, the join runs and the JoinPlan).
//!
//! Private copies of two helpers from offside.py (`offside_line`, `onside_limit`), so that `join_spot_now` stands
//! alone; Python's tick_cache for offside_line gives the same value within a decision phase, so it is not kept.

use crate::consts::constants::{
    ATTACK_CALL_MAX_TICKS, JOIN_ARRIVE_M, JOIN_CLOSE_MIN_M, JOIN_CLOSE_TICKS, JOIN_COOLDOWN_TICKS, JOIN_VIA_ARRIVE_M,
    PITCH_LENGTH, RUNWAY_SIGNAL_MAX_TICKS, TOUCHLINE_MARGIN,
};
use crate::consts::signals::JOIN;
use crate::models::{AttackCall, GameState, RunwaySignal};
use crate::num::{dot2, py_hypot, py_max, py_min, V2};
use crate::tunables::{ci, mind_of};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// JoinPlan: the carrier's runs this tick ((player id, spot), ...) to be sent, every other run of his team dropped;
/// None when he did not judge them this tick.
#[derive(Clone, Debug, PartialEq)]
pub struct JoinPlan {
    pub runs: Option<Vec<(i64, V2)>>,
}

/// clear_all_signals(state): expire runway signals that have had their decision pass.
pub fn clear_all_signals(state: &mut GameState) {
    let ball_is_owned = state.ball.owner_id.is_some();
    let tick = state.tick;
    for p in state.players.iter_mut() {
        let age = match &p.runway_signal {
            None => continue,
            Some(sig) => tick - sig.emitted_tick,
        };
        if age < 1 {
            continue;
        }
        if ball_is_owned || (age as f64) > RUNWAY_SIGNAL_MAX_TICKS {
            p.runway_signal = None;
        }
    }
}

/// state.get_ball_owner(): the owner's index, None without an owner (or an unknown id)
fn ball_owner(state: &GameState) -> Option<usize> {
    state.ball.owner_id.and_then(|id| state.idx(id))
}

/// offside._offside_line(state, team)
fn offside_line(state: &GameState, team_id: i64) -> f64 {
    let team = state.team(team_id);
    let opp = if state.home.team_id == team_id { &state.away } else { &state.home };
    if opp.players.len() < 2 {
        return if team.direction == 1 { PITCH_LENGTH } else { 0.0 };
    }
    let mut xs: Vec<f64> = opp.players.iter().map(|&i| state.players[i].pos[0]).collect();
    if team.direction == 1 {
        xs.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal)); // reverse=True, stable
    } else {
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    }
    let second_last = xs[1];
    let half = PITCH_LENGTH / 2.0;
    if team.direction == 1 { py_max(second_last, half) } else { py_min(second_last, half) }
}

/// offside.onside_limit(state, team)
fn onside_limit(state: &GameState, team_id: i64) -> f64 {
    let ball_x = state.ball.pos[0];
    let line = offside_line(state, team_id);
    if state.team(team_id).direction == 1 { py_max(line, ball_x) } else { py_min(line, ball_x) }
}

/// expire_attack_calls(state): end the attack when the move ends.
pub fn expire_attack_calls(state: &mut GameState) {
    let owner = ball_owner(state);
    let holder = match owner {
        Some(i) => Some(state.players[i].team_id),
        None => state.ball.last_toucher_team_id,
    };
    for pi in 0..state.players.len() {
        let mut call = match state.players[pi].attack_call.take() {
            None => continue,
            Some(c) => c,
        };
        if ((state.tick - call.emitted_tick) as f64) > ATTACK_CALL_MAX_TICKS {
            continue; // dropped
        } else if holder.is_some() && holder != Some(call.team_id) {
            continue; // the opponent has the ball
        } else if JOIN && call.spot.is_some() && join_over(state, pi, &mut call, owner) {
            state.players[pi].join_cooldown_until = state.tick + JOIN_COOLDOWN_TICKS;
            continue;
        }
        state.players[pi].attack_call = Some(call);
    }
}

/// join_spot_now(call, state): where a joiner is running to this tick
pub fn join_spot_now(call: &AttackCall, state: &GameState) -> V2 {
    let dir = state.team(call.team_id).direction;
    let spot = call.spot.expect("join_spot_now: call without a spot");
    let mut x = match call.ahead {
        None => spot[0],
        Some(a) => state.ball.pos[0] + (dir as f64) * a,
    };
    let line = onside_limit(state, call.team_id);
    if (x - line) * (dir as f64) > 0.0 {
        x = line;
    }
    x = py_min(py_max(x, TOUCHLINE_MARGIN), PITCH_LENGTH - TOUCHLINE_MARGIN);
    [x, spot[1]]
}

/// run_target_now(player, call, state): where a runner heads this tick (the call's `via` is cleared when passed).
/// `call` is the player's attack call, taken out of the state for the call.
pub fn run_target_now(state: &mut GameState, pi: usize, call: &mut AttackCall) -> V2 {
    let mut spot = join_spot_now(call, state);
    if call.behind.is_some() {
        let team_id = call.team_id;
        let hold = mind_of(state, team_id, Some(pi)).vals[ci("JOIN_HOLD_OFF")];
        if hold > 0.0 {
            let owner = ball_owner(state);
            let team_id_of_team = state.team(team_id).team_id;
            let off_owner = match owner {
                None => true,
                Some(o) => state.players[o].team_id != team_id_of_team || state.players[o].player_id == state.players[pi].player_id,
            };
            if off_owner {
                let dir = state.team(team_id).direction as f64;
                spot = [spot[0] - dir * hold, spot[1] - 0.0];
            }
        }
    }
    let via = match call.via {
        None => return spot,
        Some(v) => v,
    };
    let pos = state.players[pi].pos;
    let off = [pos[0] - via[0], pos[1] - via[1]];
    if py_hypot(off[0], off[1]) <= JOIN_VIA_ARRIVE_M || dot2(off, [spot[0] - via[0], spot[1] - via[1]]) >= 0.0 {
        call.via = None;
        return spot;
    }
    via
}

/// _join_over(player, call, state, owner)
fn join_over(state: &mut GameState, pi: usize, call: &mut AttackCall, owner: Option<usize>) -> bool {
    if let Some(o) = owner {
        if state.players[o].player_id == state.players[pi].player_id {
            return true;
        }
    }
    let spot = join_spot_now(call, state);
    let pos = state.players[pi].pos;
    let gap = py_hypot(pos[0] - spot[0], pos[1] - spot[1]);
    let on_it = gap <= JOIN_ARRIVE_M;
    if !on_it {
        call.arrived_tick = None;
        if gap < call.best_gap - JOIN_CLOSE_MIN_M {
            call.best_gap = gap;
            call.best_tick = state.tick;
        }
        return state.tick - call.best_tick > JOIN_CLOSE_TICKS;
    }
    if call.arrived_tick.is_none() {
        call.arrived_tick = Some(state.tick);
    }
    let wait = mind_of(state, call.team_id, Some(pi)).vals[ci("JOIN_WAIT_TICKS")];
    ((state.tick - call.arrived_tick.unwrap()) as f64) > wait
}

/// set_attack_runs(state, sender_id, runs): apply the carrier's judgement (Err: unknown sender, KeyError)
pub fn set_attack_runs(state: &mut GameState, sender_id: i64, runs: &[(i64, V2)]) -> Result<(), i64> {
    let team_id = state.get_player(sender_id).ok_or(sender_id)?.team_id;
    // wanted = {pid: spot ...}: a later duplicate wins
    let wanted = |pid: i64| runs.iter().rev().find(|(p, _)| *p == pid).map(|(_, s)| *s);
    let idxs = state.team(team_id).players.clone();
    for pi in idxs {
        let pid = state.players[pi].player_id;
        match wanted(pid) {
            Some(spot) => {
                let fresh = match &state.players[pi].attack_call {
                    None => true,
                    Some(c) => c.spot.is_none(),
                };
                if fresh {
                    emit_attack_call(state, sender_id, pid, Some(spot), None);
                } else {
                    let tick = state.tick;
                    let call = state.players[pi].attack_call.as_mut().unwrap();
                    let cs = call.spot.unwrap();
                    if py_hypot(spot[0] - cs[0], spot[1] - cs[1]) > JOIN_ARRIVE_M {
                        call.spot = Some(spot);
                        call.arrived_tick = None;
                        call.best_gap = f64::INFINITY;
                        call.best_tick = tick;
                    }
                }
            }
            None => {
                let drop = match &state.players[pi].attack_call {
                    Some(c) => c.spot.is_some(),
                    None => false,
                };
                if drop {
                    state.players[pi].attack_call = None;
                }
            }
        }
    }
    Ok(())
}

/// emit_attack_call(state, sender_id, recipient_id, spot, ahead): call one teammate forward (a call replaces an
/// existing one); an unknown recipient is ignored.
pub fn emit_attack_call(state: &mut GameState, sender_id: i64, recipient_id: i64, spot: Option<V2>, ahead: Option<f64>) {
    let ri = match state.idx(recipient_id) {
        Some(i) => i,
        None => return,
    };
    let tick = state.tick;
    let team_id = state.players[ri].team_id;
    state.players[ri].attack_call = Some(AttackCall {
        sender_id,
        team_id,
        emitted_tick: tick,
        spot,
        ahead,
        arrived_tick: None,
        best_gap: f64::INFINITY,
        best_tick: tick,
        via: None,
        behind: None,
    });
}

/// emit_signal(state, sender_id, recipient_id, target_pos); an unknown recipient is ignored.
pub fn emit_signal(state: &mut GameState, sender_id: i64, recipient_id: i64, target_pos: V2) {
    if let Some(ri) = state.idx(recipient_id) {
        let tick = state.tick;
        state.players[ri].runway_signal = Some(RunwaySignal { sender_id, target_pos, emitted_tick: tick });
    }
}

// ---- Python twins ----------------------------------------------------------------------------------------------

use crate::bridge;

#[pyfunction]
fn tw_clear_all_signals<'py>(py: Python<'py>, d: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let mut st = bridge::load(d)?;
    clear_all_signals(&mut st);
    bridge::dump(py, &st)
}
#[pyfunction]
fn tw_expire_attack_calls<'py>(py: Python<'py>, d: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let mut st = bridge::load(d)?;
    expire_attack_calls(&mut st);
    bridge::dump(py, &st)
}
/// join_spot_now for the attack call of player `pi`
#[pyfunction]
fn tw_join_spot_now(d: &Bound<PyDict>, pi: usize) -> PyResult<V2> {
    let st = bridge::load(d)?;
    let call = st.players[pi].attack_call.clone().ok_or_else(|| pyo3::exceptions::PyValueError::new_err("no call"))?;
    Ok(join_spot_now(&call, &st))
}
/// run_target_now for the attack call of player `pi`: (target, state after)
#[pyfunction]
fn tw_run_target_now<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, pi: usize) -> PyResult<(V2, Bound<'py, PyDict>)> {
    let mut st = bridge::load(d)?;
    let mut call = st.players[pi].attack_call.take().ok_or_else(|| pyo3::exceptions::PyValueError::new_err("no call"))?;
    let r = run_target_now(&mut st, pi, &mut call);
    st.players[pi].attack_call = Some(call);
    Ok((r, bridge::dump(py, &st)?))
}
#[pyfunction]
fn tw_set_attack_runs<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, sender_id: i64, runs: Vec<(i64, V2)>) -> PyResult<Bound<'py, PyDict>> {
    let mut st = bridge::load(d)?;
    set_attack_runs(&mut st, sender_id, &runs).map_err(pyo3::exceptions::PyKeyError::new_err)?;
    bridge::dump(py, &st)
}
#[pyfunction]
#[pyo3(signature = (d, sender_id, recipient_id, spot=None, ahead=None))]
fn tw_emit_attack_call<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, sender_id: i64, recipient_id: i64, spot: Option<V2>, ahead: Option<f64>)
                            -> PyResult<Bound<'py, PyDict>> {
    let mut st = bridge::load(d)?;
    emit_attack_call(&mut st, sender_id, recipient_id, spot, ahead);
    bridge::dump(py, &st)
}
#[pyfunction]
fn tw_emit_signal<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, sender_id: i64, recipient_id: i64, target_pos: V2) -> PyResult<Bound<'py, PyDict>> {
    let mut st = bridge::load(d)?;
    emit_signal(&mut st, sender_id, recipient_id, target_pos);
    bridge::dump(py, &st)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tw_clear_all_signals, m)?)?;
    m.add_function(wrap_pyfunction!(tw_expire_attack_calls, m)?)?;
    m.add_function(wrap_pyfunction!(tw_join_spot_now, m)?)?;
    m.add_function(wrap_pyfunction!(tw_run_target_now, m)?)?;
    m.add_function(wrap_pyfunction!(tw_set_attack_runs, m)?)?;
    m.add_function(wrap_pyfunction!(tw_emit_attack_call, m)?)?;
    m.add_function(wrap_pyfunction!(tw_emit_signal, m)?)?;
    Ok(())
}
