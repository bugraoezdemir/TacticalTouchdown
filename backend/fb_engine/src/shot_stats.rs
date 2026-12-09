//! shot_stats.py, bit for bit.  A player is given by his index into `GameState.players`.
//! `ShotWatch` lives in models.rs.

use crate::ball_flight::{air_ticks, airborne, crossing, height_after};
use crate::consts::constants::{CROSSBAR_HEIGHT, CROSS_SHOT_TICKS, GOAL_BOTTOM_Y, GOAL_TOP_Y, LEFT_GOAL_X, RIGHT_GOAL_X};
use crate::consts::shot_stats::WATCH_TICKS;
use crate::models::{GameState, PlayerStats, Position, ShotWatch};
use crate::num::crt;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::BTreeMap;

const PLAYER_STAT_FIELDS: [&str; 10] = [
    "passes", "passes_completed", "passes_intercepted", "dribbles", "dribbles_lost", "shots", "shots_on_target",
    "goals", "touches", "offsides",
];

fn bump(v: &mut BTreeMap<String, i64>, key: &str) {
    *v.get_mut(key).unwrap_or_else(|| panic!("stat {key} missing")) += 1;
}

/// state.stats.side(state, team_id).<key> += 1
fn bump_side(state: &mut GameState, team_id: i64, key: &str) {
    let home = team_id == state.home.team_id;
    bump(if home { &mut state.stats.home.v } else { &mut state.stats.away.v }, key);
}

/// state.stats.player(state, player).<key> += 1 (the entry is created on first use; slot = index in the squad, -1 if none)
fn bump_player(state: &mut GameState, player: usize, key: &str) {
    let team_id = state.players[player].team_id;
    let home = team_id == state.home.team_id;
    let team = if home { &state.home } else { &state.away };
    let slot = team.players.iter().position(|&i| i == player).map(|s| s as i64).unwrap_or(-1);
    let bucket = if home { &mut state.stats.home_players } else { &mut state.stats.away_players };
    let e = bucket.entry(slot).or_insert_with(|| PlayerStats {
        v: PLAYER_STAT_FIELDS.iter().map(|k| (k.to_string(), 0i64)).collect(),
    });
    bump(&mut e.v, key);
}

/// Would the ball, as it moves now, cross the goal line inside the posts and under the bar of the goal `team_id` attacks?
pub fn heading_in(state: &GameState, team_id: i64) -> bool {
    let team = state.team(team_id);
    let goal_x = if team.direction == 1 { RIGHT_GOAL_X } else { LEFT_GOAL_X };
    let ball = &state.ball;
    if ball.curl != 0.0 {
        return match crossing(ball.pos, ball.velocity, ball.height, ball.vz, ball.curl, goal_x) {
            Some(w) => GOAL_TOP_Y <= w.0 && w.0 <= GOAL_BOTTOM_Y && w.1 <= CROSSBAR_HEIGHT,
            None => false,
        };
    }
    let vx = ball.velocity[0];
    if vx.abs() < 1e-9 {
        return false;
    }
    let mut ticks = (goal_x - ball.pos[0]) / vx;
    if ticks <= 0.0 {
        return false;
    }
    let y = ball.pos[1] + ball.velocity[1] * ticks;
    if airborne(ball.height, ball.vz) {
        // np.hypot is the C library's hypot
        let pace = crt::c_hypot(ball.velocity[0], ball.velocity[1]);
        ticks = air_ticks(pace, pace * ticks);
        if !ticks.is_finite() {
            return false;
        }
    }
    if !(GOAL_TOP_Y <= y && y <= GOAL_BOTTOM_Y) {
        return false;
    }
    height_after(ball.height, ball.vz, ticks) <= CROSSBAR_HEIGHT
}

fn blocked_or_off(state: &GameState) -> &'static str {
    if state.shot_watch.as_ref().map_or(false, |w| w.deflected) {
        "blocked"
    } else {
        "off"
    }
}

/// A shot has just been struck: count it and follow it.
pub fn start(state: &mut GameState, shooter: usize) {
    if state.shot_watch.is_some() {
        let o = blocked_or_off(state);
        _settle(state, o);
    }
    let (team_id, player_id) = (state.players[shooter].team_id, state.players[shooter].player_id);
    bump_side(state, team_id, "shots");
    bump_player(state, shooter, "shots");
    let t = state.tick;
    let b = &mut state.ball;
    b.shot_from_cross = b.cross_team_id == Some(team_id) && 0 <= t - b.cross_tick && t - b.cross_tick <= CROSS_SHOT_TICKS;
    if state.ball.shot_from_cross {
        bump_side(state, team_id, "cross_shots");
    }
    let predicted_on = heading_in(state, team_id);
    state.shot_watch = Some(ShotWatch {
        shooter_id: player_id,
        team_id,
        tick: state.tick,
        predicted_on,
        score: (state.home_score, state.away_score),
        deflected: false,
    });
}

/// A keeper has got to a loose ball: a save only when it is a shot he stopped from going in.
pub fn keeper_stopped(state: &mut GameState, keeper: usize) {
    let watch = match &state.shot_watch {
        None => return,
        Some(w) => w.clone(),
    };
    let keeper_team = state.players[keeper].team_id;
    if keeper_team == watch.team_id {
        return;
    }
    if heading_in(state, watch.team_id) {
        bump_side(state, keeper_team, "saves");
        _settle(state, "on");
    } else {
        _settle(state, if watch.deflected { "blocked" } else { "off" });
    }
}

/// Once a tick, after possession and goals are resolved.
pub fn resolve(state: &mut GameState) {
    let watch = match &state.shot_watch {
        None => return,
        Some(w) => w.clone(),
    };
    if (state.home_score, state.away_score) != watch.score {
        let scored_by_home = state.home_score != watch.score.0;
        let scorer = if scored_by_home { state.home.team_id } else { state.away.team_id };
        _settle(state, if scorer == watch.team_id { "on" } else { "off" });
        return;
    }
    if let Some(owner_id) = state.ball.owner_id {
        let owner = state.idx(owner_id).unwrap_or_else(|| panic!("KeyError: {owner_id}"));
        let (owner_team, owner_gk) = (state.players[owner].team_id, state.players[owner].position == Position::GK);
        if owner_team == watch.team_id {
            _settle(state, if watch.deflected { "blocked" } else { "off" });
        } else if owner_gk {
            // Taken by a keeper some way physics did not report: judge it on the path it had when struck.
            if watch.predicted_on {
                bump_side(state, owner_team, "saves");
                _settle(state, "on");
            } else {
                _settle(state, if watch.deflected { "blocked" } else { "off" });
            }
        } else {
            _settle(state, "blocked");
        }
        return;
    }
    let mut deflected = watch.deflected;
    if let Some(lt) = state.ball.last_toucher_team_id {
        if lt != watch.team_id {
            deflected = true; // off a defender; settled when it goes in or dies
            state.shot_watch.as_mut().unwrap().deflected = true;
        }
    }
    if state.restart_pause > 0 || state.tick - watch.tick > WATCH_TICKS {
        _settle(state, if deflected { "blocked" } else { "off" });
    }
}

/// Full time with a shot still loose.
pub fn finish(state: &mut GameState) {
    if state.shot_watch.is_some() {
        let o = blocked_or_off(state);
        _settle(state, o);
    }
}

pub fn _settle(state: &mut GameState, outcome: &str) {
    let watch = match state.shot_watch.take() {
        None => return,
        Some(w) => w,
    };
    let shooter = state.idx(watch.shooter_id);
    match outcome {
        "on" => {
            bump_side(state, watch.team_id, "shots_on_target");
            if let Some(s) = shooter {
                bump_player(state, s, "shots_on_target");
            }
        }
        "blocked" => bump_side(state, watch.team_id, "shots_blocked"),
        _ => bump_side(state, watch.team_id, "shots_off_target"),
    }
}

fn load_state(d: &Bound<'_, PyDict>) -> PyResult<GameState> {
    crate::bridge::load(d)
}
fn player_idx(st: &GameState, id: i64) -> PyResult<usize> {
    st.idx(id).ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(id))
}

#[pyfunction]
fn shot_stats_heading_in(d: &Bound<'_, PyDict>, team_id: i64) -> PyResult<bool> {
    Ok(heading_in(&load_state(d)?, team_id))
}
#[pyfunction]
fn shot_stats_start<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, shooter_id: i64) -> PyResult<Bound<'py, PyDict>> {
    let mut st = load_state(d)?;
    let p = player_idx(&st, shooter_id)?;
    start(&mut st, p);
    crate::bridge::dump(py, &st)
}
#[pyfunction]
fn shot_stats_keeper_stopped<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, keeper_id: i64) -> PyResult<Bound<'py, PyDict>> {
    let mut st = load_state(d)?;
    let p = player_idx(&st, keeper_id)?;
    keeper_stopped(&mut st, p);
    crate::bridge::dump(py, &st)
}
#[pyfunction]
fn shot_stats_resolve<'py>(py: Python<'py>, d: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let mut st = load_state(d)?;
    resolve(&mut st);
    crate::bridge::dump(py, &st)
}
#[pyfunction]
fn shot_stats_finish<'py>(py: Python<'py>, d: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let mut st = load_state(d)?;
    finish(&mut st);
    crate::bridge::dump(py, &st)
}
#[pyfunction]
fn shot_stats_settle<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, outcome: &str) -> PyResult<Bound<'py, PyDict>> {
    let mut st = load_state(d)?;
    _settle(&mut st, outcome);
    crate::bridge::dump(py, &st)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(shot_stats_heading_in, m)?)?;
    m.add_function(wrap_pyfunction!(shot_stats_start, m)?)?;
    m.add_function(wrap_pyfunction!(shot_stats_keeper_stopped, m)?)?;
    m.add_function(wrap_pyfunction!(shot_stats_resolve, m)?)?;
    m.add_function(wrap_pyfunction!(shot_stats_finish, m)?)?;
    m.add_function(wrap_pyfunction!(shot_stats_settle, m)?)?;
    Ok(())
}
