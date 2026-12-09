//! offside.py, bit for bit.  Players are given by their index into `GameState.players`, teams as `&Team`.
//! (The tick_cache in `offside_line` only memoises `_offside_line`; it is not ported.)

use crate::consts::constants::PITCH_LENGTH;
use crate::models::{GameState, Team};
use crate::num::{py_max, py_min};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// GameState.opponents_of(team_id): the other team's squad, as indices into `GameState.players`.
pub fn opponents_of(state: &GameState, team_id: i64) -> &[usize] {
    if team_id == state.home.team_id {
        &state.away.players
    } else {
        &state.home.players
    }
}

pub fn offside_line(state: &GameState, team: &Team) -> f64 {
    _offside_line(state, team)
}

pub fn _offside_line(state: &GameState, team: &Team) -> f64 {
    let opponents = opponents_of(state, team.team_id);
    if opponents.len() < 2 {
        return if team.direction == 1 { PITCH_LENGTH } else { 0.0 };
    }
    let mut xs: Vec<f64> = opponents.iter().map(|&o| state.players[o].pos[0]).collect();
    // sorted(..., reverse=direction == 1): stable (equal values keep their order, also reversed)
    if team.direction == 1 {
        xs.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    } else {
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    }
    let second_last = xs[1];
    let half = PITCH_LENGTH / 2.0;
    if team.direction == 1 {
        py_max(second_last, half)
    } else {
        py_min(second_last, half)
    }
}

pub fn beyond_line(x: f64, line: f64, direction: i64) -> bool {
    if direction == 1 {
        x > line
    } else {
        x < line
    }
}

pub fn is_offside_position(player: usize, state: &GameState, team: &Team, ball_x: Option<f64>) -> bool {
    let ball_x = ball_x.unwrap_or(state.ball.pos[0]);
    let line = offside_line(state, team);
    let px = state.players[player].pos[0];
    beyond_line(px, line, team.direction) && beyond_line(px, ball_x, team.direction)
}

pub fn onside_limit(state: &GameState, team: &Team, ball_x: Option<f64>) -> f64 {
    let ball_x = ball_x.unwrap_or(state.ball.pos[0]);
    let line = offside_line(state, team);
    if team.direction == 1 {
        py_max(line, ball_x)
    } else {
        py_min(line, ball_x)
    }
}

#[pyfunction]
fn offside_offside_line(d: &Bound<'_, PyDict>, team_id: i64) -> PyResult<f64> {
    let st = crate::bridge::load(d)?;
    Ok(offside_line(&st, st.team(team_id)))
}
#[pyfunction]
fn offside_beyond_line(x: f64, line: f64, direction: i64) -> bool {
    beyond_line(x, line, direction)
}
#[pyfunction]
#[pyo3(signature = (d, player_id, team_id, ball_x=None))]
fn offside_is_offside_position(d: &Bound<'_, PyDict>, player_id: i64, team_id: i64, ball_x: Option<f64>) -> PyResult<bool> {
    let st = crate::bridge::load(d)?;
    let p = st.idx(player_id).ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(player_id))?;
    Ok(is_offside_position(p, &st, st.team(team_id), ball_x))
}
#[pyfunction]
#[pyo3(signature = (d, team_id, ball_x=None))]
fn offside_onside_limit(d: &Bound<'_, PyDict>, team_id: i64, ball_x: Option<f64>) -> PyResult<f64> {
    let st = crate::bridge::load(d)?;
    Ok(onside_limit(&st, st.team(team_id), ball_x))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(offside_offside_line, m)?)?;
    m.add_function(wrap_pyfunction!(offside_beyond_line, m)?)?;
    m.add_function(wrap_pyfunction!(offside_is_offside_position, m)?)?;
    m.add_function(wrap_pyfunction!(offside_onside_limit, m)?)?;
    Ok(())
}
