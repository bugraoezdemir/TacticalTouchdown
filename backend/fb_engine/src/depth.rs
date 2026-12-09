//! depth.py: defensive and attacking depth (team sliders for how high the team plays, per phase).
//!
//! Left out: `engage_soft` (only used when soft choices are on: FB_SOFT_* is off in both configurations).

use crate::consts::constants::{
    BLOCK_LINE_MIN, GK_DEPTH_LIMIT, LEFT_GOAL_X, PITCH_LENGTH, RIGHT_GOAL_X, STATION_DEPTH_GAIN, STATION_DEPTH_MARGIN,
    TACTIC_BIAS_MAX, TACTIC_BIAS_MIN,
};
use crate::consts::depth::{DEF_LINE_GAIN, ENGAGE_GAIN};
use crate::models::{GameState, Player, Team};
use crate::num::{py_max, py_min, V2};
use crate::tunables::{ci, mind_of};
use pyo3::prelude::*;
use pyo3::types::PyDict;

const DEFENSIVE_DEPTH: usize = 6; // models::TACTIC_NAMES
const OFFENSIVE_DEPTH: usize = 7;

fn clamp(v: f64) -> f64 {
    py_min(TACTIC_BIAS_MAX, py_max(TACTIC_BIAS_MIN, v))
}

/// defensive(team)
pub fn defensive(team: &Team) -> f64 {
    clamp(team.tactics.v[DEFENSIVE_DEPTH])
}

/// offensive(team)
pub fn offensive(team: &Team) -> f64 {
    clamp(team.tactics.v[OFFENSIVE_DEPTH])
}

fn own_goal_x(team: &Team) -> f64 {
    if team.direction == 1 { LEFT_GOAL_X } else { RIGHT_GOAL_X }
}

/// station_shift(player, team, depth)
pub fn station_shift(player: &Player, team: &Team, depth: f64) -> f64 {
    if (depth - 1.0).abs() < 1e-9 {
        return 0.0;
    }
    let dir = team.direction as f64;
    let s = (player.assigned_pos[0] - own_goal_x(team)) * dir;
    if s <= GK_DEPTH_LIMIT {
        return 0.0;
    }
    let moved = s + (s - GK_DEPTH_LIMIT) * (depth - 1.0) * STATION_DEPTH_GAIN;
    let moved = py_min(PITCH_LENGTH - STATION_DEPTH_MARGIN, py_max(GK_DEPTH_LIMIT, moved));
    (moved - s) * dir
}

/// called_line(line, ball_depth, team): the team's mind (where the ball is) gives RECOVER_DEPTH; stores the mind
/// cache on the team as Python does.
pub fn called_line(state: &mut GameState, team_id: i64, line: f64, ball_depth: f64) -> f64 {
    let d = defensive(state.team(team_id));
    if (d - 1.0).abs() < 1e-9 {
        return line;
    }
    let mut new = py_max(BLOCK_LINE_MIN, line * (1.0 + (d - 1.0) * DEF_LINE_GAIN));
    if d > 1.0 {
        let rd = mind_of(state, team_id, None).vals[ci("RECOVER_DEPTH")];
        new = py_min(new, py_max(line, ball_depth - rd));
    }
    new
}

/// engage_here(team, ball_pos)
pub fn engage_here(team: &Team, ball_pos: V2) -> bool {
    let d = defensive(team);
    if d >= 1.0 {
        return true;
    }
    let reach = PITCH_LENGTH * (1.0 - ENGAGE_GAIN * (1.0 - d));
    (ball_pos[0] - own_goal_x(team)) * (team.direction as f64) <= reach
}

// ---- Python twins ----------------------------------------------------------------------------------------------

use crate::bridge;

#[pyfunction]
fn tw_defensive(d: &Bound<PyDict>, team_id: i64) -> PyResult<f64> { Ok(defensive(bridge::load(d)?.team(team_id))) }
#[pyfunction]
fn tw_offensive(d: &Bound<PyDict>, team_id: i64) -> PyResult<f64> { Ok(offensive(bridge::load(d)?.team(team_id))) }
#[pyfunction]
fn tw_station_shift(d: &Bound<PyDict>, pi: usize, team_id: i64, depth: f64) -> PyResult<f64> {
    let st = bridge::load(d)?;
    Ok(station_shift(&st.players[pi], st.team(team_id), depth))
}
#[pyfunction]
fn tw_called_line<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, team_id: i64, line: f64, ball_depth: f64)
                       -> PyResult<(f64, Bound<'py, PyDict>)> {
    let mut st = bridge::load(d)?;
    let r = called_line(&mut st, team_id, line, ball_depth);
    Ok((r, bridge::dump(py, &st)?))
}
#[pyfunction]
fn tw_engage_here(d: &Bound<PyDict>, team_id: i64, ball_pos: V2) -> PyResult<bool> {
    Ok(engage_here(bridge::load(d)?.team(team_id), ball_pos))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tw_defensive, m)?)?;
    m.add_function(wrap_pyfunction!(tw_offensive, m)?)?;
    m.add_function(wrap_pyfunction!(tw_station_shift, m)?)?;
    m.add_function(wrap_pyfunction!(tw_called_line, m)?)?;
    m.add_function(wrap_pyfunction!(tw_engage_here, m)?)?;
    Ok(())
}
