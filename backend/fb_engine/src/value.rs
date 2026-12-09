//! decisions/value.py, bit for bit: how much is it worth to have the ball at a given point (the V in P x V x C).
//! `_mind.cur.NAME` (PENETRATION_WEIGHT, GOALSIDE_WEIGHT, CLEAR_PATH_BONUS) is the `mind` argument: the mind of
//! whoever is deciding.

use crate::consts::constants::*;
use crate::consts::decisions_value::P_REFERENCE_ANGLE;
use crate::mind::{self, Mind};
use crate::models::{Player, Position};
use crate::num::{self, crt, py_max, py_min, py_pow, V2};
use pyo3::prelude::*;
use std::sync::LazyLock;

static I_PENETRATION_WEIGHT: LazyLock<usize> = LazyLock::new(|| mind::c("PENETRATION_WEIGHT"));
static I_GOALSIDE_WEIGHT: LazyLock<usize> = LazyLock::new(|| mind::c("GOALSIDE_WEIGHT"));
static I_CLEAR_PATH_BONUS: LazyLock<usize> = LazyLock::new(|| mind::c("CLEAR_PATH_BONUS"));

/// _subtended_goal_angle: the angle the goal mouth subtends from `pos`, in radians.
pub fn subtended_goal_angle(pos: V2, goal_x: f64) -> f64 {
    let (px, py) = (pos[0], pos[1]);
    let (tx, ty) = (goal_x - px, GOAL_TOP_Y - py);
    let (bx, by) = (goal_x - px, GOAL_BOTTOM_Y - py);
    let n_top = (tx * tx + ty * ty).sqrt();
    let n_bottom = (bx * bx + by * by).sqrt();
    if n_top < 1e-9 || n_bottom < 1e-9 {
        return std::f64::consts::PI;
    }
    let cos_a = (tx * bx + ty * by) / (n_top * n_bottom);
    crt::acos(py_max(-1.0, py_min(1.0, cos_a)))
}

/// shot_value: P(a shot from here becomes a goal), ignoring defenders. In [0, 1].
pub fn shot_value(pos: V2, attacking_goal_x: f64) -> f64 {
    let dx = attacking_goal_x - pos[0];
    let dy = GOAL_CENTER_Y - pos[1];
    let dist = (dx * dx + dy * dy).sqrt();
    let angle = subtended_goal_angle(pos, attacking_goal_x);
    let z = (dist - SHOT_VALUE_D0) / SHOT_VALUE_K;
    let base = if z > 700.0 { 0.0 } else { 1.0 / (1.0 + crt::exp(z)) };
    let visibility = py_pow(py_min(1.0, angle / P_REFERENCE_ANGLE), SHOT_VALUE_ANGLE_POWER);
    base * visibility
}

/// progression_value: value of simply being further upfield. Smooth, monotone, in [0, 1].
pub fn progression_value(pos: V2, attacking_goal_x: f64) -> f64 {
    let own_goal_x = PITCH_LENGTH - attacking_goal_x;
    let progress = (pos[0] - own_goal_x).abs() / PITCH_LENGTH;
    py_pow(py_min(1.0, py_max(0.0, progress)), VALUE_PROGRESSION_POWER)
}

/// position_value: value of my team having the ball at `pos`. Strictly positive, in [0, 1].
pub fn position_value(pos: V2, attacking_goal_x: f64) -> f64 {
    VALUE_W_SHOT * shot_value(pos, attacking_goal_x) + (1.0 - VALUE_W_SHOT) * progression_value(pos, attacking_goal_x)
}

/// threat: danger to my goal of the opponent having the ball at `pos` (position_value mirrored).
pub fn threat(pos: V2, own_goal_x: f64) -> f64 {
    position_value(pos, own_goal_x)
}

/// defenders_beaten: how many opponents end up behind the ball after this move.
pub fn defenders_beaten(origin: V2, destination: V2, opponents: &[&Player], attacking_goal_x: f64) -> i64 {
    let own_goal_x = PITCH_LENGTH - attacking_goal_x;
    let start = (origin[0] - own_goal_x).abs();
    let end = (destination[0] - own_goal_x).abs();
    if end <= start {
        return 0;
    }
    let mut beaten = 0;
    for opp in opponents {
        let depth = (opp.pos[0] - own_goal_x).abs();
        if start <= depth && depth < end {
            beaten += 1;
        }
    }
    beaten
}

/// penetration_value: multiplier for how much a move breaks the opposition shape. >= 1.0.
pub fn penetration_value(origin: V2, destination: V2, opponents: &[&Player], attacking_goal_x: f64, mind: &Mind) -> f64 {
    let beaten = defenders_beaten(origin, destination, opponents, attacking_goal_x);
    py_min(PENETRATION_MAX, 1.0 + mind.get(*I_PENETRATION_WEIGHT) * beaten as f64)
}

/// opponents_goalside: how many opponents stand between `point` and the goal being attacked.
pub fn opponents_goalside(point: V2, opponents: &[&Player], attacking_goal_x: f64, include_gk: bool) -> i64 {
    let goal_x = attacking_goal_x;
    let mut count = 0;
    for opp in opponents {
        if !include_gk && opp.position == Position::GK {
            continue;
        }
        if (opp.pos[0] - goal_x).abs() < (point[0] - goal_x).abs() {
            count += 1;
        }
    }
    count
}

/// goalside_value: penalty for a move that puts MORE defenders between ball and goal (at most 1.0).
pub fn goalside_value(origin: V2, destination: V2, opponents: &[&Player], attacking_goal_x: f64, mind: &Mind) -> f64 {
    let before = opponents_goalside(origin, opponents, attacking_goal_x, false);
    let after = opponents_goalside(destination, opponents, attacking_goal_x, false);
    let added = after - before;
    if added <= 0 {
        return 1.0;
    }
    py_max(GOALSIDE_MIN, 1.0 - mind.get(*I_GOALSIDE_WEIGHT) * added as f64)
}

/// clear_path_bonus: extra value for carrying when nothing stands between you and the goal.
pub fn clear_path_bonus(origin: V2, opponents: &[&Player], attacking_goal_x: f64, mind: &Mind) -> f64 {
    let blockers = effective_blockers(origin, opponents, attacking_goal_x);
    if blockers >= CLEAR_PATH_BLOCKER_LIMIT {
        return 1.0;
    }
    let fade = 1.0 - blockers / CLEAR_PATH_BLOCKER_LIMIT;
    1.0 + (mind.get(*I_CLEAR_PATH_BONUS) - 1.0) * fade
}

/// _effective_blockers: opponents goal-side who are actually in a position to stop the carry.
pub fn effective_blockers(origin: V2, opponents: &[&Player], attacking_goal_x: f64) -> f64 {
    let goal = [attacking_goal_x, GOAL_CENTER_Y];
    let lane = num::sub(goal, origin);
    let lane_len = crt::c_hypot(lane[0], lane[1]);
    if lane_len < 1e-9 {
        return 0.0;
    }
    let unit = num::div(lane, lane_len);
    let mut total = 0.0;
    for opp in opponents {
        if opp.position == Position::GK {
            continue;
        }
        let rel = num::sub(opp.pos, origin);
        let along = rel[0] * unit[0] + rel[1] * unit[1];
        if along <= 0.0 || along > lane_len {
            continue;
        }
        let lateral = (rel[0] * -unit[1] + rel[1] * unit[0]).abs();
        if lateral >= CLEAR_PATH_LANE_WIDTH {
            continue;
        }
        total += 1.0 - lateral / CLEAR_PATH_LANE_WIDTH;
    }
    total
}

// ── twins ─────────────────────────────────────────────────────────────────────

use crate::wstate::WState;

fn ps<'a>(w: &'a WState, idx: &[usize]) -> Vec<&'a Player> {
    idx.iter().map(|&i| &w.st.players[i]).collect()
}

/// A mind from a gene list (mind.Mind(genes), GENE_NAMES order), for the twins.
fn mind_of(genes: Vec<f64>) -> PyResult<Mind> {
    let mut a = [1.0; crate::mind_spec::N_GENES];
    if genes.len() != a.len() {
        return Err(pyo3::exceptions::PyValueError::new_err("wrong number of genes"));
    }
    a.copy_from_slice(&genes);
    Ok(Mind::new(&a))
}

#[pyfunction]
fn v_subtended_goal_angle(pos: V2, goal_x: f64) -> f64 {
    subtended_goal_angle(pos, goal_x)
}
#[pyfunction]
fn v_shot_value(pos: V2, goal_x: f64) -> f64 {
    shot_value(pos, goal_x)
}
#[pyfunction]
fn v_progression_value(pos: V2, goal_x: f64) -> f64 {
    progression_value(pos, goal_x)
}
#[pyfunction]
fn v_position_value(pos: V2, goal_x: f64) -> f64 {
    position_value(pos, goal_x)
}
#[pyfunction]
fn v_threat(pos: V2, own_goal_x: f64) -> f64 {
    threat(pos, own_goal_x)
}
#[pyfunction]
fn v_defenders_beaten(w: &WState, origin: V2, dest: V2, opponents: Vec<usize>, goal_x: f64) -> i64 {
    defenders_beaten(origin, dest, &ps(w, &opponents), goal_x)
}
#[pyfunction]
fn v_penetration_value(w: &WState, origin: V2, dest: V2, opponents: Vec<usize>, goal_x: f64, genes: Vec<f64>) -> PyResult<f64> {
    Ok(penetration_value(origin, dest, &ps(w, &opponents), goal_x, &mind_of(genes)?))
}
#[pyfunction]
fn v_opponents_goalside(w: &WState, point: V2, opponents: Vec<usize>, goal_x: f64, include_gk: bool) -> i64 {
    opponents_goalside(point, &ps(w, &opponents), goal_x, include_gk)
}
#[pyfunction]
fn v_goalside_value(w: &WState, origin: V2, dest: V2, opponents: Vec<usize>, goal_x: f64, genes: Vec<f64>) -> PyResult<f64> {
    Ok(goalside_value(origin, dest, &ps(w, &opponents), goal_x, &mind_of(genes)?))
}
#[pyfunction]
fn v_clear_path_bonus(w: &WState, origin: V2, opponents: Vec<usize>, goal_x: f64, genes: Vec<f64>) -> PyResult<f64> {
    Ok(clear_path_bonus(origin, &ps(w, &opponents), goal_x, &mind_of(genes)?))
}
#[pyfunction]
fn v_effective_blockers(w: &WState, origin: V2, opponents: Vec<usize>, goal_x: f64) -> f64 {
    effective_blockers(origin, &ps(w, &opponents), goal_x)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(v_subtended_goal_angle, m)?)?;
    m.add_function(wrap_pyfunction!(v_shot_value, m)?)?;
    m.add_function(wrap_pyfunction!(v_progression_value, m)?)?;
    m.add_function(wrap_pyfunction!(v_position_value, m)?)?;
    m.add_function(wrap_pyfunction!(v_threat, m)?)?;
    m.add_function(wrap_pyfunction!(v_defenders_beaten, m)?)?;
    m.add_function(wrap_pyfunction!(v_penetration_value, m)?)?;
    m.add_function(wrap_pyfunction!(v_opponents_goalside, m)?)?;
    m.add_function(wrap_pyfunction!(v_goalside_value, m)?)?;
    m.add_function(wrap_pyfunction!(v_clear_path_bonus, m)?)?;
    m.add_function(wrap_pyfunction!(v_effective_blockers, m)?)?;
    Ok(())
}
