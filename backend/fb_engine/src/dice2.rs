//! dice2.py, bit for bit.  `ON` is configuration (`ctx.cfg.dice2`), not a constant.  A player is given by his index
//! into `GameState.players`.

use crate::config::{Config, Ctx};
use crate::consts::constants::{
    CONTROL_EASY_SPEED, CONTROL_HARD_SPEED, CONTROL_SKILL_SPAN, PITCH_LENGTH, PITCH_WIDTH,
};
use crate::consts::dice2::{
    BLOCK_AIM_SD_MAX, BODY_CONE, FREE_TEAMMATE_M, PARRY_AIM_SD_MAX, PARRY_WIDE, TEAMMATE_REACH_M,
};
use crate::models::{GameState, Position};
use crate::num::{self, crt, py_max, py_min, V2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// _unit: v / np.hypot(v), None below 1e-9.  (np.hypot is the C library's hypot.)
pub fn _unit(v: V2) -> Option<V2> {
    let n = crt::c_hypot(v[0], v[1]);
    if n < 1e-9 {
        None
    } else {
        Some(num::div(v, n))
    }
}

pub fn _angle(v: V2) -> f64 {
    crt::atan2(v[1], v[0])
}

pub fn _wrap(a: f64) -> f64 {
    num::py_mod(a + std::f64::consts::PI, 2.0 * std::f64::consts::PI) - std::f64::consts::PI
}

/// The direction, turned to the nearest edge of the body cone around `facing` if it lies outside.
pub fn clamp_to_cone(direction: V2, facing: Option<V2>) -> Option<V2> {
    let f = facing.and_then(_unit);
    let d = _unit(direction);
    let (f, d) = match (f, d) {
        (Some(f), Some(d)) => (f, d),
        (_, d) => return d,
    };
    let off = _wrap(_angle(d) - _angle(f));
    if off.abs() <= BODY_CONE {
        return Some(d);
    }
    let a = _angle(f) + BODY_CONE.copysign(off);
    Some([crt::cos(a), crt::sin(a)])
}

pub fn _rotate(v: V2, a: f64) -> V2 {
    let (c, s) = (crt::cos(a), crt::sin(a));
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

pub fn _own_goal_x(state: &GameState, player: usize) -> f64 {
    let team = state.team(state.players[player].team_id);
    if team.direction == 1 {
        0.0
    } else {
        PITCH_LENGTH
    }
}

/// Where the blocker wants the ball: a free teammate in reach, else a clearance wide and away from goal.
pub fn block_target(state: &GameState, blocker: usize) -> V2 {
    let b = &state.players[blocker];
    let mates: Vec<usize> = (0..state.players.len())
        .filter(|&i| state.players[i].team_id == b.team_id && i != blocker && state.players[i].position != Position::GK)
        .collect();
    let opps: Vec<usize> = (0..state.players.len()).filter(|&i| state.players[i].team_id != b.team_id).collect();
    let mut best: Option<usize> = None;
    let mut best_free = FREE_TEAMMATE_M;
    for &m in &mates {
        let mp = state.players[m].pos;
        let gap = num::sub(mp, b.pos);
        if crt::c_hypot(gap[0], gap[1]) > TEAMMATE_REACH_M {
            continue;
        }
        let free = if opps.is_empty() {
            99.0
        } else {
            let mut it = opps.iter().map(|&o| {
                let g = num::sub(state.players[o].pos, mp);
                crt::c_hypot(g[0], g[1])
            });
            let mut mn = it.next().unwrap();
            for x in it {
                mn = py_min(mn, x); // min(): the first of equals stays
            }
            mn
        };
        if free > best_free {
            best = Some(m);
            best_free = free;
        }
    }
    if let Some(m) = best {
        return num::sub(state.players[m].pos, b.pos);
    }
    let goal_x = _own_goal_x(state, blocker);
    let out = if goal_x == 0.0 { 1.0 } else { -1.0 };
    let side = if b.pos[1] < PITCH_WIDTH / 2.0 { -1.0 } else { 1.0 };
    [out * crt::cos(num::radians(45.0)), side * crt::sin(num::radians(45.0))]
}

// ---- decisions/control.py: easy_speed, hardness (small helpers, copied here) ----

/// The pace this player still takes cleanly; better dribblers take more.
pub fn easy_speed(dribbling: f64) -> f64 {
    let skill = py_min(1.0, py_max(0.0, dribbling / 100.0));
    CONTROL_EASY_SPEED * (1.0 - CONTROL_SKILL_SPAN / 2.0 + CONTROL_SKILL_SPAN * skill)
}

/// 0 at or below his easy speed, 1 at the hard speed and beyond.
pub fn hardness(speed: f64, dribbling: f64) -> f64 {
    let easy = easy_speed(dribbling);
    if speed <= easy {
        return 0.0;
    }
    py_min(1.0, (speed - easy) / py_max(CONTROL_HARD_SPEED - easy, 1e-9))
}

pub fn aim_error_sd(speed: f64, player: &crate::models::Player, sd_max: f64) -> f64 {
    sd_max * hardness(speed, player.dribbling)
}

pub fn block_direction(state: &mut GameState, ctx: &mut Ctx, blocker: usize, speed: f64) -> Option<V2> {
    let mut d = clamp_to_cone(block_target(state, blocker), state.players[blocker].facing)?;
    let sd = aim_error_sd(speed, &state.players[blocker], BLOCK_AIM_SD_MAX);
    if sd > 0.0 {
        let pid = state.players[blocker].player_id;
        let a = ctx.luck.normal(state, "block_angle", pid, 0.0, sd);
        d = _rotate(d, a);
    }
    Some(d)
}

pub fn parry_direction(state: &mut GameState, ctx: &mut Ctx, keeper: usize, own_goal_x: f64, speed: f64) -> V2 {
    let out = if own_goal_x < 50.0 { 1.0 } else { -1.0 };
    let side = if state.ball.pos[1] >= PITCH_WIDTH / 2.0 { 1.0 } else { -1.0 };
    let target = [out * crt::cos(PARRY_WIDE), side * crt::sin(PARRY_WIDE)];
    let mut d = clamp_to_cone(target, state.players[keeper].facing).expect("parry direction is never zero");
    let sd = aim_error_sd(speed, &state.players[keeper], PARRY_AIM_SD_MAX);
    if sd > 0.0 {
        let pid = state.players[keeper].player_id;
        let a = ctx.luck.normal(state, "parry", pid, 0.0, sd);
        d = _rotate(d, a);
    }
    d
}

/// Of the tied sides, the one whose player is nearest the ball (path); level distances by the tie-break rank.
/// `on_ball`: (player index, distance); `rank`: the {player_id: rank} dict as pairs (a later pair wins, as in a dict).
pub fn contest_winner_team(state: &GameState, on_ball: &[(usize, f64)], tied: &[i64], rank: &[(i64, i64)]) -> i64 {
    let rank_of = |pid: i64| rank.iter().rev().find(|(k, _)| *k == pid).map_or(0, |(_, v)| *v);
    let mut cands: Vec<(f64, i64, usize)> = on_ball
        .iter()
        .filter(|(p, _)| tied.contains(&state.players[*p].team_id))
        .map(|&(p, d)| (d, rank_of(state.players[p].player_id), p))
        .collect();
    if cands.is_empty() {
        return tied[0];
    }
    // stable sort by (distance, rank)
    cands.sort_by(|a, b| {
        a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1))
    });
    state.players[cands[0].2].team_id
}

// ---- Python-callable twins ----

fn ctx_for(cfg: &str) -> PyResult<Ctx> {
    Config::by_name(cfg)
        .map(Ctx::new)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("config {cfg}")))
}
fn player_idx(st: &GameState, id: i64) -> PyResult<usize> {
    st.idx(id).ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(id))
}

#[pyfunction]
fn dice2_unit(v: V2) -> Option<V2> {
    _unit(v)
}
#[pyfunction]
fn dice2_angle(v: V2) -> f64 {
    _angle(v)
}
#[pyfunction]
fn dice2_wrap(a: f64) -> f64 {
    _wrap(a)
}
#[pyfunction]
#[pyo3(signature = (direction, facing=None))]
fn dice2_clamp_to_cone(direction: V2, facing: Option<V2>) -> Option<V2> {
    clamp_to_cone(direction, facing)
}
#[pyfunction]
fn dice2_rotate(v: V2, a: f64) -> V2 {
    _rotate(v, a)
}
#[pyfunction]
fn dice2_own_goal_x(d: &Bound<'_, PyDict>, player_id: i64) -> PyResult<f64> {
    let st = crate::bridge::load(d)?;
    Ok(_own_goal_x(&st, player_idx(&st, player_id)?))
}
#[pyfunction]
fn dice2_block_target(d: &Bound<'_, PyDict>, blocker_id: i64) -> PyResult<V2> {
    let st = crate::bridge::load(d)?;
    Ok(block_target(&st, player_idx(&st, blocker_id)?))
}
#[pyfunction]
fn dice2_easy_speed(dribbling: f64) -> f64 {
    easy_speed(dribbling)
}
#[pyfunction]
fn dice2_hardness(speed: f64, dribbling: f64) -> f64 {
    hardness(speed, dribbling)
}
#[pyfunction]
fn dice2_aim_error_sd(d: &Bound<'_, PyDict>, speed: f64, player_id: i64, sd_max: f64) -> PyResult<f64> {
    let st = crate::bridge::load(d)?;
    Ok(aim_error_sd(speed, &st.players[player_idx(&st, player_id)?], sd_max))
}
/// Returns (direction or None, the state after: the dice change it).
#[pyfunction]
fn dice2_block_direction<'py>(
    py: Python<'py>, d: &Bound<'py, PyDict>, cfg: &str, blocker_id: i64, speed: f64,
) -> PyResult<(Option<V2>, Bound<'py, PyDict>)> {
    let mut st = crate::bridge::load(d)?;
    let mut ctx = ctx_for(cfg)?;
    let b = player_idx(&st, blocker_id)?;
    let r = block_direction(&mut st, &mut ctx, b, speed);
    Ok((r, crate::bridge::dump(py, &st)?))
}
#[pyfunction]
fn dice2_parry_direction<'py>(
    py: Python<'py>, d: &Bound<'py, PyDict>, cfg: &str, keeper_id: i64, own_goal_x: f64, speed: f64,
) -> PyResult<(V2, Bound<'py, PyDict>)> {
    let mut st = crate::bridge::load(d)?;
    let mut ctx = ctx_for(cfg)?;
    let k = player_idx(&st, keeper_id)?;
    let r = parry_direction(&mut st, &mut ctx, k, own_goal_x, speed);
    Ok((r, crate::bridge::dump(py, &st)?))
}
/// `on_ball`: [(player_id, distance)], `rank`: {player_id: rank}.
#[pyfunction]
fn dice2_contest_winner_team(
    d: &Bound<'_, PyDict>, on_ball: Vec<(i64, f64)>, tied: Vec<i64>, rank: Vec<(i64, i64)>,
) -> PyResult<i64> {
    let st = crate::bridge::load(d)?;
    let ob: Vec<(usize, f64)> = on_ball.iter().map(|&(id, x)| player_idx(&st, id).map(|i| (i, x))).collect::<PyResult<_>>()?;
    Ok(contest_winner_team(&st, &ob, &tied, &rank))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dice2_unit, m)?)?;
    m.add_function(wrap_pyfunction!(dice2_angle, m)?)?;
    m.add_function(wrap_pyfunction!(dice2_wrap, m)?)?;
    m.add_function(wrap_pyfunction!(dice2_clamp_to_cone, m)?)?;
    m.add_function(wrap_pyfunction!(dice2_rotate, m)?)?;
    m.add_function(wrap_pyfunction!(dice2_own_goal_x, m)?)?;
    m.add_function(wrap_pyfunction!(dice2_block_target, m)?)?;
    m.add_function(wrap_pyfunction!(dice2_easy_speed, m)?)?;
    m.add_function(wrap_pyfunction!(dice2_hardness, m)?)?;
    m.add_function(wrap_pyfunction!(dice2_aim_error_sd, m)?)?;
    m.add_function(wrap_pyfunction!(dice2_block_direction, m)?)?;
    m.add_function(wrap_pyfunction!(dice2_parry_direction, m)?)?;
    m.add_function(wrap_pyfunction!(dice2_contest_winner_team, m)?)?;
    Ok(())
}
