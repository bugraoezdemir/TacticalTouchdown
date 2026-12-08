//! decisions/pace.py, bit for bit: pace with the ball and Tempo (tempo_factor, wait_value, wait_gain, progress_factor).
//!
//! Port notes (porter F):
//! * LEFT OUT: the readiness machinery (`_end_state`, `_carried`, `_chased`, `readiness`, `readiness_gain`) and its
//!   consts: READY = FB_READY defaults to "0" and neither configuration sets it.
//! * LEFT OUT: the value-map branches (`_vm.on(...)` is false in both configurations: FB_VALUE_MAP is off).
//! * `_WAIT`, the once-per-decision cache of wait_value, is only a cache: wait_value is computed every time.
//! * `_mind.cur` (the decider's mind) is the `cur: &Mind` argument; `_mind.of(team, player)` is looked up.

use crate::consts::constants as C;
use crate::consts::decisions_interception::LANE_READ;
use crate::interception::route_survival_many;
use crate::mind::{self, Mind};
use crate::models::{GameState, Player, Position};
use crate::num::{crt, py_max, py_min, py_pow, V2};
use crate::tunables::{ci, tempo_bias};
use crate::value::{penetration_value, position_value};
use pyo3::prelude::*;

pub use crate::consts::decisions_pace::PACE;

const I_PASS_CONTINUATION_DISCOUNT: usize = ci("PASS_CONTINUATION_DISCOUNT");
const I_DRIBBLE_CONTINUATION_DISCOUNT: usize = ci("DRIBBLE_CONTINUATION_DISCOUNT");
const I_PACE_WAIT_DISCOUNT: usize = ci("PACE_WAIT_DISCOUNT");

/// tempo_factor(share, tempo): context multiplier for a dribble at this pace share.
pub fn tempo_factor(share: f64, tempo: f64) -> f64 {
    if tempo == 1.0 || share <= 1e-9 || tempo <= 0.0 {
        return 1.0;
    }
    py_pow(tempo, C::TEMPO_EXPONENT * crt::log(share / C::TEMPO_PIVOT_SHARE))
}

/// progress_factor(forward, tempo): Tempo in pass choices.
pub fn progress_factor(forward: f64, tempo: f64) -> f64 {
    if tempo == 1.0 || tempo <= 0.0 {
        return 1.0;
    }
    let x = py_min(1.0, py_max(-1.0, forward / C::TEMPO_PROGRESS_M));
    py_pow(tempo, C::TEMPO_PASS_EXPONENT * x)
}

/// wait_value(player, state, opponents): the best pass a second from now. `cur` = `_mind.cur`.
pub fn wait_value(st: &GameState, pi: usize, opponents: &[usize], cur: &Mind) -> f64 {
    let player = &st.players[pi];
    let team = st.team(player.team_id);
    let goal_x = if team.direction == 1 { C::PITCH_LENGTH } else { 0.0 };

    let later = |p: &Player| -> V2 {
        let k = C::PACE_WAIT_TICKS as f64;
        let pos = [p.pos[0] + p.velocity[0] * k, p.pos[1] + p.velocity[1] * k];
        [py_min(py_max(pos[0], 1.0), C::PITCH_LENGTH - 1.0), py_min(py_max(pos[1], 1.0), C::PITCH_WIDTH - 1.0)]
    };

    let mates: Vec<&Player> = team
        .players
        .iter()
        .copied()
        .filter(|&q| q != pi)
        .map(|q| &st.players[q])
        .filter(|m| m.position != Position::GK)
        .collect();
    let mut best = 0.0;
    if !mates.is_empty() {
        let pts: Vec<V2> = mates.iter().map(|m| later(m)).collect();
        let gaps: Vec<f64> = pts.iter().map(|p| crt::c_hypot(p[0] - player.pos[0], p[1] - player.pos[1])).collect();
        let keep: Vec<usize> = (0..pts.len()).filter(|&i| gaps[i] >= C::MIN_PASS_DIST).collect();
        if !keep.is_empty() {
            let pts: Vec<V2> = keep.iter().map(|&i| pts[i]).collect();
            let kgaps: Vec<f64> = keep.iter().map(|&i| gaps[i]).collect();
            // the defenders a second on: stand-ins with a place and a velocity, no facing (SimpleNamespace)
            let moved_own: Vec<Player> = opponents
                .iter()
                .map(|&o| {
                    let mut c = st.players[o].clone();
                    c.pos = later(&st.players[o]);
                    c.facing = None;
                    c
                })
                .collect();
            let moved: Vec<&Player> = moved_own.iter().collect();
            let paces = crate::ball_physics::nominal_pass_speeds(C::BALL_FRICTION_COEFF, &kgaps);
            let lanes = route_survival_many(player.pos, &pts, &paces, C::BALL_FRICTION_COEFF, &moved, None, LANE_READ);
            for (pt, lane) in pts.iter().zip(lanes.iter()) {
                let v = position_value(*pt, goal_x)
                    * cur.get(I_PASS_CONTINUATION_DISCOUNT)
                    * penetration_value(player.pos, *pt, &moved, goal_x, cur);
                best = py_max(best, lane * v);
            }
        }
    }
    best
}

/// wait_gain(player, state, opponents): the walk's V multiplier. `cur` = `_mind.cur`.
pub fn wait_gain(st: &mut GameState, pi: usize, opponents: &[usize], cur: &Mind) -> f64 {
    let team_id = st.players[pi].team_id;
    let m = mind::of(st, team_id, Some(pi), None, false);
    let player = &st.players[pi];
    let team = st.team(team_id);
    let goal_x = if team.direction == 1 { C::PITCH_LENGTH } else { 0.0 };
    // (value map off: the plain branch)
    let stay = position_value(player.pos, goal_x) * m.get(I_PASS_CONTINUATION_DISCOUNT) * m.get(I_DRIBBLE_CONTINUATION_DISCOUNT);
    let discount = py_pow(m.get(I_PACE_WAIT_DISCOUNT), tempo_bias(player, team));
    py_max(1.0, discount * wait_value(st, pi, opponents, cur) / py_max(stay, 1e-9))
}

// ── Python-callable twins ─────────────────────────────────────────────────────

use crate::wstate::WState;

#[pyfunction]
fn pc_tempo_factor(share: f64, tempo: f64) -> f64 {
    tempo_factor(share, tempo)
}
#[pyfunction]
fn pc_progress_factor(forward: f64, tempo: f64) -> f64 {
    progress_factor(forward, tempo)
}
/// `mind_gi`: the index of the player whose `_mind.enter(...)` is the decider's mind.
#[pyfunction]
fn pc_wait_value(mut w: PyRefMut<'_, WState>, pi: usize, opponents: Vec<usize>, mind_gi: usize) -> f64 {
    w.st.mind_ball = Some(w.st.ball.pos);
    let t = w.st.players[mind_gi].team_id;
    let cur = mind::of(&mut w.st, t, Some(mind_gi), None, true);
    wait_value(&w.st, pi, &opponents, &cur)
}
#[pyfunction]
fn pc_wait_gain(mut w: PyRefMut<'_, WState>, pi: usize, opponents: Vec<usize>, mind_gi: usize) -> f64 {
    w.st.mind_ball = Some(w.st.ball.pos);
    let t = w.st.players[mind_gi].team_id;
    let cur = mind::of(&mut w.st, t, Some(mind_gi), None, true);
    wait_gain(&mut w.st, pi, &opponents, &cur)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pc_tempo_factor, m)?)?;
    m.add_function(wrap_pyfunction!(pc_progress_factor, m)?)?;
    m.add_function(wrap_pyfunction!(pc_wait_value, m)?)?;
    m.add_function(wrap_pyfunction!(pc_wait_gain, m)?)?;
    Ok(())
}
