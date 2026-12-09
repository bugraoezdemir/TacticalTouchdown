//! decisions/tunables.py: the tactic biases per player and team, the context multipliers, and the mind lookup
//! (mind.py `of()` / `_here()`) that the modules of this port share.
//!
//! Functions take `&Player` / `&Team` (borrow what you have: `&st.players[i]`, `st.team(id)`).

use crate::consts::constants::{PITCH_LENGTH, PITCH_WIDTH, TACTIC_BIAS_MAX, TACTIC_BIAS_MIN};
use crate::mind::{moment_of, place_class, Mind, MindKind};
use crate::mind_spec as S;
use crate::models::{GameState, Player, Team};
use crate::num::{py_max, py_min};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::{Arc, OnceLock};

// ---- the mind lookup -----------------------------------------------------------------------------------------

/// Index of a constant by name in `mind_spec::CONSTANTS` (at compile time): `mind.vals[ci("RECOVER_DEPTH")]`.
pub const fn ci(name: &str) -> usize {
    let n = name.as_bytes();
    let mut i = 0;
    while i < S::CONSTANTS.len() {
        let c = S::CONSTANTS[i].as_bytes();
        if c.len() == n.len() {
            let mut j = 0;
            let mut eq = true;
            while j < n.len() {
                if c[j] != n[j] {
                    eq = false;
                    break;
                }
                j += 1;
            }
            if eq {
                return i;
            }
        }
        i += 1;
    }
    panic!("unknown mind constant");
}

fn default_mind() -> Arc<Mind> {
    static D: OnceLock<Arc<Mind>> = OnceLock::new();
    D.get_or_init(|| Arc::new(Mind::engine())).clone()
}

/// mind.of(team, player): the mind this player decides with (his own, else his team's, else the engine's); for a
/// split mind the variant of `_here`: the one cached on the holder (the player, or the team when no player is
/// given) if `mind_at == state.tick`, else worked out from the player's position (without a player: the ball's;
/// Python uses the ball's position at the start of the tick, `mind.BALL`: pass a state whose ball has not moved
/// since) and the team's moment, and STORED on the holder (mind_at, mind_key) as Python stores mind_now/mind_at.
pub fn mind_of(state: &mut GameState, team_id: i64, player: Option<usize>) -> Arc<Mind> {
    // the one mind lookup (mind.rs): the side's own decisions use the ball where it was at the start of the tick
    crate::mind::of(state, team_id, player, None, false)
}

// ---- the biases ----------------------------------------------------------------------------------------------

#[inline]
fn clamp(value: f64) -> f64 {
    py_min(TACTIC_BIAS_MAX, py_max(TACTIC_BIAS_MIN, value))
}

/// The player's own bias (models.BIAS_NAMES index `b`), else the team's setting, clamped.
#[inline]
fn bias(p: &Player, t: &Team, b: usize) -> f64 {
    // TACTIC_NAMES has defensive_depth and offensive_depth after `offensiveness` (5): later biases shift by two
    let tac = if b < 6 { b } else { b + 2 };
    let v = match p.bias[b] {
        Some(x) => x,
        None => t.tactics.v[tac],
    };
    clamp(v)
}

/// tactical_bias(player, team, action): action "shot" / "pass" / "dribble"; any other action: no override and the
/// team's `get()` gives 1.0.
pub fn tactical_bias(p: &Player, t: &Team, action: &str) -> f64 {
    let b = match action {
        "shot" => Some(0),
        "pass" => Some(1),
        "dribble" => Some(2),
        _ => None,
    };
    let value = match b {
        Some(b) => match p.bias[b] {
            Some(x) => x,
            None => t.tactics.v[b],
        },
        None => 1.0,
    };
    clamp(value)
}
pub fn defensive_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 3) }
pub fn roaming_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 4) }
pub fn offensiveness_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 5) }
pub fn direct_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 6) }
pub fn one_two_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 7) }
pub fn attack_call_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 8) }
pub fn pass_range_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 9) }
pub fn breadth_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 10) }
pub fn compactness_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 11) }
pub fn possession_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 12) }
pub fn crossing_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 13) }
pub fn lofted_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 14) }
pub fn risk_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 15) }
pub fn press_aggression_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 17) }
pub fn man_marking_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 18) }
pub fn wing_attacks_bias(p: &Player, t: &Team) -> f64 { bias(p, t, 19) }

/// tempo_bias(player, team): below 1.0 a committed team (commit.committed) goes at 1 / value. `commit_override`
/// is commit._override (the team id the carrier who spots the gap plays for, None outside that context manager).
pub fn tempo_bias_with(p: &Player, t: &Team, commit_override: Option<i64>) -> f64 {
    let value = bias(p, t, 16);
    if value < 1.0 {
        // commit.committed(team) = COMMIT and (team.commit_ticks > 0 or _override == team.team_id)
        if crate::consts::decisions_commit::COMMIT && (t.commit_ticks > 0 || commit_override == Some(t.team_id)) {
            return 1.0 / value;
        }
    }
    value
}
pub fn tempo_bias(p: &Player, t: &Team) -> f64 { tempo_bias_with(p, t, None) }

// ---- context multipliers -------------------------------------------------------------------------------------

// BEGIN GENERATED
pub const ZONE_ACTION_MULT: [(&str, [f64; 5]); 6] = [
    ("attacking_central", [1.3, 1.0, 1.0, 0.8, 1.1]),
    ("attacking_wing", [0.85, 1.2, 1.15, 0.85, 1.05]),
    ("midfield_central", [0.8, 1.2, 0.95, 1.0, 1.0]),
    ("midfield_wing", [0.7, 1.15, 1.05, 1.0, 1.0]),
    ("defensive_central", [0.7, 1.25, 0.8, 0.9, 0.95]),
    ("defensive_wing", [0.7, 1.2, 0.9, 0.95, 0.95]),
];
pub const ROLE_ACTION_MULT: [(&str, [f64; 5]); 10] = [
    ("GK", [0.7, 1.2, 0.7, 1.1, 1.0]),
    ("LD", [0.8, 1.05, 0.95, 1.0, 1.0]),
    ("CD", [0.75, 1.05, 0.9, 1.0, 1.0]),
    ("RD", [0.8, 1.05, 0.95, 1.0, 1.0]),
    ("LM", [1.0, 1.05, 1.1, 1.0, 1.0]),
    ("CM", [1.0, 1.05, 1.0, 1.0, 1.0]),
    ("RM", [1.0, 1.05, 1.1, 1.0, 1.0]),
    ("LF", [1.2, 1.05, 1.1, 0.9, 1.05]),
    ("CF", [1.25, 1.05, 1.05, 0.9, 1.05]),
    ("RF", [1.2, 1.05, 1.1, 0.9, 1.05]),
];
pub const TACTIC_ACTION_MULT: [(&str, [f64; 5]); 3] = [
    ("defensive", [0.85, 1.1, 0.8, 1.1, 0.95]),
    ("normal", [1.0, 1.0, 1.0, 1.0, 1.0]),
    ("offensive", [1.2, 0.95, 1.2, 0.85, 1.05]),
];
// END GENERATED

const ACTIONS: [&str; 5] = ["shot", "pass", "dribble", "hold", "move"];

fn lookup(table: &[(&str, [f64; 5])], key: &str, action: &str) -> f64 {
    // dict.get(key, _DEFAULT).get(action, 1.0)
    let a = ACTIONS.iter().position(|x| *x == action);
    match (table.iter().find(|(k, _)| *k == key), a) {
        (Some((_, v)), Some(a)) => v[a],
        _ => 1.0,
    }
}

/// context_multiplier(zone, position, tactical, action): `zone` is the Zone's value ("attacking_central", ...).
pub fn context_multiplier(zone: &str, position: &str, tactical: &str, action: &str) -> f64 {
    lookup(&ZONE_ACTION_MULT, zone, action) * lookup(&ROLE_ACTION_MULT, position, action)
        * lookup(&TACTIC_ACTION_MULT, tactical, action)
}

// ---- Python twins --------------------------------------------------------------------------------------------

use crate::bridge;

#[pyfunction]
#[pyo3(signature = (d, name, pi, team_id, commit_override=None))]
fn tw_bias(d: &Bound<PyDict>, name: &str, pi: usize, team_id: i64, commit_override: Option<i64>) -> PyResult<f64> {
    let st = bridge::load(d)?;
    let (p, t) = (&st.players[pi], st.team(team_id));
    Ok(match name {
        "defensive" => defensive_bias(p, t),
        "roaming" => roaming_bias(p, t),
        "offensiveness" => offensiveness_bias(p, t),
        "direct" => direct_bias(p, t),
        "one_two" => one_two_bias(p, t),
        "attack_call" => attack_call_bias(p, t),
        "pass_range" => pass_range_bias(p, t),
        "breadth" => breadth_bias(p, t),
        "compactness" => compactness_bias(p, t),
        "possession" => possession_bias(p, t),
        "crossing" => crossing_bias(p, t),
        "lofted" => lofted_bias(p, t),
        "risk" => risk_bias(p, t),
        "press_aggression" => press_aggression_bias(p, t),
        "man_marking" => man_marking_bias(p, t),
        "wing_attacks" => wing_attacks_bias(p, t),
        "tempo" => tempo_bias_with(p, t, commit_override),
        a => tactical_bias(p, t, a),
    })
}

#[pyfunction]
fn tw_context_multiplier(zone: &str, position: &str, tactical: &str, action: &str) -> f64 {
    context_multiplier(zone, position, tactical, action)
}

/// mind_of twin: the value of constant `name` and the state after the call (the holder's cache fields).
#[pyfunction]
fn tw_mind_of<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, team_id: i64, player: Option<usize>, name: &str)
                   -> PyResult<(f64, Bound<'py, PyDict>)> {
    let mut st = bridge::load(d)?;
    let m = mind_of(&mut st, team_id, player);
    let idx = S::CONSTANTS.iter().position(|c| *c == name)
        .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(name.to_string()))?;
    Ok((m.vals[idx], bridge::dump(py, &st)?))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tw_bias, m)?)?;
    m.add_function(wrap_pyfunction!(tw_context_multiplier, m)?)?;
    m.add_function(wrap_pyfunction!(tw_mind_of, m)?)?;
    Ok(())
}
