//! formations.py: team shapes: the formation table, custom slots, slot positions and apply_formation.
//! The table is GENERATED from Python (parity_wC/gen_tables.py); never edit between the markers.

use crate::consts::constants::{
    GK_DEPTH_LIMIT, PITCH_LENGTH, PITCH_WIDTH, STATION_BREADTH_GAIN, STATION_BREADTH_MARGIN, STATION_COMPACT_GAIN,
    STATION_DEPTH_GAIN, STATION_DEPTH_MARGIN,
};
use crate::consts::formations::{CUSTOM_X_MAX, CUSTOM_X_MIN, CUSTOM_Y_MARGIN};
use crate::models::{GameState, Position};
use crate::num::{py_max, py_min, py_pow, py_sum, V2};
use crate::tunables::{breadth_bias, compactness_bias, offensiveness_bias};
use pyo3::prelude::*;
use pyo3::types::PyDict;

// BEGIN GENERATED
pub const N_FORMATIONS: usize = 14;
pub const FORMATIONS: [(&str, [(Position, f64, f64); 11]); 14] = [
    ("4-4-2", [(Position::GK, 5.0, 34.0), (Position::LD, 22.0, 12.0), (Position::CD, 22.0, 27.0), (Position::CD, 22.0, 41.0), (Position::RD, 22.0, 56.0), (Position::LM, 45.0, 12.0), (Position::CM, 45.0, 27.0), (Position::CM, 45.0, 41.0), (Position::RM, 45.0, 56.0), (Position::CF, 70.0, 27.0), (Position::CF, 70.0, 41.0)]),
    ("4-3-3", [(Position::GK, 5.0, 34.0), (Position::LD, 22.0, 12.0), (Position::CD, 22.0, 27.0), (Position::CD, 22.0, 41.0), (Position::RD, 22.0, 56.0), (Position::CM, 45.0, 20.0), (Position::CM, 45.0, 34.0), (Position::CM, 45.0, 48.0), (Position::LF, 70.0, 14.0), (Position::CF, 70.0, 34.0), (Position::RF, 70.0, 54.0)]),
    ("4-2-3-1", [(Position::GK, 5.0, 34.0), (Position::LD, 22.0, 12.0), (Position::CD, 22.0, 27.0), (Position::CD, 22.0, 41.0), (Position::RD, 22.0, 56.0), (Position::CM, 38.0, 26.0), (Position::CM, 38.0, 42.0), (Position::LM, 56.0, 14.0), (Position::CM, 56.0, 34.0), (Position::RM, 56.0, 54.0), (Position::CF, 72.0, 34.0)]),
    ("3-5-2", [(Position::GK, 5.0, 34.0), (Position::CD, 20.0, 20.0), (Position::CD, 20.0, 34.0), (Position::CD, 20.0, 48.0), (Position::LM, 42.0, 9.0), (Position::CM, 45.0, 24.0), (Position::CM, 45.0, 34.0), (Position::CM, 45.0, 44.0), (Position::RM, 42.0, 59.0), (Position::CF, 70.0, 27.0), (Position::CF, 70.0, 41.0)]),
    ("5-3-2", [(Position::GK, 5.0, 34.0), (Position::LD, 20.0, 10.0), (Position::CD, 20.0, 24.0), (Position::CD, 20.0, 34.0), (Position::CD, 20.0, 44.0), (Position::RD, 20.0, 58.0), (Position::CM, 45.0, 22.0), (Position::CM, 45.0, 34.0), (Position::CM, 45.0, 46.0), (Position::CF, 70.0, 27.0), (Position::CF, 70.0, 41.0)]),
    ("4-1-4-1", [(Position::GK, 5.0, 34.0), (Position::LD, 22.0, 12.0), (Position::CD, 22.0, 27.0), (Position::CD, 22.0, 41.0), (Position::RD, 22.0, 56.0), (Position::CM, 35.0, 34.0), (Position::LM, 50.0, 12.0), (Position::CM, 50.0, 26.0), (Position::CM, 50.0, 42.0), (Position::RM, 50.0, 56.0), (Position::CF, 72.0, 34.0)]),
    ("4-4-1-1", [(Position::GK, 5.0, 34.0), (Position::LD, 22.0, 12.0), (Position::CD, 22.0, 27.0), (Position::CD, 22.0, 41.0), (Position::RD, 22.0, 56.0), (Position::LM, 45.0, 12.0), (Position::CM, 45.0, 27.0), (Position::CM, 45.0, 41.0), (Position::RM, 45.0, 56.0), (Position::CF, 60.0, 34.0), (Position::CF, 72.0, 34.0)]),
    ("4-1-2-1-2", [(Position::GK, 5.0, 34.0), (Position::LD, 22.0, 12.0), (Position::CD, 22.0, 27.0), (Position::CD, 22.0, 41.0), (Position::RD, 22.0, 56.0), (Position::CM, 36.0, 34.0), (Position::CM, 46.0, 21.0), (Position::CM, 46.0, 47.0), (Position::CM, 57.0, 34.0), (Position::CF, 70.0, 27.0), (Position::CF, 70.0, 41.0)]),
    ("4-3-2-1", [(Position::GK, 5.0, 34.0), (Position::LD, 22.0, 12.0), (Position::CD, 22.0, 27.0), (Position::CD, 22.0, 41.0), (Position::RD, 22.0, 56.0), (Position::CM, 42.0, 20.0), (Position::CM, 42.0, 34.0), (Position::CM, 42.0, 48.0), (Position::LF, 60.0, 25.0), (Position::RF, 60.0, 43.0), (Position::CF, 72.0, 34.0)]),
    ("3-4-3", [(Position::GK, 5.0, 34.0), (Position::CD, 20.0, 20.0), (Position::CD, 20.0, 34.0), (Position::CD, 20.0, 48.0), (Position::LM, 45.0, 10.0), (Position::CM, 45.0, 27.0), (Position::CM, 45.0, 41.0), (Position::RM, 45.0, 58.0), (Position::LF, 70.0, 14.0), (Position::CF, 70.0, 34.0), (Position::RF, 70.0, 54.0)]),
    ("3-4-1-2", [(Position::GK, 5.0, 34.0), (Position::CD, 20.0, 20.0), (Position::CD, 20.0, 34.0), (Position::CD, 20.0, 48.0), (Position::LM, 44.0, 10.0), (Position::CM, 44.0, 27.0), (Position::CM, 44.0, 41.0), (Position::RM, 44.0, 58.0), (Position::CM, 58.0, 34.0), (Position::CF, 70.0, 27.0), (Position::CF, 70.0, 41.0)]),
    ("4-5-1", [(Position::GK, 5.0, 34.0), (Position::LD, 22.0, 12.0), (Position::CD, 22.0, 27.0), (Position::CD, 22.0, 41.0), (Position::RD, 22.0, 56.0), (Position::LM, 46.0, 9.0), (Position::CM, 45.0, 22.0), (Position::CM, 45.0, 34.0), (Position::CM, 45.0, 46.0), (Position::RM, 46.0, 59.0), (Position::CF, 72.0, 34.0)]),
    ("4-2-2-2", [(Position::GK, 5.0, 34.0), (Position::LD, 22.0, 12.0), (Position::CD, 22.0, 27.0), (Position::CD, 22.0, 41.0), (Position::RD, 22.0, 56.0), (Position::CM, 38.0, 26.0), (Position::CM, 38.0, 42.0), (Position::LF, 57.0, 19.0), (Position::RF, 57.0, 49.0), (Position::CF, 72.0, 27.0), (Position::CF, 72.0, 41.0)]),
    ("5-4-1", [(Position::GK, 5.0, 34.0), (Position::LD, 20.0, 10.0), (Position::CD, 20.0, 24.0), (Position::CD, 20.0, 34.0), (Position::CD, 20.0, 44.0), (Position::RD, 20.0, 58.0), (Position::LM, 45.0, 12.0), (Position::CM, 45.0, 27.0), (Position::CM, 45.0, 41.0), (Position::RM, 45.0, 56.0), (Position::CF, 70.0, 34.0)]),
];
// END GENERATED

pub type Slot = (Position, f64, f64);

/// FORMATIONS[name]
pub fn formation(name: &str) -> Option<&'static [Slot; 11]> {
    FORMATIONS.iter().find(|(n, _)| *n == name).map(|(_, s)| s)
}

/// clamp_custom(x, y)
pub fn clamp_custom(x: f64, y: f64) -> (f64, f64) {
    (
        py_min(CUSTOM_X_MAX, py_max(CUSTOM_X_MIN, x)),
        py_min(PITCH_WIDTH - CUSTOM_Y_MARGIN, py_max(CUSTOM_Y_MARGIN, y)),
    )
}

/// formation_slots(name, custom): the named formation's 11 slots with the custom stations put in (Err: unknown
/// name, Python's KeyError).
pub fn formation_slots(name: &str, custom: &[(i64, f64, f64)]) -> Result<Vec<Slot>, String> {
    let mut slots: Vec<Slot> = formation(name).ok_or_else(|| name.to_string())?.to_vec();
    for &(slot, x, y) in custom {
        if 0 <= slot && (slot as usize) < slots.len() && slots[slot as usize].0 != Position::GK {
            let (cx, cy) = clamp_custom(x, y);
            slots[slot as usize] = (slots[slot as usize].0, cx, cy);
        }
    }
    Ok(slots)
}

/// _contract
fn contract(x: f64, y: f64, compactness: f64, centre: Option<V2>) -> (f64, f64) {
    let c = match centre {
        Some(c) if !(x <= GK_DEPTH_LIMIT || (compactness - 1.0).abs() < 1e-9) => c,
        _ => return (x, y),
    };
    let k = py_pow(compactness, -STATION_COMPACT_GAIN);
    (c[0] + (x - c[0]) * k, c[1] + (y - c[1]) * k)
}

/// _shift_depth
fn shift_depth(x: f64, offensiveness: f64) -> f64 {
    if x <= GK_DEPTH_LIMIT {
        return x;
    }
    let shifted = x + (x - GK_DEPTH_LIMIT) * (offensiveness - 1.0) * STATION_DEPTH_GAIN;
    py_min(PITCH_LENGTH - STATION_DEPTH_MARGIN, py_max(GK_DEPTH_LIMIT, shifted))
}

/// _spread_width
fn spread_width(y: f64, breadth: f64) -> f64 {
    let half = PITCH_WIDTH / 2.0;
    let spread = y + (y - half) * (breadth - 1.0) * STATION_BREADTH_GAIN;
    py_min(PITCH_WIDTH - STATION_BREADTH_MARGIN, py_max(STATION_BREADTH_MARGIN, spread))
}

/// slot_position(x, y, direction, offensiveness, breadth, compactness, centre)
pub fn slot_position(x: f64, y: f64, direction: i64, offensiveness: f64, breadth: f64, compactness: f64, centre: Option<V2>) -> V2 {
    let (x, y) = contract(x, y, compactness, centre);
    let x = shift_depth(x, offensiveness);
    let y = spread_width(y, breadth);
    if direction == -1 {
        [PITCH_LENGTH - x, PITCH_WIDTH - y]
    } else {
        [x, y]
    }
}

/// apply_formation(team, name): re-station a team (name None: its own formation).  Rewrites `position` and
/// `assigned_pos` of its players, clears last_off_ball_target; custom slots / runs are dropped for a new shape.
pub fn apply_formation(state: &mut GameState, team_id: i64, name: Option<&str>) -> Result<(), String> {
    let name: String = match name {
        Some(n) if !n.is_empty() => n.to_string(), // Python: `name or team.tactics.formation`
        _ => state.team(team_id).tactics.formation.clone(),
    };
    if name != state.team(team_id).tactics.formation {
        let t = state.team_mut(team_id);
        t.tactics.custom_slots = Vec::new();
        t.tactics.custom_runs = Vec::new();
    }
    let slots = formation_slots(&name, &state.team(team_id).tactics.custom_slots)?;
    let outfield: Vec<(f64, f64)> = slots.iter().filter(|(_, x, _)| *x > GK_DEPTH_LIMIT).map(|&(_, x, y)| (x, y)).collect();
    let xs: Vec<f64> = outfield.iter().map(|(x, _)| *x).collect();
    let ys: Vec<f64> = outfield.iter().map(|(_, y)| *y).collect();
    let n = outfield.len() as f64;
    let centre = [py_sum(&xs) / n, py_sum(&ys) / n];
    let direction = state.team(team_id).direction;
    let idxs = state.team(team_id).players.clone();
    for (&pi, &(position, x, y)) in idxs.iter().zip(slots.iter()) {
        let (o, b, c) = {
            let (p, t) = (&state.players[pi], state.team(team_id));
            (offensiveness_bias(p, t), breadth_bias(p, t), compactness_bias(p, t))
        };
        let p = &mut state.players[pi];
        p.position = position;
        p.assigned_pos = slot_position(x, y, direction, o, b, c, Some(centre));
        p.last_off_ball_target = None;
    }
    state.team_mut(team_id).tactics.formation = name;
    Ok(())
}

// ---- Python twins ----------------------------------------------------------------------------------------------

use crate::bridge;

fn slots_py(s: Vec<Slot>) -> Vec<(String, f64, f64)> {
    s.into_iter().map(|(p, x, y)| (p.name().to_string(), x, y)).collect()
}

#[pyfunction]
fn tw_clamp_custom(x: f64, y: f64) -> (f64, f64) { clamp_custom(x, y) }
#[pyfunction]
fn tw_formation_slots(name: &str, custom: Vec<(i64, f64, f64)>) -> PyResult<Vec<(String, f64, f64)>> {
    formation_slots(name, &custom).map(slots_py).map_err(pyo3::exceptions::PyKeyError::new_err)
}
#[pyfunction]
#[pyo3(signature = (x, y, direction, offensiveness, breadth, compactness, centre=None))]
fn tw_slot_position(x: f64, y: f64, direction: i64, offensiveness: f64, breadth: f64, compactness: f64, centre: Option<V2>) -> V2 {
    slot_position(x, y, direction, offensiveness, breadth, compactness, centre)
}
#[pyfunction]
#[pyo3(signature = (d, team_id, name=None))]
fn tw_apply_formation<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, team_id: i64, name: Option<&str>) -> PyResult<Bound<'py, PyDict>> {
    let mut st = bridge::load(d)?;
    apply_formation(&mut st, team_id, name).map_err(pyo3::exceptions::PyKeyError::new_err)?;
    bridge::dump(py, &st)
}
#[pyfunction]
fn tw_formation_names() -> Vec<String> { FORMATIONS.iter().map(|(n, _)| n.to_string()).collect() }

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tw_clamp_custom, m)?)?;
    m.add_function(wrap_pyfunction!(tw_formation_slots, m)?)?;
    m.add_function(wrap_pyfunction!(tw_slot_position, m)?)?;
    m.add_function(wrap_pyfunction!(tw_apply_formation, m)?)?;
    m.add_function(wrap_pyfunction!(tw_formation_names, m)?)?;
    Ok(())
}
