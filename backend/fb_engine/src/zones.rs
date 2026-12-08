//! decisions/zones.py: the six pitch zones.

use crate::consts::constants::{GOAL_CENTER_Y, PITCH_LENGTH, ZONE_CENTRAL_HALF_WIDTH};
use crate::consts::decisions_zones::P_THIRD;
use crate::num::V2;
use pyo3::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Zone {
    AttackingCentral,
    AttackingWing,
    MidfieldCentral,
    MidfieldWing,
    DefensiveCentral,
    DefensiveWing,
}

impl Zone {
    /// The Python enum's value (`Zone.X.value`).
    pub fn value(self) -> &'static str {
        match self {
            Zone::AttackingCentral => "attacking_central",
            Zone::AttackingWing => "attacking_wing",
            Zone::MidfieldCentral => "midfield_central",
            Zone::MidfieldWing => "midfield_wing",
            Zone::DefensiveCentral => "defensive_central",
            Zone::DefensiveWing => "defensive_wing",
        }
    }
}

/// classify_zone: which of the six zones `pos` falls in, for a team attacking toward `attacking_goal_x`.
pub fn classify_zone(pos: V2, attacking_goal_x: f64) -> Zone {
    let own_goal_x = PITCH_LENGTH - attacking_goal_x;
    let progress = (pos[0] - own_goal_x).abs();
    let central = (pos[1] - GOAL_CENTER_Y).abs() <= ZONE_CENTRAL_HALF_WIDTH;
    if progress >= 2.0 * P_THIRD {
        return if central { Zone::AttackingCentral } else { Zone::AttackingWing };
    }
    if progress >= P_THIRD {
        return if central { Zone::MidfieldCentral } else { Zone::MidfieldWing };
    }
    if central { Zone::DefensiveCentral } else { Zone::DefensiveWing }
}

#[pyfunction]
fn z_classify_zone(pos: V2, attacking_goal_x: f64) -> &'static str {
    classify_zone(pos, attacking_goal_x).value()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(z_classify_zone, m)?)?;
    Ok(())
}
