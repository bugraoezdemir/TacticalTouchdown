//! decisions/marginal.py: how much do *I* add to what my team already achieves (FB_INERTIA=1).
//!
//! Left out (dead with kinematics.INERTIA on): `_reach_probability` and the non-inertial branches of
//! `player_risk_at` and `marginal_contribution` (the advanced-along-the-path form).

use crate::consts::constants::RISK_TAU;
use crate::kinematics;
use crate::models::{GameState, Player};
use crate::num::{crt, V2};
use pyo3::prelude::*;

/// _arrives_in_time.
pub fn arrives_in_time(t_needed: f64, t_available: f64) -> f64 {
    1.0 / (1.0 + crt::exp(-(t_available - t_needed) / RISK_TAU))
}

/// _inertial_risk: his time from how he is actually moving, no reaction delay.
pub fn inertial_risk(player: &Player, point: V2, t_available: f64) -> f64 {
    if player.speed <= 1e-9 || t_available == f64::INFINITY {
        return 0.0;
    }
    let t_needed = kinematics::reach_ticks(player.pos, player.velocity, player.speed, point, 0.0, None);
    arrives_in_time(t_needed, t_available)
}

/// player_risk_at: P(this player reaches `point` within `t_available` ticks). In [0, 1].
pub fn player_risk_at(player: &Player, point: V2, t_available: f64) -> f64 {
    inertial_risk(player, point, t_available)
}

/// marginal_contribution: (marginal, cover) for `me` contesting `point`. `committed` is [(player_id, chosen_target)]
/// for teammates who already decided this tick (under inertia only the ids matter).
pub fn marginal_contribution(me: &Player, point: V2, t_available: f64, committed: &[(i64, V2)], state: &GameState) -> (f64, f64) {
    let mut survive = 1.0;
    for &(pid, _target) in committed {
        if pid == me.player_id {
            continue;
        }
        let mate = match state.get_player(pid) {
            Some(m) => m,
            None => continue,
        };
        if mate.speed <= 1e-9 {
            continue;
        }
        survive *= 1.0 - inertial_risk(mate, point, t_available);
        if survive < 1e-6 {
            break;
        }
    }
    let r_me = player_risk_at(me, point, t_available);
    (survive * r_me, 1.0 - survive)
}

use crate::wstate::WState;

#[pyfunction]
fn m_arrives_in_time(t_needed: f64, t_available: f64) -> f64 {
    arrives_in_time(t_needed, t_available)
}
#[pyfunction]
fn m_player_risk_at(w: &WState, p: usize, point: V2, t_available: f64) -> f64 {
    player_risk_at(&w.st.players[p], point, t_available)
}
#[pyfunction]
fn m_marginal_contribution(w: &WState, me: usize, point: V2, t_available: f64, committed: Vec<(i64, V2)>) -> (f64, f64) {
    marginal_contribution(&w.st.players[me], point, t_available, &committed, &w.st)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(m_arrives_in_time, m)?)?;
    m.add_function(wrap_pyfunction!(m_player_risk_at, m)?)?;
    m.add_function(wrap_pyfunction!(m_marginal_contribution, m)?)?;
    Ok(())
}
