//! Python-callable twins of interception.rs (names i_*), for parity_wD/. Players are indices into WState's `players`.

use super::*;
use crate::wstate::WState;

fn ps<'a>(w: &'a WState, idx: &[usize]) -> Vec<&'a Player> {
    idx.iter().map(|&i| &w.st.players[i]).collect()
}

#[pyfunction]
fn i_shift_logit(p: f64, shift: f64, slope: f64) -> f64 {
    shift_logit(p, shift, slope)
}
#[pyfunction]
fn i_control_radius(w: &WState, p: usize) -> f64 {
    control_radius(&w.st.players[p])
}
#[pyfunction]
fn i_keeper_reach(w: &WState, p: usize, height: f64) -> f64 {
    keeper_reach(&w.st.players[p], height)
}
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn i_opponent_risk(w: &WState, opp: usize, origin: V2, target: V2, speed: f64, friction: f64, reaction_ticks: f64, is_shot: bool,
                   delay_ticks: f64, struck: bool, reach: Option<f64>, read: bool) -> f64 {
    opponent_risk(&w.st.players[opp], origin, target, speed, friction,
                  &RiskOpts { reaction_ticks, is_shot, delay_ticks, struck, reach, read })
}
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn i_route_survival(w: &WState, origin: V2, target: V2, speed: f64, friction: f64, blockers: Vec<usize>, exclude_ids: Vec<i64>,
                    is_shot: bool, delay_ticks: f64, struck: bool, read: bool, keeper_shift: Option<f64>) -> f64 {
    route_survival(origin, target, speed, friction, &ps(w, &blockers),
                   &SurvOpts { exclude_ids: &exclude_ids, is_shot, delay_ticks, struck, read, keeper_shift })
}
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn i_lofted_survival(w: &WState, origin: V2, target: V2, vh: f64, vz0: f64, blockers: Vec<usize>, exclude_ids: Vec<i64>, upto: f64,
                     delay_ticks: f64) -> f64 {
    lofted_survival(origin, target, vh, vz0, &ps(w, &blockers), &exclude_ids, upto, delay_ticks)
}
#[pyfunction]
fn i_caught_out(keeper_pos: V2, goal_x: f64) -> bool {
    caught_out(keeper_pos, goal_x)
}
#[pyfunction]
fn i_bend_miss(w: &WState, keeper: usize, origin: V2, target: V2, vh: f64, curl: f64) -> f64 {
    bend_miss(&w.st.players[keeper], origin, target, vh, curl)
}
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn i_lofted_shot_survival(w: &WState, origin: V2, target: V2, vh: f64, vz0: f64, blockers: Vec<usize>, curl: f64, delay_ticks: f64,
                          keeper_shift: Option<f64>) -> f64 {
    lofted_shot_survival(origin, target, vh, vz0, &ps(w, &blockers), curl, delay_ticks, keeper_shift)
}
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn i_route_survival_many(w: &WState, origin: V2, targets: Vec<V2>, speeds: Vec<f64>, friction: f64, blockers: Vec<usize>,
                         delays: Option<Vec<f64>>, read: bool) -> Vec<f64> {
    route_survival_many(origin, &targets, &speeds, friction, &ps(w, &blockers), delays.as_deref(), read)
}
#[pyfunction]
fn i_travel_ticks_many(speed: f64, friction: f64, dist: f64) -> f64 {
    travel_ticks_many(speed, friction, dist)
}
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn i_rust_worst(w: &WState, origin: V2, targets: Vec<V2>, speeds: Vec<f64>, delays: Vec<f64>, friction: f64, opps: Vec<usize>,
                struck: bool, read: bool) -> Vec<f64> {
    rust_worst(origin, &targets, &speeds, &delays, friction, &ps(w, &opps), struck, read)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(i_shift_logit, m)?)?;
    m.add_function(wrap_pyfunction!(i_control_radius, m)?)?;
    m.add_function(wrap_pyfunction!(i_keeper_reach, m)?)?;
    m.add_function(wrap_pyfunction!(i_opponent_risk, m)?)?;
    m.add_function(wrap_pyfunction!(i_route_survival, m)?)?;
    m.add_function(wrap_pyfunction!(i_lofted_survival, m)?)?;
    m.add_function(wrap_pyfunction!(i_caught_out, m)?)?;
    m.add_function(wrap_pyfunction!(i_bend_miss, m)?)?;
    m.add_function(wrap_pyfunction!(i_lofted_shot_survival, m)?)?;
    m.add_function(wrap_pyfunction!(i_route_survival_many, m)?)?;
    m.add_function(wrap_pyfunction!(i_travel_ticks_many, m)?)?;
    m.add_function(wrap_pyfunction!(i_rust_worst, m)?)?;
    Ok(())
}
