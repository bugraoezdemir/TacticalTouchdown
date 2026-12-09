//! Python-callable twins of kinematics.rs (names k_*), for parity_wB/.

use super::*;
use numpy::ndarray::{ArrayD, Axis, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArray1, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyRuntimeError, PyValueError};

fn table() -> PyResult<&'static GripTable> {
    grip_table().ok_or_else(|| PyRuntimeError::new_err("grip table not set"))
}

#[pyfunction(name = "k_angle_off")]
fn py_angle_off(f: [f64; 2], d: [f64; 2]) -> f64 {
    angle_off(f, d)
}
#[pyfunction(name = "k_turn_rate")]
fn py_turn_rate(speed: f64, top: f64) -> f64 {
    turn_rate(speed, top)
}
#[pyfunction(name = "k_turn_share")]
fn py_turn_share(share: f64) -> f64 {
    turn_share(share)
}
#[pyfunction(name = "k_turn_toward")]
fn py_turn_toward(f: [f64; 2], look: [f64; 2], rate: f64) -> [f64; 2] {
    turn_toward(f, look, rate)
}
#[pyfunction(name = "k_facing_share")]
fn py_facing_share(f: Option<[f64; 2]>, d: [f64; 2]) -> f64 {
    facing_share(f, d)
}
#[pyfunction(name = "k_facing_cap")]
fn py_facing_cap(desired: [f64; 2], f: Option<[f64; 2]>, top: f64) -> [f64; 2] {
    facing_cap(desired, f, top)
}
#[pyfunction(name = "k_kick_turn_ticks")]
fn py_kick_turn_ticks(f: Option<[f64; 2]>, d: [f64; 2], speed: f64, top: f64) -> f64 {
    kick_turn_ticks(f, d, speed, top)
}
#[pyfunction(name = "k_turn_brake_desired")]
fn py_turn_brake_desired(f: [f64; 2], v: [f64; 2], top: f64) -> [f64; 2] {
    turn_brake_desired(f, v, top)
}
#[pyfunction(name = "k_turn_ticks")]
fn py_turn_ticks(share: f64, rest: f64) -> f64 {
    turn_ticks(share, rest)
}
#[pyfunction(name = "k_turn_table")]
fn py_turn_table() -> Vec<f64> {
    turn_table().to_vec()
}
#[pyfunction(name = "k_turn_axes")]
fn py_turn_axes() -> (Vec<f64>, Vec<f64>) {
    (tt_s().to_vec(), tt_a().to_vec())
}
#[pyfunction(name = "k_drift")]
fn py_drift(n: f64) -> f64 {
    drift(n)
}
#[pyfunction(name = "k_step_velocity")]
fn py_step_velocity(v: [f64; 2], d: [f64; 2], top: f64) -> [f64; 2] {
    step_velocity(v, d, top)
}
#[pyfunction(name = "k_step_velocity_rows")]
fn py_step_velocity_rows(v: Vec<[f64; 2]>, d: Vec<[f64; 2]>, top: f64) -> Vec<[f64; 2]> {
    step_velocity_rows(&v, &d, top)
}
#[pyfunction(name = "k_grip_limited")]
fn py_grip_limited(v: [f64; 2], dv: [f64; 2], top: f64) -> [f64; 2] {
    grip_limited(v, dv, top)
}
#[pyfunction(name = "k_desired_velocity")]
#[pyo3(signature = (pos, target, cap, arrive=true, target_velocity=None, arrive_taus=ARRIVE_TAUS))]
fn py_desired_velocity(pos: [f64; 2], target: [f64; 2], cap: f64, arrive: bool, target_velocity: Option<[f64; 2]>, arrive_taus: f64) -> [f64; 2] {
    desired_velocity(pos, target, cap, arrive, target_velocity, arrive_taus)
}
#[pyfunction(name = "k_pursuit_velocity")]
#[pyo3(signature = (pos, vel, target, cap, reach=0.0))]
fn py_pursuit_velocity(pos: [f64; 2], vel: [f64; 2], target: [f64; 2], cap: f64, reach: f64) -> [f64; 2] {
    pursuit_velocity(pos, vel, target, cap, reach)
}
#[pyfunction(name = "k_corner_speed")]
#[pyo3(signature = (vx, vy, ox, oy, top, reach=0.0))]
fn py_corner_speed(vx: f64, vy: f64, ox: f64, oy: f64, top: f64, reach: f64) -> f64 {
    corner_speed(vx, vy, ox, oy, top, reach)
}
#[pyfunction(name = "k_reach_distance")]
#[pyo3(signature = (top, ticks, v0=0.0))]
fn py_reach_distance(top: f64, ticks: f64, v0: f64) -> f64 {
    reach_distance(top, ticks, v0)
}
#[pyfunction(name = "k_set_grip_table")]
fn py_set_grip_table(flat: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
    set_grip_table(flat.as_slice()?.to_vec()).map_err(PyValueError::new_err)
}
#[pyfunction(name = "k_load_grip_table_npy")]
fn py_load_grip_table_npy(path: &str) -> PyResult<()> {
    load_grip_table_npy(path).map_err(PyValueError::new_err)
}
#[pyfunction(name = "k_grip_table")]
fn py_grip_table() -> PyResult<Vec<f64>> {
    Ok(table()?.flat.clone())
}
#[pyfunction(name = "k_grip_extra")]
fn py_grip_extra(s: f64, th: f64, d: f64, r: f64) -> PyResult<f64> {
    Ok(table()?.extra(s, th, d, r))
}
#[pyfunction(name = "k_reach_ticks_scalar_linear")]
#[allow(clippy::too_many_arguments)]
fn py_rtsl(px: f64, py: f64, vx: f64, vy: f64, top: f64, qx: f64, qy: f64, reach: f64) -> f64 {
    reach_ticks_scalar_linear(px, py, vx, vy, top, qx, qy, reach)
}
#[pyfunction(name = "k_reach_ticks_scalar")]
#[allow(clippy::too_many_arguments)]
fn py_rts(px: f64, py: f64, vx: f64, vy: f64, top: f64, qx: f64, qy: f64, reach: f64) -> PyResult<f64> {
    Ok(solve_grip(table()?, qx - px, qy - py, vx, vy, top, reach))
}
#[pyfunction(name = "k_reach_ticks_faced")]
#[allow(clippy::too_many_arguments)]
fn py_rtf(px: f64, py: f64, vx: f64, vy: f64, top: f64, qx: f64, qy: f64, reach: f64, fx: f64, fy: f64) -> PyResult<f64> {
    Ok(solve_faced(table()?, qx - px, qy - py, vx, vy, top, reach, fx, fy))
}
#[pyfunction(name = "k_facing_extra")]
#[allow(clippy::too_many_arguments)]
fn py_facing_extra(px: f64, py: f64, vx: f64, vy: f64, top: f64, qx: f64, qy: f64, reach: f64, fx: f64, fy: f64) -> PyResult<f64> {
    Ok(face_extra(table()?, qx - px, qy - py, vx, vy, top, reach, fx, fy))
}

/// fb_core's `many`: broadcast over any leading shape; grip=false -> the plain law; facing -> faced.
#[pyfunction(name = "k_reach_many")]
#[pyo3(signature = (pos, vel, top, point, reach, grip, facing=None))]
#[allow(clippy::too_many_arguments)]
fn py_reach_many<'py>(
    py: Python<'py>,
    pos: PyReadonlyArrayDyn<'py, f64>,
    vel: PyReadonlyArrayDyn<'py, f64>,
    top: PyReadonlyArrayDyn<'py, f64>,
    point: PyReadonlyArrayDyn<'py, f64>,
    reach: PyReadonlyArrayDyn<'py, f64>,
    grip: bool,
    facing: Option<PyReadonlyArrayDyn<'py, f64>>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let tab = if grip || facing.is_some() { Some(table()?) } else { None };
    let split = |a: &numpy::ndarray::ArrayViewD<'_, f64>| -> PyResult<_> {
        let last = a.ndim().checked_sub(1).filter(|&l| a.shape()[l] == 2).ok_or_else(|| PyValueError::new_err("expected (..., 2)"))?;
        Ok((a.index_axis(Axis(last), 0).to_owned(), a.index_axis(Axis(last), 1).to_owned()))
    };
    let (pa, va, qa, ta, ra) = (pos.as_array(), vel.as_array(), point.as_array(), top.as_array(), reach.as_array());
    let (px, py_) = split(&pa)?;
    let (vx, vy) = split(&va)?;
    let (qx, qy) = split(&qa)?;
    let fa = facing.as_ref().map(|f| f.as_array());
    let face_xy = match fa.as_ref() {
        Some(f) => Some(split(f)?),
        None => None,
    };
    let mut shapes: Vec<Vec<usize>> = vec![px.shape().to_vec(), vx.shape().to_vec(), qx.shape().to_vec(), ta.shape().to_vec(), ra.shape().to_vec()];
    if let Some((fx, _)) = face_xy.as_ref() {
        shapes.push(fx.shape().to_vec());
    }
    let rank = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut shape = vec![1usize; rank];
    for s in &shapes {
        let skip = rank - s.len();
        for (i, &d) in s.iter().enumerate() {
            let slot = &mut shape[skip + i];
            if d != 1 {
                if *slot != 1 && *slot != d {
                    return Err(PyValueError::new_err("shapes do not broadcast"));
                }
                *slot = d;
            }
        }
    }
    let dim = IxDyn(&shape);
    let bad = || PyValueError::new_err("shapes do not broadcast");
    let flat = |a: numpy::ndarray::ArrayViewD<'_, f64>| -> PyResult<Vec<f64>> { Ok(a.broadcast(dim.clone()).ok_or_else(bad)?.iter().copied().collect()) };
    let (px, py_, vx, vy, qx, qy) = (flat(px.view())?, flat(py_.view())?, flat(vx.view())?, flat(vy.view())?, flat(qx.view())?, flat(qy.view())?);
    let (tops, reaches) = (flat(ta.view())?, flat(ra.view())?);
    let fv = match face_xy.as_ref() {
        Some((a, b)) => Some((flat(a.view())?, flat(b.view())?)),
        None => None,
    };
    let n: usize = shape.iter().product();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (ox, oy) = (qx[i] - px[i], qy[i] - py_[i]);
        out.push(match (&fv, tab) {
            (Some((fx, fy)), Some(t)) => solve_faced(t, ox, oy, vx[i], vy[i], tops[i], reaches[i], fx[i], fy[i]),
            (None, Some(t)) => solve_grip(t, ox, oy, vx[i], vy[i], tops[i], reaches[i]),
            _ => solve_linear(ox, oy, vx[i], vy[i], tops[i], reaches[i]),
        });
    }
    let out = ArrayD::from_shape_vec(dim, out).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}

fn player_facing(p: &Bound<'_, PyAny>) -> PyResult<Option<V2>> {
    let f = p.getattr("facing")?;
    if f.is_none() {
        Ok(None)
    } else {
        Ok(Some(f.extract::<[f64; 2]>()?))
    }
}
#[pyfunction(name = "k_faces_of")]
fn py_faces_of(players: Vec<Bound<'_, PyAny>>) -> PyResult<Option<Vec<[f64; 2]>>> {
    if !(FACE_PLAN && GRIP) {
        return Ok(None);
    }
    let mut v = Vec::new();
    for p in &players {
        v.push(player_facing(p)?.unwrap_or([0.0, 0.0]));
    }
    Ok(Some(v))
}
#[pyfunction(name = "k_faces_if")]
fn py_faces_if(players: Vec<Bound<'_, PyAny>>, foresight: bool) -> PyResult<Option<Vec<[f64; 2]>>> {
    if !(foresight && !players.is_empty()) {
        return Ok(None);
    }
    let mut v = Vec::new();
    for p in &players {
        v.push(player_facing(p)?.unwrap_or([0.0, 0.0]));
    }
    Ok(Some(v))
}
#[pyfunction(name = "k_face_of")]
fn py_face_of(player: &Bound<'_, PyAny>) -> PyResult<Option<[f64; 2]>> {
    if FACE_PLAN && GRIP {
        player_facing(player)
    } else {
        Ok(None)
    }
}
#[pyfunction(name = "k_foresight")]
#[pyo3(signature = (teams=None, decider=None))]
fn py_foresight(teams: Option<Vec<i64>>, decider: Option<i64>) -> bool {
    foresight(teams.as_deref(), decider)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_angle_off, m)?)?;
    m.add_function(wrap_pyfunction!(py_turn_rate, m)?)?;
    m.add_function(wrap_pyfunction!(py_turn_share, m)?)?;
    m.add_function(wrap_pyfunction!(py_turn_toward, m)?)?;
    m.add_function(wrap_pyfunction!(py_facing_share, m)?)?;
    m.add_function(wrap_pyfunction!(py_facing_cap, m)?)?;
    m.add_function(wrap_pyfunction!(py_kick_turn_ticks, m)?)?;
    m.add_function(wrap_pyfunction!(py_turn_brake_desired, m)?)?;
    m.add_function(wrap_pyfunction!(py_turn_ticks, m)?)?;
    m.add_function(wrap_pyfunction!(py_turn_table, m)?)?;
    m.add_function(wrap_pyfunction!(py_turn_axes, m)?)?;
    m.add_function(wrap_pyfunction!(py_drift, m)?)?;
    m.add_function(wrap_pyfunction!(py_step_velocity, m)?)?;
    m.add_function(wrap_pyfunction!(py_step_velocity_rows, m)?)?;
    m.add_function(wrap_pyfunction!(py_grip_limited, m)?)?;
    m.add_function(wrap_pyfunction!(py_desired_velocity, m)?)?;
    m.add_function(wrap_pyfunction!(py_pursuit_velocity, m)?)?;
    m.add_function(wrap_pyfunction!(py_corner_speed, m)?)?;
    m.add_function(wrap_pyfunction!(py_reach_distance, m)?)?;
    m.add_function(wrap_pyfunction!(py_set_grip_table, m)?)?;
    m.add_function(wrap_pyfunction!(py_load_grip_table_npy, m)?)?;
    m.add_function(wrap_pyfunction!(py_grip_table, m)?)?;
    m.add_function(wrap_pyfunction!(py_grip_extra, m)?)?;
    m.add_function(wrap_pyfunction!(py_rtsl, m)?)?;
    m.add_function(wrap_pyfunction!(py_rts, m)?)?;
    m.add_function(wrap_pyfunction!(py_rtf, m)?)?;
    m.add_function(wrap_pyfunction!(py_facing_extra, m)?)?;
    m.add_function(wrap_pyfunction!(py_reach_many, m)?)?;
    m.add_function(wrap_pyfunction!(py_faces_of, m)?)?;
    m.add_function(wrap_pyfunction!(py_faces_if, m)?)?;
    m.add_function(wrap_pyfunction!(py_face_of, m)?)?;
    m.add_function(wrap_pyfunction!(py_foresight, m)?)?;
    Ok(())
}
