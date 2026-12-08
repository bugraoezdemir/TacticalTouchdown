//! geometry.py, bit for bit.

use crate::num::{self, V2};
use pyo3::prelude::*;

/// geometry.normalize: v / math.hypot(v), or zeros below 1e-9.
pub fn normalize(v: V2) -> V2 {
    let n = num::py_hypot(v[0], v[1]);
    if n > 1e-9 {
        num::div(v, n)
    } else {
        [0.0, 0.0]
    }
}

/// geometry.distance: math.hypot of the differences.
pub fn distance(a: V2, b: V2) -> f64 {
    num::py_hypot(a[0] - b[0], a[1] - b[1])
}

/// abs(np.cross(line_dir, point - line_origin)): np.cross of 2-vectors is a0*b1 - a1*b0.
pub fn perp_distance_unsigned(point: V2, line_origin: V2, line_dir: V2) -> f64 {
    let b = num::sub(point, line_origin);
    (line_dir[0] * b[1] - line_dir[1] * b[0]).abs()
}

/// np.dot(point - line_origin, line_dir).
pub fn project_onto_line(point: V2, line_origin: V2, line_dir: V2) -> f64 {
    num::dot2(num::sub(point, line_origin), line_dir)
}

pub fn point_segment_distance(point: V2, seg_start: V2, seg_end: V2) -> f64 {
    let (ax, ay) = (seg_start[0], seg_start[1]);
    let (sx, sy) = (seg_end[0] - ax, seg_end[1] - ay);
    let (px, py) = (point[0] - ax, point[1] - ay);
    let seg_len_sq = sx * sx + sy * sy;
    if seg_len_sq < 1e-18 {
        return num::py_hypot(px, py);
    }
    let mut t = (px * sx + py * sy) / seg_len_sq;
    t = num::py_min(1.0, num::py_max(0.0, t));
    num::py_hypot(px - sx * t, py - sy * t)
}

#[pyfunction]
fn geometry_normalize(v: V2) -> V2 {
    normalize(v)
}
#[pyfunction]
fn geometry_distance(a: V2, b: V2) -> f64 {
    distance(a, b)
}
#[pyfunction]
fn geometry_perp_distance_unsigned(p: V2, o: V2, d: V2) -> f64 {
    perp_distance_unsigned(p, o, d)
}
#[pyfunction]
fn geometry_project_onto_line(p: V2, o: V2, d: V2) -> f64 {
    project_onto_line(p, o, d)
}
#[pyfunction]
fn geometry_point_segment_distance(p: V2, a: V2, b: V2) -> f64 {
    point_segment_distance(p, a, b)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(geometry_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_distance, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_perp_distance_unsigned, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_project_onto_line, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_point_segment_distance, m)?)?;
    Ok(())
}
