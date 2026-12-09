//! ball_physics.py, bit for bit (lru_cache is only a cache: carry_distance is ported plainly).

use crate::consts::ball_physics::P_EPS as EPS;
use crate::consts::constants::{BALL_STOP_THRESHOLD, PASS_SPEED_MIN, PASS_TICKS_BASE, PASS_TICKS_PER_M};
use crate::num::{np_maximum, py_max, py_min};
use pyo3::prelude::*;

/// carry_distance(speed, friction, stop_threshold=BALL_STOP_THRESHOLD)
pub fn carry_distance(speed: f64, friction: f64, stop_threshold: f64) -> f64 {
    if speed < EPS || speed <= stop_threshold {
        return 0.0;
    }
    if friction <= EPS {
        return f64::INFINITY;
    }
    // math.floor gives ints; they are exact in f64 for any realistic value
    let mut n = ((speed - stop_threshold) / friction).floor() + 1.0;
    let m = (speed / friction).floor();
    if m < n {
        n = m; // Python min() of two ints
    }
    if n <= 0.0 {
        return 0.0;
    }
    n * speed - friction * n * (n + 1.0) / 2.0
}

pub fn carry_distance_default(speed: f64, friction: f64) -> f64 {
    carry_distance(speed, friction, BALL_STOP_THRESHOLD)
}

pub fn travel_ticks(speed: f64, friction: f64, dist: f64) -> f64 {
    if dist <= 0.0 {
        return 0.0;
    }
    if speed < EPS {
        return f64::INFINITY;
    }
    if dist > carry_distance_default(speed, friction) {
        return f64::INFINITY;
    }
    if friction <= EPS {
        return dist / speed;
    }
    let a = friction / 2.0;
    let b = friction / 2.0 - speed;
    let c = dist;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return f64::INFINITY;
    }
    (-b - disc.sqrt()) / (2.0 * a)
}

pub fn travel_distance(speed: f64, friction: f64, ticks: f64) -> f64 {
    if ticks <= 0.0 || speed < EPS {
        return 0.0;
    }
    if friction <= EPS {
        return speed * ticks;
    }
    let reach = speed * ticks - friction * ticks * (ticks + 1.0) / 2.0;
    py_min(py_max(0.0, reach), carry_distance_default(speed, friction))
}

pub fn weighted_speed(friction: f64, dist: f64, overrun: f64, max_speed: f64, stop_threshold: f64) -> f64 {
    let target = dist + py_max(0.0, overrun);
    if target <= 0.0 || friction <= EPS {
        return max_speed;
    }
    if carry_distance(max_speed, friction, stop_threshold) <= target {
        return max_speed;
    }
    let (mut low, mut high) = (stop_threshold, max_speed);
    for _ in 0..24 {
        let mid = 0.5 * (low + high);
        if carry_distance(mid, friction, stop_threshold) < target {
            low = mid;
        } else {
            high = mid;
        }
    }
    high
}

pub fn speed_for_arrival(friction: f64, dist: f64, ticks: f64) -> f64 {
    if ticks <= 0.0 || dist <= 0.0 {
        return 0.0;
    }
    dist / ticks + friction * (ticks + 1.0) / 2.0
}

pub fn nominal_pass_speeds(friction: f64, dists: &[f64]) -> Vec<f64> {
    dists
        .iter()
        .map(|&d| {
            let ticks = PASS_TICKS_BASE + PASS_TICKS_PER_M * d;
            let ok = d > 0.0 && ticks > 0.0;
            let arrival = if ok { d / ticks + friction * (ticks + 1.0) / 2.0 } else { 0.0 };
            if d <= 0.0 {
                PASS_SPEED_MIN
            } else {
                np_maximum(PASS_SPEED_MIN, arrival)
            }
        })
        .collect()
}

pub fn nominal_pass_speed(friction: f64, dist: f64) -> f64 {
    if dist <= 0.0 {
        return PASS_SPEED_MIN;
    }
    let ticks = PASS_TICKS_BASE + PASS_TICKS_PER_M * dist;
    py_max(PASS_SPEED_MIN, speed_for_arrival(friction, dist, ticks))
}

#[pyfunction]
#[pyo3(signature = (speed, friction, stop_threshold=BALL_STOP_THRESHOLD))]
fn ball_physics_carry_distance(speed: f64, friction: f64, stop_threshold: f64) -> f64 {
    carry_distance(speed, friction, stop_threshold)
}
#[pyfunction]
fn ball_physics_travel_ticks(speed: f64, friction: f64, dist: f64) -> f64 {
    travel_ticks(speed, friction, dist)
}
#[pyfunction]
fn ball_physics_travel_distance(speed: f64, friction: f64, ticks: f64) -> f64 {
    travel_distance(speed, friction, ticks)
}
#[pyfunction]
#[pyo3(signature = (friction, dist, overrun, max_speed, stop_threshold=BALL_STOP_THRESHOLD))]
fn ball_physics_weighted_speed(friction: f64, dist: f64, overrun: f64, max_speed: f64, stop_threshold: f64) -> f64 {
    weighted_speed(friction, dist, overrun, max_speed, stop_threshold)
}
#[pyfunction]
fn ball_physics_speed_for_arrival(friction: f64, dist: f64, ticks: f64) -> f64 {
    speed_for_arrival(friction, dist, ticks)
}
#[pyfunction]
fn ball_physics_nominal_pass_speeds(friction: f64, dists: Vec<f64>) -> Vec<f64> {
    nominal_pass_speeds(friction, &dists)
}
#[pyfunction]
fn ball_physics_nominal_pass_speed(friction: f64, dist: f64) -> f64 {
    nominal_pass_speed(friction, dist)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ball_physics_carry_distance, m)?)?;
    m.add_function(wrap_pyfunction!(ball_physics_travel_ticks, m)?)?;
    m.add_function(wrap_pyfunction!(ball_physics_travel_distance, m)?)?;
    m.add_function(wrap_pyfunction!(ball_physics_weighted_speed, m)?)?;
    m.add_function(wrap_pyfunction!(ball_physics_speed_for_arrival, m)?)?;
    m.add_function(wrap_pyfunction!(ball_physics_nominal_pass_speeds, m)?)?;
    m.add_function(wrap_pyfunction!(ball_physics_nominal_pass_speed, m)?)?;
    Ok(())
}
