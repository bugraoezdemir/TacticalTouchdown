//! ball_flight.py, bit for bit.

use crate::consts::ball_flight::{AIR_DRAG_PER_M, P_EPS as EPS};
use crate::consts::constants::{
    BALL_GRAVITY, BALL_STOP_THRESHOLD, BOUNCE_KEEP, BOUNCE_RESTITUTION, BOUNCE_STOP_VZ, LOFT_SPEED_MAX, RISING_REACH,
};
use crate::num::{self, crt, py_hypot, py_max, py_min, V2};
use pyo3::prelude::*;

pub fn air_dist(vh: f64, t: f64) -> f64 {
    let c = AIR_DRAG_PER_M;
    if c <= 0.0 {
        return vh * t;
    }
    crt::log1p(c * vh * py_max(t, 0.0)) / c
}

pub fn air_eq(dist: f64) -> f64 {
    let c = AIR_DRAG_PER_M;
    if c <= 0.0 {
        return dist;
    }
    if c * dist > 700.0 {
        return f64::INFINITY;
    }
    crt::expm1(c * dist) / c
}

pub fn air_ticks(vh: f64, dist: f64) -> f64 {
    air_eq(dist) / py_max(vh, EPS)
}

pub fn air_pace(vh: f64, t: f64) -> f64 {
    vh / (1.0 + AIR_DRAG_PER_M * vh * py_max(t, 0.0))
}

/// One tick in the air: (dx, dy, new vx, new vy).
pub fn _air_move(vx: f64, vy: f64) -> (f64, f64, f64, f64) {
    let c = AIR_DRAG_PER_M;
    if c <= 0.0 {
        return (vx, vy, vx, vy);
    }
    let s = py_hypot(vx, vy);
    if s <= EPS {
        return (0.0, 0.0, vx, vy);
    }
    let go = crt::log1p(c * s) / (c * s);
    let keep = 1.0 / (1.0 + c * s);
    (vx * go, vy * go, vx * keep, vy * keep)
}

pub fn airborne(height: f64, vz: f64) -> bool {
    height > EPS || vz > EPS
}

pub fn turned(vel: V2, angle: f64) -> V2 {
    let (c, s) = (crt::cos(angle), crt::sin(angle));
    [c * vel[0] - s * vel[1], s * vel[0] + c * vel[1]]
}

/// One tick of ball motion, in the air or along the ground: (pos, vel, height, vz).
pub fn step(pos: V2, vel: V2, height: f64, vz: f64, friction: f64, curl: f64) -> (V2, V2, f64, f64) {
    let (mut vel, mut height, mut vz) = (vel, height, vz);
    if airborne(height, vz) {
        vz -= BALL_GRAVITY;
        height += vz;
        if curl != 0.0 {
            vel = turned(vel, curl);
        }
        let (dx, dy, vx, vy) = _air_move(vel[0], vel[1]);
        let pos = num::add(pos, [dx, dy]);
        vel = [vx, vy];
        if height <= 0.0 {
            height = 0.0;
            let up = -vz * BOUNCE_RESTITUTION;
            vz = if up >= BOUNCE_STOP_VZ { up } else { 0.0 };
            vel = num::mul(vel, BOUNCE_KEEP);
        }
        return (pos, vel, height, vz);
    }
    let speed = py_hypot(vel[0], vel[1]);
    if speed > EPS {
        let new_speed = py_max(0.0, speed - friction);
        vel = num::mul(vel, new_speed / speed);
    }
    if py_hypot(vel[0], vel[1]) < BALL_STOP_THRESHOLD {
        vel = [0.0, 0.0];
    }
    (num::add(pos, vel), vel, 0.0, 0.0)
}

/// Where the ball is, and how high, at ticks 1..n.
pub fn trajectory(pos: V2, vel: V2, height: f64, vz: f64, friction: f64, n: usize) -> (Vec<V2>, Vec<f64>) {
    let mut pts: Vec<V2> = Vec::with_capacity(n);
    let mut hs: Vec<f64> = Vec::with_capacity(n);
    let (mut x, mut y) = (pos[0], pos[1]);
    let (mut vx, mut vy) = (vel[0], vel[1]);
    let (mut height, mut vz) = (height, vz);
    for _ in 0..n {
        if height > EPS || vz > EPS {
            vz -= BALL_GRAVITY;
            height += vz;
            let (dx, dy, nvx, nvy) = _air_move(vx, vy);
            vx = nvx;
            vy = nvy;
            x += dx;
            y += dy;
            if height <= 0.0 {
                height = 0.0;
                let up = -vz * BOUNCE_RESTITUTION;
                vz = if up >= BOUNCE_STOP_VZ { up } else { 0.0 };
                vx *= BOUNCE_KEEP;
                vy *= BOUNCE_KEEP;
            }
        } else {
            let s = py_hypot(vx, vy);
            if s > EPS {
                let k = py_max(0.0, s - friction) / s;
                vx *= k;
                vy *= k;
            }
            if py_hypot(vx, vy) < BALL_STOP_THRESHOLD {
                vx = 0.0;
                vy = 0.0;
            }
            x += vx;
            y += vy;
        }
        pts.push([x, y]);
        hs.push(height);
    }
    (pts, hs)
}

/// Which samples of a trajectory a player can touch.
pub fn within_reach(height0: f64, hs: &[f64], ceiling: f64) -> Vec<bool> {
    let cap = py_min(ceiling, RISING_REACH);
    (0..hs.len())
        .map(|i| {
            let prev = if i == 0 { height0 } else { hs[i - 1] };
            let rising = hs[i] > prev;
            hs[i] <= if rising { cap } else { ceiling }
        })
        .collect()
}

pub fn height_at(vz0: f64, t: f64) -> f64 {
    vz0 * t - BALL_GRAVITY * t * (t + 1.0) / 2.0
}

pub fn height_after(height: f64, vz: f64, t: f64) -> f64 {
    height + vz * t - BALL_GRAVITY * t * (t + 1.0) / 2.0
}

/// (horizontal speed, vz0, ticks)
pub fn drive_launch(dist: f64, height: f64, pace: f64) -> (f64, f64, f64) {
    let mut vh = pace;
    let eq = air_eq(dist);
    let mut vz0 = 0.0;
    for _ in 0..2 {
        let t = eq / vh;
        vz0 = (height + BALL_GRAVITY * t * (t + 1.0) / 2.0) / t;
        vh = py_max(pace * pace - vz0 * vz0, 1e-9).sqrt();
    }
    (vh, vz0, eq / vh)
}

pub fn bend_start(curl: f64, ticks: f64) -> f64 {
    -curl * (ticks + 1.0) / 2.0
}

pub fn arc_point(origin: V2, target: V2, share: f64, turn: f64) -> V2 {
    let chord = num::sub(target, origin);
    let bulge = 0.5 * turn * share * (1.0 - share);
    num::add(num::add(origin, num::mul(chord, share)), num::mul([chord[1], -chord[0]], bulge))
}

/// (y, height) where a ball in flight reaches `goal_x`, on its arc; None if it comes down or turns back first.
pub fn crossing(pos: V2, vel: V2, height: f64, vz: f64, curl: f64, goal_x: f64) -> Option<(f64, f64)> {
    let (mut x, mut y) = (pos[0], pos[1]);
    let (mut vx, mut vy) = (vel[0], vel[1]);
    let (mut height, mut vz) = (height, vz);
    let (c, s) = (crt::cos(curl), crt::sin(curl));
    let side = goal_x - x;
    while (goal_x - x) * side > 0.0 {
        if vx * side <= 0.0 {
            return None;
        }
        vz -= BALL_GRAVITY;
        height += vz;
        if height <= 0.0 {
            return None;
        }
        let (nvx, nvy) = (c * vx - s * vy, s * vx + c * vy);
        vx = nvx;
        vy = nvy;
        let (dx, dy, nvx, nvy) = _air_move(vx, vy);
        vx = nvx;
        vy = nvy;
        x += dx;
        y += dy;
    }
    Some((y, height))
}

pub fn chip_launch(dist: f64, height: f64, angle_deg: f64, pace: f64) -> Option<(f64, f64, f64)> {
    let eq = air_eq(dist);
    let span = eq * crt::tan(num::radians(angle_deg)) - height;
    if span <= EPS {
        return None;
    }
    let t = (-1.0 + (1.0 + 8.0 * span / BALL_GRAVITY).sqrt()) / 2.0;
    let vh = eq / t;
    let vz0 = (height + BALL_GRAVITY * t * (t + 1.0) / 2.0) / t;
    if py_hypot(vh, vz0) > pace {
        return None;
    }
    Some((vh, vz0, t))
}

pub fn flight_ticks(vz0: f64) -> f64 {
    py_max(0.0, 2.0 * vz0 / BALL_GRAVITY - 1.0)
}

/// Ticks (rising, falling) at which the ball crosses `ceiling` metres.
pub fn below_window(vz0: f64, ceiling: f64) -> (f64, f64) {
    let g = BALL_GRAVITY;
    let (a, b, c) = (g / 2.0, g / 2.0 - vz0, ceiling);
    let disc = b * b - 4.0 * a * c;
    let t = flight_ticks(vz0);
    if disc <= 0.0 {
        return (t, t);
    }
    let r = disc.sqrt();
    (py_max(0.0, (-b - r) / (2.0 * a)), py_min(t, (-b + r) / (2.0 * a)))
}

pub fn loft_launch(dist: f64, angle_deg: f64) -> Option<(f64, f64, f64)> {
    if dist <= EPS {
        return None;
    }
    let tan = crt::tan(num::radians(angle_deg));
    let eq = air_eq(dist);
    let t = (-1.0 + (1.0 + 8.0 * eq * tan / BALL_GRAVITY).sqrt()) / 2.0;
    if t <= EPS {
        return None;
    }
    let vh = eq / t;
    let vz0 = BALL_GRAVITY * (t + 1.0) / 2.0;
    if py_hypot(vh, vz0) > LOFT_SPEED_MAX {
        return None;
    }
    Some((vh, vz0, t))
}

// ---- Python-callable twins ----

#[pyfunction]
fn ball_flight_air_dist(vh: f64, t: f64) -> f64 {
    air_dist(vh, t)
}
#[pyfunction]
fn ball_flight_air_eq(dist: f64) -> f64 {
    air_eq(dist)
}
#[pyfunction]
fn ball_flight_air_ticks(vh: f64, dist: f64) -> f64 {
    air_ticks(vh, dist)
}
#[pyfunction]
fn ball_flight_air_pace(vh: f64, t: f64) -> f64 {
    air_pace(vh, t)
}
#[pyfunction]
fn ball_flight_air_move(vx: f64, vy: f64) -> (f64, f64, f64, f64) {
    _air_move(vx, vy)
}
#[pyfunction]
fn ball_flight_airborne(height: f64, vz: f64) -> bool {
    airborne(height, vz)
}
#[pyfunction]
fn ball_flight_turned(vel: V2, angle: f64) -> V2 {
    turned(vel, angle)
}
#[pyfunction]
#[pyo3(signature = (pos, vel, height, vz, friction, curl=0.0))]
fn ball_flight_step(pos: V2, vel: V2, height: f64, vz: f64, friction: f64, curl: f64) -> (V2, V2, f64, f64) {
    step(pos, vel, height, vz, friction, curl)
}
#[pyfunction]
fn ball_flight_trajectory(pos: V2, vel: V2, height: f64, vz: f64, friction: f64, n: usize) -> (Vec<V2>, Vec<f64>) {
    trajectory(pos, vel, height, vz, friction, n)
}
#[pyfunction]
fn ball_flight_within_reach(height0: f64, hs: Vec<f64>, ceiling: f64) -> Vec<bool> {
    within_reach(height0, &hs, ceiling)
}
#[pyfunction]
fn ball_flight_height_at(vz0: f64, t: f64) -> f64 {
    height_at(vz0, t)
}
#[pyfunction]
fn ball_flight_height_after(height: f64, vz: f64, t: f64) -> f64 {
    height_after(height, vz, t)
}
#[pyfunction]
fn ball_flight_drive_launch(dist: f64, height: f64, pace: f64) -> (f64, f64, f64) {
    drive_launch(dist, height, pace)
}
#[pyfunction]
fn ball_flight_bend_start(curl: f64, ticks: f64) -> f64 {
    bend_start(curl, ticks)
}
#[pyfunction]
fn ball_flight_arc_point(origin: V2, target: V2, share: f64, turn: f64) -> V2 {
    arc_point(origin, target, share, turn)
}
#[pyfunction]
fn ball_flight_crossing(pos: V2, vel: V2, height: f64, vz: f64, curl: f64, goal_x: f64) -> Option<(f64, f64)> {
    crossing(pos, vel, height, vz, curl, goal_x)
}
#[pyfunction]
fn ball_flight_chip_launch(dist: f64, height: f64, angle_deg: f64, pace: f64) -> Option<(f64, f64, f64)> {
    chip_launch(dist, height, angle_deg, pace)
}
#[pyfunction]
fn ball_flight_flight_ticks(vz0: f64) -> f64 {
    flight_ticks(vz0)
}
#[pyfunction]
fn ball_flight_below_window(vz0: f64, ceiling: f64) -> (f64, f64) {
    below_window(vz0, ceiling)
}
#[pyfunction]
fn ball_flight_loft_launch(dist: f64, angle_deg: f64) -> Option<(f64, f64, f64)> {
    loft_launch(dist, angle_deg)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ball_flight_air_dist, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_air_eq, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_air_ticks, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_air_pace, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_air_move, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_airborne, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_turned, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_step, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_trajectory, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_within_reach, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_height_at, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_height_after, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_drive_launch, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_bend_start, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_arc_point, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_crossing, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_chip_launch, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_flight_ticks, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_below_window, m)?)?;
    m.add_function(wrap_pyfunction!(ball_flight_loft_launch, m)?)?;
    Ok(())
}
