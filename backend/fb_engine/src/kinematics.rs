//! kinematics.py (FB_INERTIA=1, FB_GRIP=1, FB_RUST=1; the other switches at their defaults, see consts/kinematics.rs).
//!
//! The reach solvers are the arithmetic of `backend/fb_core` (`Reach`), which is what the Python engine runs under
//! FB_RUST=1: C `hypot` (num::crt::c_hypot), C `exp`/`acos` (num::crt).  The rest follows kinematics.py line by line
//! (Python's `math.hypot` = num::py_hypot).
//!
//! The grip table is built by Python (`grip_table()`, cached on disk) and handed over once: `k_set_grip_table(flat)`
//! from Python, or `load_grip_table_npy(path)` from Rust.  The turn table is built here, the same way as Python.
//! Left out: CONE_REFUSALS / BODY_CONTACTS (counters); `_grip_extra` (array) / `_grip_args` / numpy `facing_extra`
//! (array fallbacks that are dead with FB_RUST=1: the fb_core `face_extra` below is what runs); FORESIGHT_TEAMS is
//! never set anywhere (always None), DECIDER only matters through it: `foresight` takes both as arguments.
//! The Python twins are in kinematics/twins.rs.

use crate::consts::constants::*;
use crate::consts::kinematics::*;
use crate::models::Player;
use crate::num::{self, crt, py_hypot, py_max, py_min, V2};
use pyo3::prelude::*;
use std::sync::OnceLock;

mod twins;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    twins::register(m)
}

const EPS: f64 = P_EPS;
const TOP_EDGE: f64 = 1.000001;

// ── facing and turning ───────────────────────────────────────────────────────

pub fn unit(x: f64, y: f64) -> Option<V2> {
    let n = py_hypot(x, y);
    if n > EPS {
        Some([x / n, y / n])
    } else {
        None
    }
}

#[inline]
fn clamp_unit(x: f64) -> f64 {
    py_max(-1.0, py_min(1.0, x))
}

pub fn angle_off(facing: V2, direction: V2) -> f64 {
    let f = unit(facing[0], facing[1]);
    let d = unit(direction[0], direction[1]);
    match (f, d) {
        (Some(f), Some(d)) => crt::acos(clamp_unit(f[0] * d[0] + f[1] * d[1])),
        _ => 0.0,
    }
}

/// turn_share with TURN_LAW "inverse" (the default), for one share.
pub fn turn_share(share: f64) -> f64 {
    num::np_minimum(1.0, FACE_TURN_MIN_SHARE / num::np_maximum(num::np_minimum(share, 1.0), EPS))
}

pub fn turn_rate(speed: f64, top: f64) -> f64 {
    let share = if top > EPS { py_min(1.0, speed / top) } else { 0.0 };
    FACE_TURN_PER_S / (TICK_RATE as f64) * turn_share(share)
}

pub fn turn_toward(facing: V2, look: V2, rate: f64) -> V2 {
    let f = unit(facing[0], facing[1]);
    let d = match unit(look[0], look[1]) {
        None => {
            return match f {
                None => facing,
                Some(f) => f,
            }
        }
        Some(d) => d,
    };
    let f = match f {
        None => return d,
        Some(f) => f,
    };
    let cross = f[0] * d[1] - f[1] * d[0];
    let gap = crt::acos(clamp_unit(f[0] * d[0] + f[1] * d[1]));
    if gap <= rate {
        return d;
    }
    let a = if cross >= 0.0 { rate } else { -rate };
    let (c, s) = (crt::cos(a), crt::sin(a));
    [c * f[0] - s * f[1], s * f[0] + c * f[1]]
}

pub fn facing_share(facing: Option<V2>, direction: V2) -> f64 {
    let facing = match facing {
        None => return 1.0,
        Some(f) => f,
    };
    let off = angle_off(facing, direction);
    if off <= FACE_FREE_RAD {
        return 1.0;
    }
    1.0 - (1.0 - FACE_BACK_SHARE) * (off - FACE_FREE_RAD) / (std::f64::consts::PI - FACE_FREE_RAD)
}

pub fn facing_cap(desired: V2, facing: Option<V2>, top: f64) -> V2 {
    let n = py_hypot(desired[0], desired[1]);
    if n < EPS {
        return desired;
    }
    let cap = top * facing_share(facing, desired);
    if n > cap {
        num::mul(desired, cap / n)
    } else {
        desired
    }
}

pub fn kick_turn_ticks(facing: Option<V2>, direction: V2, speed: f64, top: f64) -> f64 {
    let facing = match facing {
        Some(f) if FACING => f,
        _ => return 0.0,
    };
    let rest = angle_off(facing, direction) - KICK_CONE_RAD;
    if rest <= 1e-6 {
        return 0.0;
    }
    if TURN_BRAKE {
        return turn_ticks(if top > EPS { speed / top } else { 0.0 }, rest);
    }
    (rest / turn_rate(speed, top)).ceil()
}

pub fn turn_brake_desired(facing: V2, velocity: V2, top: f64) -> V2 {
    num::mul(facing, py_min(py_hypot(velocity[0], velocity[1]), FACE_TURN_MIN_SHARE * top))
}

// ── the turn table ───────────────────────────────────────────────────────────

pub const TT_NS: usize = 21;
pub const TT_NA: usize = 73;

pub fn tt_s() -> [f64; TT_NS] {
    // np.linspace(0, 1, 21): i * step, the last one exactly the stop
    let step = (1.0 - 0.0) / 20.0;
    let mut a = [0.0; TT_NS];
    for (i, x) in a.iter_mut().enumerate() {
        *x = i as f64 * step + 0.0;
    }
    a[TT_NS - 1] = 1.0;
    a
}

pub fn tt_a() -> [f64; TT_NA] {
    let mut a = [0.0; TT_NA];
    for (i, x) in a.iter_mut().enumerate() {
        *x = num::radians(i as f64 * 2.5);
    }
    a
}

static TURN_TABLE: OnceLock<Vec<f64>> = OnceLock::new();

pub fn build_turn_table() -> Vec<f64> {
    let (ts, ta) = (tt_s(), tt_a());
    let mut out = vec![0.0; TT_NS * TT_NA];
    for (i, &s0) in ts.iter().enumerate() {
        for (j, &rest) in ta.iter().enumerate() {
            if rest <= 0.0 {
                continue;
            }
            let mut v: V2 = [s0, 0.0];
            let mut f: V2 = [1.0, 0.0];
            let mut gap = rest;
            let mut n: i64 = 0;
            let mut rate = 0.0;
            while gap > 1e-6 && n < 120 {
                v = step_velocity(v, turn_brake_desired(f, v, 1.0), 1.0);
                rate = turn_rate(py_hypot(v[0], v[1]), 1.0);
                let m = py_min(rate, gap);
                let (c, s_) = (crt::cos(m), crt::sin(m));
                f = [c * f[0] - s_ * f[1], s_ * f[0] + c * f[1]];
                let fnn = py_hypot(f[0], f[1]);
                f = [f[0] / fnn, f[1] / fnn];
                gap -= rate;
                n += 1;
            }
            out[i * TT_NA + j] = if n != 0 { (n - 1) as f64 + (gap + rate) / rate } else { 0.0 };
        }
    }
    out
}

pub fn turn_table() -> &'static [f64] {
    TURN_TABLE.get_or_init(build_turn_table)
}

/// Ticks for a braked turn through `rest` rad beyond the cone from `share` of top speed.
pub fn turn_ticks(share: f64, rest: f64) -> f64 {
    let t = turn_table();
    let (ts, ta) = (tt_s(), tt_a());
    let i = py_min(py_max(share, 0.0), 1.0) / (ts[1] - ts[0]);
    let j = py_min(py_max(rest, 0.0), ta[TT_NA - 1]) / (ta[1] - ta[0]);
    let i0 = (i.trunc() as usize).min(TT_NS - 2);
    let j0 = (j.trunc() as usize).min(TT_NA - 2);
    let (fi, fj) = (i - i0 as f64, j - j0 as f64);
    let at = |a: usize, b: usize| t[a * TT_NA + b];
    (1.0 - fi) * ((1.0 - fj) * at(i0, j0) + fj * at(i0, j0 + 1))
        + fi * ((1.0 - fj) * at(i0 + 1, j0) + fj * at(i0 + 1, j0 + 1))
}

// ── the law of velocity ──────────────────────────────────────────────────────

/// S(n) (`_drift`, math.exp).  Python's array `drift` uses numpy's exp: see the check.
#[inline]
pub fn drift(n: f64) -> f64 {
    P_R * (1.0 - crt::exp(-n / PLAYER_TAU)) / P_K
}

pub fn step_velocity(velocity: V2, desired: V2, top_speed: f64) -> V2 {
    let n = py_hypot(desired[0], desired[1]);
    let mut desired = desired;
    if n > top_speed && top_speed > 0.0 {
        desired = num::mul(desired, top_speed / n);
    }
    let dv = num::mul(num::sub(desired, velocity), P_K);
    if !GRIP {
        return num::add(velocity, dv);
    }
    num::add(velocity, grip_limited(velocity, dv, top_speed))
}

/// step_velocity over rows (desired already within top): numpy element by element, `_grip_limited_arrays`.
pub fn step_velocity_rows(velocity: &[V2], desired: &[V2], top_speed: f64) -> Vec<V2> {
    velocity
        .iter()
        .zip(desired)
        .map(|(&v, &d)| {
            let dv = num::mul(num::sub(d, v), P_K);
            if !GRIP {
                return num::add(v, dv);
            }
            num::add(v, grip_limited_row(v, dv, top_speed))
        })
        .collect()
}

#[inline]
pub fn grip_limit(top: f64) -> f64 {
    top * GRIP_TOP_PER_S / (TICK_RATE as f64)
}

pub fn grip_limited(velocity: V2, dv: V2, top: f64) -> V2 {
    let (vx, vy) = (velocity[0], velocity[1]);
    let speed = py_hypot(vx, vy);
    if speed < EPS {
        return dv;
    }
    let (ux, uy) = (vx / speed, vy / speed);
    let (dx, dy) = (dv[0], dv[1]);
    let par = dx * ux + dy * uy;
    let (mut px, mut py) = ((dx - par * ux) * P_KB_OVER_K, (dy - par * uy) * P_KB_OVER_K);
    let mut brake = py_min(par, 0.0) * P_KB_OVER_K;
    let push = py_max(par, 0.0);
    let c = (brake * brake + px * px + py * py).sqrt();
    let limit = grip_limit(top);
    if c > limit {
        let f = limit / c;
        brake *= f;
        px *= f;
        py *= f;
    }
    let along = push + brake;
    [along * ux + px, along * uy + py]
}

/// One row of `_grip_limited_arrays` (numpy: np.hypot, summed squares, np.where).
pub fn grip_limited_row(v: V2, dv: V2, top: f64) -> V2 {
    let speed = crt::c_hypot(v[0], v[1]);
    let safe = if speed > EPS { speed } else { 1.0 };
    let u = [v[0] / safe, v[1] / safe];
    let par = dv[0] * u[0] + dv[1] * u[1];
    let perp = [(dv[0] - par * u[0]) * P_KB_OVER_K, (dv[1] - par * u[1]) * P_KB_OVER_K];
    let brake = num::np_minimum(par, 0.0) * P_KB_OVER_K;
    let push = num::np_maximum(par, 0.0);
    let c = (brake * brake + (perp[0] * perp[0] + perp[1] * perp[1])).sqrt();
    let limit = grip_limit(top);
    let f = if c > limit { limit / (if c > EPS { c } else { 1.0 }) } else { 1.0 };
    if speed > EPS {
        let a = push + brake * f;
        [a * u[0] + perp[0] * f, a * u[1] + perp[1] * f]
    } else {
        dv
    }
}

pub fn desired_velocity(pos: V2, target: V2, cap: f64, arrive: bool, target_velocity: Option<V2>, arrive_taus: f64) -> V2 {
    let offset = num::sub(target, pos);
    let dist = py_hypot(offset[0], offset[1]);
    let base = target_velocity.unwrap_or([0.0, 0.0]);
    let out = if dist < EPS {
        base
    } else {
        let speed = if arrive { py_min(cap, dist / (arrive_taus * PLAYER_TAU)) } else { cap };
        num::add(base, num::mul(num::div(offset, dist), speed))
    };
    let n = py_hypot(out[0], out[1]);
    if n > cap {
        num::mul(num::div(out, n), cap)
    } else {
        out
    }
}

pub fn pursuit_velocity(pos: V2, vel: V2, target: V2, cap: f64, reach: f64) -> V2 {
    let n = reach_ticks_scalar_linear(pos[0], pos[1], vel[0], vel[1], cap, target[0], target[1], 0.0);
    let mut aim = num::sub(target, num::add(pos, num::mul(vel, drift(n))));
    let mut d = py_hypot(aim[0], aim[1]);
    if d < EPS {
        aim = num::sub(target, pos);
        d = py_hypot(aim[0], aim[1]);
        if d < EPS {
            return [0.0, 0.0];
        }
    }
    let mut cap = cap;
    if GRIP {
        cap = py_min(cap, corner_speed(vel[0], vel[1], target[0] - pos[0], target[1] - pos[1], cap, reach));
    }
    num::mul(num::div(aim, d), cap)
}

pub fn corner_speed(vx: f64, vy: f64, ox: f64, oy: f64, top: f64, reach: f64) -> f64 {
    let sp = py_hypot(vx, vy);
    if sp < EPS {
        return top;
    }
    let ahead = (vx * ox + vy * oy) / sp;
    let side = (vx * oy - vy * ox).abs() / sp - reach;
    if ahead <= 0.0 || side <= 0.0 {
        return top;
    }
    let radius = (ahead * ahead + side * side) / (2.0 * side);
    py_min(top, py_max(CORNER_MIN_SHARE * top, (grip_limit(top) * radius).sqrt()))
}

pub fn reach_distance(top: f64, ticks: f64, v0: f64) -> f64 {
    let s = drift(py_max(0.0, ticks));
    v0 * s + py_max(top, 0.0) * (ticks - s)
}

// ── the grip table ───────────────────────────────────────────────────────────

pub struct GripTable {
    pub flat: Vec<f64>,
    ns: usize,
    nt: usize,
    s_step: f64,
    th_step: f64,
    d: Vec<f64>,
    r: Vec<f64>,
    /// dmin_from[c]: the lowest entry at distance index c or beyond; `extra` at a distance in cell c (a blend with
    /// weights in [0, 1]) is at least that: see `reach_lower_bound`
    pub dmin_from: Vec<f64>,
}

static GRIP_TABLE: OnceLock<GripTable> = OnceLock::new();

pub const GT_NS: usize = 11;
pub const GT_NT: usize = 13;

/// Hand over `grip_table()` (flat, C order [speed share, angle, distance, reach]). The first call wins.
pub fn set_grip_table(flat: Vec<f64>) -> Result<(), String> {
    let (d, r) = (P_GT_DL.to_vec(), P_GT_RL.to_vec());
    if flat.len() != GT_NS * GT_NT * d.len() * r.len() {
        return Err("grip table has the wrong size".into());
    }
    // the lowest entry at each distance index (flat index ((a * nt + b) * nd + c) * nr + m), then from c onwards
    let (nd, nr) = (d.len(), r.len());
    let mut dmin = vec![f64::INFINITY; nd];
    for (i, &x) in flat.iter().enumerate() {
        let c = (i / nr) % nd;
        dmin[c] = if x.is_nan() { f64::NEG_INFINITY } else { dmin[c].min(x) };
    }
    for c in (0..nd - 1).rev() {
        dmin[c] = dmin[c].min(dmin[c + 1]);
    }
    let _ = GRIP_TABLE.set(GripTable { flat, ns: GT_NS, nt: GT_NT, s_step: P_GT_S_STEP, th_step: P_GT_TH_STEP, d, r,
                                       dmin_from: dmin });
    Ok(())
}

/// Read the cached table (`fb_grip_table_<tag>.npy`, version 1.0/2.0 header, float64, C order) from `path`.
pub fn load_grip_table_npy(path: &str) -> Result<(), String> {
    let b = std::fs::read(path).map_err(|e| e.to_string())?;
    if b.len() < 12 || &b[..6] != b"\x93NUMPY" {
        return Err("not an npy file".into());
    }
    let (hl, off) = if b[6] == 1 {
        (u16::from_le_bytes([b[8], b[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
    };
    let head = std::str::from_utf8(&b[off..off + hl]).map_err(|e| e.to_string())?;
    if !head.contains("<f8") || head.contains("True") {
        return Err("npy: need little-endian float64, C order".into());
    }
    let flat: Vec<f64> = b[off + hl..].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    set_grip_table(flat)
}

pub fn grip_table() -> Option<&'static GripTable> {
    GRIP_TABLE.get()
}

impl GripTable {
    #[inline]
    fn cell(grid: &[f64], x: f64) -> (usize, f64) {
        if x <= grid[0] {
            return (0, 0.0);
        }
        let last = grid.len() - 2;
        if x >= grid[last + 1] {
            return (last, 1.0);
        }
        let i = grid.partition_point(|&g| g <= x) - 1;
        let i = i.min(last);
        (i, (x - grid[i]) / (grid[i + 1] - grid[i]))
    }

    /// `_grip_extra_scalar`.
    #[inline]
    pub fn extra(&self, s: f64, th: f64, d: f64, r: f64) -> f64 {
        let (nt, nd, nr) = (self.nt, self.d.len(), self.r.len());
        let x = (s / self.s_step).max(0.0).min(self.ns as f64 - TOP_EDGE);
        let i = x as usize;
        let wi = x - i as f64;
        let y = (th / self.th_step).max(0.0).min(nt as f64 - TOP_EDGE);
        let j = y as usize;
        let wj = y - j as f64;
        let (k, wk) = Self::cell(&self.d, d);
        let (m, wm) = Self::cell(&self.r, r);
        let mut out = 0.0;
        for (a, wa) in [(i, 1.0 - wi), (i + 1, wi)] {
            for (b, wb) in [(j, 1.0 - wj), (j + 1, wj)] {
                let base = (a * nt + b) * nd;
                let wab = wa * wb;
                for (c, wc) in [(k, 1.0 - wk), (k + 1, wk)] {
                    let row = (base + c) * nr;
                    out += wab * wc * ((1.0 - wm) * self.flat[row + m] + wm * self.flat[row + m + 1]);
                }
            }
        }
        out
    }
}

// ── reach times ──────────────────────────────────────────────────────────────

#[inline]
fn gap_at(ox: f64, oy: f64, vx: f64, vy: f64, top: f64, reach: f64, n: f64) -> f64 {
    let s = drift(n);
    crt::c_hypot(ox - vx * s, oy - vy * s) - top * (n - s) - reach
}

/// n_safe: every n <= n_safe has gap(n) > 0, in floating point as in the reals (`reach_lower_bound` (1): gap(n) >=
/// |o| - reach - max(top, |v|) n for s in [0, n]; here with a margin of 1e-9 (1 + |o| + |reach|) metres, far above
/// the rounding of the gap). -inf when there is no such bound (a non-finite input).
#[inline]
fn gap_free_until(dist: f64, sp: f64, top: f64, reach: f64) -> f64 {
    if !(dist.is_finite() && sp.is_finite() && top.is_finite() && reach.is_finite()) {
        return f64::NEG_INFINITY;
    }
    let delta = 1e-9 * (1.0 + dist + reach.abs());
    (dist - reach - delta) / top.max(sp)
}

/// `_reach_ticks_scalar_linear` as fb_core runs it, on the offset (qx - px, qy - py).
pub fn solve_linear(ox: f64, oy: f64, vx: f64, vy: f64, top: f64, reach: f64) -> f64 {
    solve_linear_d(ox, oy, vx, vy, top, reach, crt::c_hypot(ox, oy), (vx * vx + vy * vy).sqrt(), true)
}

/// `solve_linear` testing every grid point (the reference for the self-check).
pub fn solve_linear_ref(ox: f64, oy: f64, vx: f64, vy: f64, top: f64, reach: f64) -> f64 {
    solve_linear_d(ox, oy, vx, vy, top, reach, crt::c_hypot(ox, oy), 0.0, false)
}

/// `solve_linear` with |o| (the C hypot, as the solver's own first test) and |v| (any rounding) handed in. The grid
/// points at or below `gap_free_until` are not tested: their gap is > 0 for sure, so the scan finds the same first
/// grid point, the same `prev` and the same bisection (speed, 2026-11-30; the same result bit for bit).
#[allow(clippy::too_many_arguments)]
#[inline]
fn solve_linear_d(ox: f64, oy: f64, vx: f64, vy: f64, top: f64, reach: f64, dist: f64, sp: f64, skip: bool) -> f64 {
    let top = top.max(EPS);
    if dist <= reach {
        return 0.0;
    }
    let free = if skip { gap_free_until(dist, sp, top, reach) } else { f64::NEG_INFINITY };
    let k0 = if free > 0.0 { P_GRID_L.partition_point(|&g| g <= free) } else { 0 };
    let mut prev = if k0 > 0 { P_GRID_L[k0 - 1] } else { 0.0 };
    for (&n, &s) in P_GRID_L[k0..].iter().zip(P_GRID_SL[k0..].iter()) {
        if crt::c_hypot(ox - vx * s, oy - vy * s) - top * (n - s) - reach <= 0.0 {
            let (mut lo, mut hi) = (prev, n);
            for _ in 0..P_BISECT {
                let mid = 0.5 * (lo + hi);
                if gap_at(ox, oy, vx, vy, top, reach, mid) <= 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let (g_lo, g_hi) = (gap_at(ox, oy, vx, vy, top, reach, lo), gap_at(ox, oy, vx, vy, top, reach, hi));
            let span = g_lo - g_hi;
            let root = if span > EPS { lo + (hi - lo) * g_lo / span } else { hi };
            return root.max(lo).min(hi);
        }
        prev = n;
    }
    let centre = crt::c_hypot(ox - vx * P_S_INF, oy - vy * P_S_INF);
    (P_S_INF + (centre - reach).max(0.0) / top).max(P_GRID_L[P_GRID_L.len() - 1])
}

pub fn solve_grip(t: &GripTable, ox: f64, oy: f64, vx: f64, vy: f64, top: f64, reach: f64) -> f64 {
    let dist = crt::c_hypot(ox, oy);
    let sp = crt::c_hypot(vx, vy);
    let base = solve_linear_d(ox, oy, vx, vy, top, reach, dist, sp, true);
    if base <= 0.0 {
        return base;
    }
    let top = top.max(EPS);
    let th = if sp * dist > EPS { crt::acos(((vx * ox + vy * oy) / (sp * dist)).clamp(-1.0, 1.0)) } else { 0.0 };
    base + t.extra((sp / top).min(1.0), th, (dist - reach).max(0.0) / top, reach / top)
}

/// The plain `solve_grip` (no grid skip, nothing shared): the reference for the self-check.
pub fn solve_grip_ref(t: &GripTable, ox: f64, oy: f64, vx: f64, vy: f64, top: f64, reach: f64) -> f64 {
    let base = solve_linear_ref(ox, oy, vx, vy, top, reach);
    if base <= 0.0 {
        return base;
    }
    let top = top.max(EPS);
    let sp = crt::c_hypot(vx, vy);
    let dist = crt::c_hypot(ox, oy);
    let th = if sp * dist > EPS { crt::acos(((vx * ox + vy * oy) / (sp * dist)).clamp(-1.0, 1.0)) } else { 0.0 };
    base + t.extra((sp / top).min(1.0), th, (dist - reach).max(0.0) / top, reach / top)
}

/// `facing_extra` as fb_core runs it (one man, one point).
#[allow(clippy::too_many_arguments)]
pub fn face_extra(t: &GripTable, ox: f64, oy: f64, vx: f64, vy: f64, top: f64, reach: f64, fx: f64, fy: f64) -> f64 {
    let top = top.max(EPS);
    let sp = crt::c_hypot(vx, vy);
    let dist = crt::c_hypot(ox, oy);
    let th = if sp * dist > EPS { crt::acos(((vx * ox + vy * oy) / (sp * dist)).clamp(-1.0, 1.0)) } else { 0.0 };
    let fn_ = crt::c_hypot(fx, fy);
    let thf = if fn_ * dist > EPS { crt::acos(((fx * ox + fy * oy) / (fn_ * dist)).clamp(-1.0, 1.0)) } else { th };
    let d = (dist - reach).max(0.0) / top;
    let r = reach / top;
    (t.extra(0.0, thf, d, r) - t.extra(0.0, th, d, r)).max(0.0)
}

/// A cheap lower bound of `solve_faced` / `solve_grip` for the same arguments, for skipping races that cannot
/// matter (speed, 2026-11-30). Checked against them on random cases: parity/check_lane_selfcheck.py.
///
/// Why it holds. (1) `solve_linear`: with s = drift(n) in [0, n] (drift is concave, drift'(0) = P_R / (P_K
/// PLAYER_TAU) < 1), gap(n) = |o - v s| - top (n - s) - reach >= |o| - reach - max(top, |v|) n, so gap > 0 for every
/// n below n* = (|o| - reach) / max(top, |v|). The solver then returns at least n* less one bisection cell of the grid
/// step that holds n* (a later grid step only ends higher), or the last grid point when no grid point is reached.
/// (2) When it is > 0, `solve_grip` adds the grip extra, a blend (weights in [0, 1]) of table entries in the distance
/// cells at d = (|o| - reach) / top and the next, so at least `dmin_from` of d's cell; when it is 0, `solve_grip` is
/// 0. (3) `solve_faced` adds a facing extra clamped at 0. Margins cover the rounding.
#[inline]
pub fn reach_lower_bound(t: &GripTable, ox: f64, oy: f64, vx: f64, vy: f64, top: f64, reach: f64) -> f64 {
    if !(ox.is_finite() && oy.is_finite() && vx.is_finite() && vy.is_finite() && top.is_finite() && reach.is_finite()) {
        return f64::NEG_INFINITY; // no bound: the race is always run (and a NaN comes out as before)
    }
    let top = top.max(EPS);
    let dist = (ox * ox + oy * oy).sqrt();
    let sp = (vx * vx + vy * vy).sqrt();
    let n = gap_free_until(dist, sp, top, reach);
    // the grip extra's floor at this distance
    let d = ((dist - reach).max(0.0) / top) * (1.0 - 1e-9) - 1e-9;
    let c = if d <= t.d[0] { 0 } else { t.d.partition_point(|&g| g <= d) - 1 };
    let floor = t.dmin_from[c.min(t.d.len() - 2)].min(0.0); // a lower cell is a safe choice (suffix minimum)
    let floor = floor - 1e-9 * (1.0 + floor.abs());
    if !(n > 0.0) {
        return py_min(0.0, floor);
    }
    let k = P_GRID_L.partition_point(|&g| g <= n);
    let lin = if k >= P_GRID_L.len() {
        P_GRID_L[P_GRID_L.len() - 1]
    } else {
        let cell = (P_GRID_L[k] - P_GRID_L[k - 1]) / (1u64 << P_BISECT) as f64;
        (n - cell * (1.0 + 1e-6)).max(0.0)
    };
    lin + floor
}

/// An upper bound of `solve_grip(t, ox, oy, 0, 0, top, 0)`: a man at rest, reach 0 (`reach_ticks(pos, [0, 0], top,
/// point, 0, None)`), for skipping races that cannot matter (speed, 2026-11-30; self-check: lane_selfcheck).
///
/// Why it holds: with v = 0 the solver's grid gap is exactly dist - top (L - S) (x - 0 s = x), which does not grow
/// along the grid, and the solver ends at or below the first grid point where it is <= 0 (its bisection's `hi`);
/// beyond the grid it returns (P_S_INF + dist / top).max(last grid point), worked out here the same way. The grip
/// extra at speed 0, angle 0 is computed exactly as `solve_grip` does. +inf for a non-finite input.
pub fn still_reach_upper(t: &GripTable, ox: f64, oy: f64, top: f64) -> f64 {
    if !(ox.is_finite() && oy.is_finite() && top.is_finite()) {
        return f64::INFINITY;
    }
    let top = top.max(EPS);
    let dist = crt::c_hypot(ox, oy);
    if dist <= 0.0 {
        return 0.0;
    }
    let (mut lo, mut hi) = (0usize, P_GRID_L.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if dist - top * (P_GRID_L[mid] - P_GRID_SL[mid]) <= 0.0 {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let base = if lo < P_GRID_L.len() {
        P_GRID_L[lo]
    } else {
        (P_S_INF + dist / top).max(P_GRID_L[P_GRID_L.len() - 1])
    };
    base + t.extra(0.0, 0.0, dist / top, 0.0 / top)
}

/// `solve_grip` then `face_extra`, with |o|, |v| and the motion angle worked out once (the same expressions as in
/// both, so the same values; speed, 2026-11-30).
#[allow(clippy::too_many_arguments)]
pub fn solve_faced(t: &GripTable, ox: f64, oy: f64, vx: f64, vy: f64, top: f64, reach: f64, fx: f64, fy: f64) -> f64 {
    let dist = crt::c_hypot(ox, oy);
    let sp = crt::c_hypot(vx, vy);
    let base = solve_linear_d(ox, oy, vx, vy, top, reach, dist, sp, true);
    if base <= 0.0 {
        return base;
    }
    let top_ = top.max(EPS);
    let th = if sp * dist > EPS { crt::acos(((vx * ox + vy * oy) / (sp * dist)).clamp(-1.0, 1.0)) } else { 0.0 };
    let d = (dist - reach).max(0.0) / top_;
    let r = reach / top_;
    let out = base + t.extra((sp / top_).min(1.0), th, d, r);
    if out > 0.0 {
        let fn_ = crt::c_hypot(fx, fy);
        let thf = if fn_ * dist > EPS { crt::acos(((fx * ox + fy * oy) / (fn_ * dist)).clamp(-1.0, 1.0)) } else { th };
        out + (t.extra(0.0, thf, d, r) - t.extra(0.0, th, d, r)).max(0.0)
    } else {
        out
    }
}

/// The plain `solve_faced` (solve_grip + face_extra, nothing shared): the reference for the self-check.
#[allow(clippy::too_many_arguments)]
pub fn solve_faced_ref(t: &GripTable, ox: f64, oy: f64, vx: f64, vy: f64, top: f64, reach: f64, fx: f64, fy: f64) -> f64 {
    let out = solve_grip_ref(t, ox, oy, vx, vy, top, reach);
    if out > 0.0 {
        out + face_extra(t, ox, oy, vx, vy, top, reach, fx, fy)
    } else {
        out
    }
}

/// `_reach_ticks_scalar_linear` (and `_reach_ticks_linear` for one man and one point).
#[allow(clippy::too_many_arguments)]
pub fn reach_ticks_scalar_linear(px: f64, py: f64, vx: f64, vy: f64, top: f64, qx: f64, qy: f64, reach: f64) -> f64 {
    solve_linear(qx - px, qy - py, vx, vy, top, reach)
}

/// `_reach_ticks_scalar` (grip). Panics if the grip table was not handed over.
#[allow(clippy::too_many_arguments)]
pub fn reach_ticks_scalar(px: f64, py: f64, vx: f64, vy: f64, top: f64, qx: f64, qy: f64, reach: f64) -> f64 {
    solve_grip(grip_table().expect("grip table not set"), qx - px, qy - py, vx, vy, top, reach)
}

/// `reach_ticks` for one man and one point (`_reach_ticks_core` when `facing` is None).
pub fn reach_ticks(pos: V2, vel: V2, top: f64, point: V2, reach: f64, facing: Option<V2>) -> f64 {
    let t = grip_table().expect("grip table not set");
    let (ox, oy) = (point[0] - pos[0], point[1] - pos[1]);
    match facing {
        Some(f) if FACE_PLAN && GRIP => solve_faced(t, ox, oy, vel[0], vel[1], top, reach, f[0], f[1]),
        _ => solve_grip(t, ox, oy, vel[0], vel[1], top, reach),
    }
}

/// `reach_ticks(pos, vel, top, point, reach, facing) <= limit`, exactly, without the race when the lower bound
/// already says no (speed, 2026-11-30).
#[inline]
pub fn reach_within(pos: V2, vel: V2, top: f64, point: V2, reach: f64, facing: Option<V2>, limit: f64) -> bool {
    let t = grip_table().expect("grip table not set");
    if reach_lower_bound(t, point[0] - pos[0], point[1] - pos[1], vel[0], vel[1], top, reach) > limit {
        return false;
    }
    reach_ticks(pos, vel, top, point, reach, facing) <= limit
}

/// np.min over the men of `reach_ticks(o.pos, o.velocity, o.speed, point, reach, faces[j])`, exactly (needs one man
/// at least), racing only the men whose lower bound is below the best time so far, lowest bound first (speed,
/// 2026-11-30). A NaN time still comes out as NaN: a man can only give NaN with a non-finite input, and then his
/// bound is -inf, so he is always raced. No reach time is -0.0, so the order cannot pick a different zero.
pub fn reach_min(men: &[&Player], faces: Option<&[V2]>, point: V2, reach: f64) -> f64 {
    let t = grip_table().expect("grip table not set");
    const MAXN: usize = 24;
    let n = men.len();
    let race = |j: usize| reach_ticks(men[j].pos, men[j].velocity, men[j].speed, point, reach, faces.map(|f| f[j]));
    if n > MAXN {
        let mut m = race(0);
        for j in 0..n {
            let x = race(j);
            if x.is_nan() {
                return x;
            }
            if x < m {
                m = x;
            }
        }
        return m;
    }
    let mut lb = [0.0f64; MAXN];
    let mut idx = [0usize; MAXN];
    for j in 0..n {
        let o = men[j];
        let b = reach_lower_bound(t, point[0] - o.pos[0], point[1] - o.pos[1], o.velocity[0], o.velocity[1], o.speed, reach);
        let b = if b.is_nan() { f64::NEG_INFINITY } else { b };
        lb[j] = b;
        let mut k = j;
        while k > 0 && lb[idx[k - 1]] > b {
            idx[k] = idx[k - 1];
            k -= 1;
        }
        idx[k] = j;
    }
    let mut m = f64::INFINITY;
    for &j in &idx[..n] {
        if lb[j] >= m {
            break; // every man left needs at least m
        }
        let x = race(j);
        if x.is_nan() {
            return x;
        }
        if x < m {
            m = x;
        }
    }
    m
}

/// `reach_ticks` over equal-length lists (numpy's broadcasting is the caller's business).
pub fn reach_ticks_many(pos: &[V2], vel: &[V2], top: &[f64], point: &[V2], reach: &[f64], facing: Option<&[V2]>) -> Vec<f64> {
    (0..pos.len())
        .map(|i| reach_ticks(pos[i], vel[i], top[i], point[i], reach[i], facing.map(|f| f[i])))
        .collect()
}

// ── players' facing ──────────────────────────────────────────────────────────

pub fn foresight(teams: Option<&[i64]>, decider: Option<i64>) -> bool {
    FORESIGHT
        && match teams {
            None => true,
            Some(t) => decider.map_or(false, |d| t.contains(&d)),
        }
}

pub fn face_of(p: &Player) -> Option<V2> {
    if FACE_PLAN && GRIP {
        p.facing
    } else {
        None
    }
}

pub fn face_if(p: &Player, foresight: bool) -> Option<V2> {
    if foresight {
        face_of(p)
    } else {
        None
    }
}

pub fn faces_of(players: &[&Player]) -> Option<Vec<V2>> {
    if !(FACE_PLAN && GRIP) {
        return None;
    }
    Some(players.iter().map(|p| p.facing.unwrap_or([0.0, 0.0])).collect())
}

pub fn faces_if(players: &[&Player], foresight: bool) -> Option<Vec<V2>> {
    if !(foresight && !players.is_empty()) {
        return None;
    }
    Some(players.iter().map(|p| p.facing.unwrap_or([0.0, 0.0])).collect())
}
