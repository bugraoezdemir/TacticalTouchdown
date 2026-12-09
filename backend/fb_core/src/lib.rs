//! The engine's hot arithmetic in Rust. Each function mirrors the Python one
//! named in its comment; the Python stays as the reference and the fallback,
//! and tests/test_fb_core.py pins the two together.
use std::collections::HashMap;
use std::sync::OnceLock;

use numpy::ndarray::{ArrayD, ArrayView1, ArrayView2, ArrayViewD, Axis, IxDyn};
use numpy::{IntoPyArray, PyArray1, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

const EPS: f64 = 1e-9;
const BISECT: usize = 8; // kinematics._BISECT
const TOP_EDGE: f64 = 1.000001; // keeps an index below the last cell

/// kinematics.grip_table, flat, with what is needed to look into it.
struct GripTable {
    flat: Vec<f64>,
    ns: usize,
    nt: usize,
    s_step: f64,
    th_step: f64,
    d: Vec<f64>,
    r: Vec<f64>,
}

impl GripTable {
    /// kinematics._cell: lower index and weight on a short, non-uniform grid.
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

    /// kinematics._grip_extra_scalar.
    #[inline]
    fn extra(&self, s: f64, th: f64, d: f64, r: f64) -> f64 {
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

/// The engine's constants the routines below need, handed over by name once so
/// there is one place that holds each value (constants.py).
struct Tuning {
    reaction_ticks: f64,
    risk_tau: f64,
    body_radius: f64,
    min_along: f64,
    blocked_risk: f64,
    presser_range: f64,
    presser_cos: f64,
    presser_side_risk: f64,
    /// The passer's reading of the defenders (constants READ_*, lanes(read=True)).
    read_shift: f64,
    read_width: f64,
    read_presser_side_risk: f64,
    read_presser_ahead_risk: f64,
    /// A man within this of the ball's line, ahead of the foot and at the
    /// presser's range, is in its way whatever the cone says: the struck ball
    /// meets him in its first tick (physics BLOCK_RADIUS). 0: rule off.
    foot_block_radius: f64,
    stop_threshold: f64,
    pitch_length: f64,
    goal_center_y: f64,
    goal_top_y: f64,
    goal_bottom_y: f64,
    shot_d0: f64,
    shot_k: f64,
    shot_angle_power: f64,
    value_w_shot: f64,
    progression_power: f64,
    reference_angle: f64,
    receive_floor: f64,
    space_radius: f64,
    compact_reach: f64,
    support_range: f64,
    support_bonus: f64,
    spacing_floor: f64,
    spacing_softness: f64,
    one_two_standoff: f64,
    one_two_penalty: f64,
    one_two_range: f64,
    one_two_pull: f64,
    sticky: f64,
    offside_fade: f64,
    offside_min: f64,
    zone_half_width: f64,
    box_depth: f64,
    box_top: f64,
    box_bottom: f64,
    pass_ticks_base: f64,
    pass_ticks_per_m: f64,
    pass_speed_min: f64,
}

impl Tuning {
    fn from_map(map: &HashMap<String, f64>) -> PyResult<Self> {
        let get = |key: &str| {
            map.get(key)
                .copied()
                .ok_or_else(|| PyValueError::new_err(format!("fb_core: no constant {key}")))
        };
        Ok(Tuning {
            reaction_ticks: get("REACTION_TICKS")?,
            risk_tau: get("RISK_TAU")?,
            body_radius: get("BLOCKING_BODY_RADIUS")?,
            min_along: get("BLOCKING_MIN_ALONG")?,
            blocked_risk: get("BLOCKED_LANE_RISK")?,
            presser_range: get("PRESSER_BLOCK_RANGE")?,
            presser_cos: get("PRESSER_BLOCK_COS")?,
            presser_side_risk: get("PRESSER_SIDE_RISK")?,
            read_shift: map.get("READ_SHIFT_TICKS").copied().unwrap_or(0.0),
            read_width: match map.get("READ_WIDTH_TICKS") { Some(v) => *v, None => get("RISK_TAU")? },
            read_presser_side_risk: match map.get("READ_PRESSER_SIDE_RISK") {
                Some(v) => *v,
                None => get("PRESSER_SIDE_RISK")?,
            },
            read_presser_ahead_risk: match map.get("READ_PRESSER_AHEAD_RISK") {
                Some(v) => *v,
                None => get("PRESSER_SIDE_RISK")?,
            },
            foot_block_radius: map.get("FOOT_BLOCK_RADIUS").copied().unwrap_or(0.0),
            stop_threshold: get("BALL_STOP_THRESHOLD")?,
            pitch_length: get("PITCH_LENGTH")?,
            goal_center_y: get("GOAL_CENTER_Y")?,
            goal_top_y: get("GOAL_TOP_Y")?,
            goal_bottom_y: get("GOAL_BOTTOM_Y")?,
            shot_d0: get("SHOT_VALUE_D0")?,
            shot_k: get("SHOT_VALUE_K")?,
            shot_angle_power: get("SHOT_VALUE_ANGLE_POWER")?,
            value_w_shot: get("VALUE_W_SHOT")?,
            progression_power: get("VALUE_PROGRESSION_POWER")?,
            reference_angle: get("REFERENCE_ANGLE")?,
            receive_floor: get("RECEIVABILITY_FLOOR")?,
            space_radius: get("SPACE_RADIUS")?,
            compact_reach: get("COMPACT_REACH")?,
            support_range: get("SUPPORT_RANGE")?,
            support_bonus: get("SUPPORT_MAX_BONUS")?,
            spacing_floor: get("TEAMMATE_SPACING_FLOOR")?,
            spacing_softness: get("SPACING_SOFTNESS")?,
            one_two_standoff: get("ONE_TWO_STANDOFF")?,
            one_two_penalty: get("ONE_TWO_CROWD_PENALTY")?,
            one_two_range: get("ONE_TWO_SUPPORT_RANGE")?,
            one_two_pull: get("ONE_TWO_PULL_BASE")?,
            sticky: get("STICKY_BONUS")?,
            offside_fade: get("OFFSIDE_FADE_DISTANCE")?,
            offside_min: get("OFFSIDE_MIN_FACTOR")?,
            zone_half_width: get("ZONE_CENTRAL_HALF_WIDTH")?,
            box_depth: get("PENALTY_AREA_DEPTH")?,
            box_top: get("PENALTY_AREA_TOP")?,
            box_bottom: get("PENALTY_AREA_BOTTOM")?,
            pass_ticks_base: get("PASS_TICKS_BASE")?,
            pass_ticks_per_m: get("PASS_TICKS_PER_M")?,
            pass_speed_min: get("PASS_SPEED_MIN")?,
        })
    }

    /// interception._travel_ticks_many, one element; None if the ball dies first.
    #[inline]
    fn travel_ticks(&self, speed: f64, friction: f64, dist: f64) -> Option<f64> {
        if dist <= 0.0 {
            return Some(0.0);
        }
        if friction <= EPS {
            return (speed > EPS).then(|| dist / speed);
        }
        let n = (((speed - self.stop_threshold) / friction).floor() + 1.0).min((speed / friction).floor());
        let carry = if speed > self.stop_threshold && n > 0.0 {
            n * speed - friction * n * (n + 1.0) / 2.0
        } else {
            0.0
        };
        let a = friction / 2.0;
        let b = friction / 2.0 - speed;
        let disc = b * b - 4.0 * a * dist;
        (speed >= EPS && dist <= carry && disc >= 0.0).then(|| (-b - disc.max(0.0).sqrt()) / (2.0 * a))
    }

    /// ball_physics.nominal_pass_speed.
    #[inline]
    fn nominal_pass_speed(&self, friction: f64, dist: f64) -> f64 {
        if dist <= 0.0 {
            return self.pass_speed_min;
        }
        let ticks = self.pass_ticks_base + self.pass_ticks_per_m * dist;
        let arrival = if ticks <= 0.0 { 0.0 } else { dist / ticks + friction * (ticks + 1.0) / 2.0 };
        arrival.max(self.pass_speed_min)
    }

    /// value._subtended_goal_angle.
    #[inline]
    fn goal_angle(&self, x: f64, y: f64, goal_x: f64) -> f64 {
        let (tx, ty) = (goal_x - x, self.goal_top_y - y);
        let (bx, by) = (goal_x - x, self.goal_bottom_y - y);
        let n_top = (tx * tx + ty * ty).sqrt();
        let n_bottom = (bx * bx + by * by).sqrt();
        if n_top < EPS || n_bottom < EPS {
            return std::f64::consts::PI;
        }
        ((tx * bx + ty * by) / (n_top * n_bottom)).clamp(-1.0, 1.0).acos()
    }

    /// value.position_value.
    #[inline]
    fn position_value(&self, x: f64, y: f64, goal_x: f64) -> f64 {
        let (dx, dy) = (goal_x - x, self.goal_center_y - y);
        let dist = (dx * dx + dy * dy).sqrt();
        let z = (dist - self.shot_d0) / self.shot_k;
        let base = if z > 700.0 { 0.0 } else { 1.0 / (1.0 + z.exp()) };
        let visibility = (self.goal_angle(x, y, goal_x) / self.reference_angle).min(1.0).powf(self.shot_angle_power);
        let own_goal_x = self.pitch_length - goal_x;
        let progress = ((x - own_goal_x).abs() / self.pitch_length).clamp(0.0, 1.0);
        self.value_w_shot * base * visibility + (1.0 - self.value_w_shot) * progress.powf(self.progression_power)
    }

    /// value.position_value bit for bit: Python's grouping, VALUE_W_SHOT x
    /// (base x visibility) + (1 - VALUE_W_SHOT) x progress ** power (the
    /// position_value above groups the first product the other way).
    #[inline]
    fn py_position_value(&self, x: f64, y: f64, goal_x: f64) -> f64 {
        let (dx, dy) = (goal_x - x, self.goal_center_y - y);
        let dist = (dx * dx + dy * dy).sqrt();
        let angle = self.goal_angle(x, y, goal_x);
        let z = (dist - self.shot_d0) / self.shot_k;
        let base = if z > 700.0 { 0.0 } else { 1.0 / (1.0 + z.exp()) };
        let a = angle / self.reference_angle;
        let visibility = (if a < 1.0 { a } else { 1.0 }).powf(self.shot_angle_power);
        let shot = base * visibility;
        let own_goal_x = self.pitch_length - goal_x;
        let progress = (x - own_goal_x).abs() / self.pitch_length;
        let p = if progress > 0.0 { progress } else { 0.0 };
        let p = if p < 1.0 { p } else { 1.0 };
        self.value_w_shot * shot + (1.0 - self.value_w_shot) * p.powf(self.progression_power)
    }

    /// zones.classify_zone, as an index into the context table.
    #[inline]
    fn zone(&self, x: f64, y: f64, goal_x: f64) -> usize {
        let third = self.pitch_length / 3.0;
        let progress = (x - (self.pitch_length - goal_x)).abs();
        let wing = usize::from((y - self.goal_center_y).abs() > self.zone_half_width);
        if progress >= 2.0 * third {
            wing
        } else if progress >= third {
            2 + wing
        } else {
            4 + wing
        }
    }

    /// off_ball._in_their_box.
    #[inline]
    fn in_their_box(&self, x: f64, y: f64, direction: f64) -> bool {
        let up = if direction == 1.0 { x } else { self.pitch_length - x };
        up >= self.pitch_length - self.box_depth && self.box_top <= y && y <= self.box_bottom
    }
}

/// The reach solver: the constants of kinematics, handed over once.
#[pyclass(frozen)]
struct Reach {
    r: f64,
    k: f64,
    tau: f64,
    grid: Vec<f64>,
    grid_s: Vec<f64>,
    table: OnceLock<GripTable>,
    tuning: OnceLock<Tuning>,
}

impl Reach {
    #[inline]
    fn drift(&self, n: f64) -> f64 {
        self.r * (1.0 - (-n / self.tau).exp()) / self.k
    }

    /// kinematics._reach_ticks_scalar_linear.
    #[inline]
    fn solve_linear(&self, ox: f64, oy: f64, vx: f64, vy: f64, top: f64, reach: f64) -> f64 {
        let top = top.max(EPS);
        if ox.hypot(oy) <= reach {
            return 0.0;
        }
        let gap = |n: f64| {
            let s = self.drift(n);
            (ox - vx * s).hypot(oy - vy * s) - top * (n - s) - reach
        };
        let mut prev = 0.0;
        for (&n, &s) in self.grid.iter().zip(&self.grid_s) {
            if (ox - vx * s).hypot(oy - vy * s) - top * (n - s) - reach <= 0.0 {
                let (mut lo, mut hi) = (prev, n);
                for _ in 0..BISECT {
                    let mid = 0.5 * (lo + hi);
                    if gap(mid) <= 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let (g_lo, g_hi) = (gap(lo), gap(hi));
                let span = g_lo - g_hi;
                let root = if span > EPS { lo + (hi - lo) * g_lo / span } else { hi };
                return root.max(lo).min(hi);
            }
            prev = n;
        }
        let s_inf = self.r / self.k;
        let centre = (ox - vx * s_inf).hypot(oy - vy * s_inf);
        (s_inf + (centre - reach).max(0.0) / top).max(*self.grid.last().unwrap())
    }

    /// kinematics._reach_ticks_scalar: the plain law plus what grip costs.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn solve_grip(&self, t: &GripTable, ox: f64, oy: f64, vx: f64, vy: f64, top: f64, reach: f64) -> f64 {
        let base = self.solve_linear(ox, oy, vx, vy, top, reach);
        if base <= 0.0 {
            return base;
        }
        let top = top.max(EPS);
        let sp = vx.hypot(vy);
        let dist = ox.hypot(oy);
        let th = if sp * dist > EPS {
            ((vx * ox + vy * oy) / (sp * dist)).clamp(-1.0, 1.0).acos()
        } else {
            0.0
        };
        base + t.extra((sp / top).min(1.0), th, (dist - reach).max(0.0) / top, reach / top)
    }

    /// kinematics.facing_extra: the turn a man facing elsewhere must make
    /// first, priced on the table's standing row -- T(0, angle off his
    /// facing) less T(0, angle off his run), never below 0. A zero facing
    /// adds nothing.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn face_extra(t: &GripTable, ox: f64, oy: f64, vx: f64, vy: f64, top: f64, reach: f64, fx: f64, fy: f64) -> f64 {
        let top = top.max(EPS);
        let sp = vx.hypot(vy);
        let dist = ox.hypot(oy);
        let th = if sp * dist > EPS {
            ((vx * ox + vy * oy) / (sp * dist)).clamp(-1.0, 1.0).acos()
        } else {
            0.0
        };
        let fn_ = fx.hypot(fy);
        let thf = if fn_ * dist > EPS {
            ((fx * ox + fy * oy) / (fn_ * dist)).clamp(-1.0, 1.0).acos()
        } else {
            th
        };
        let d = (dist - reach).max(0.0) / top;
        let r = reach / top;
        (t.extra(0.0, thf, d, r) - t.extra(0.0, th, d, r)).max(0.0)
    }

    /// solve_grip plus face_extra (kinematics.reach_ticks with `facing`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn solve_faced(&self, t: &GripTable, ox: f64, oy: f64, vx: f64, vy: f64, top: f64, reach: f64, fx: f64, fy: f64) -> f64 {
        let out = self.solve_grip(t, ox, oy, vx, vy, top, reach);
        if out > 0.0 {
            out + Self::face_extra(t, ox, oy, vx, vy, top, reach, fx, fy)
        } else {
            out
        }
    }

    /// One target of `lanes`: the chance a ball from (ox, oy) to (tx, ty)
    /// gets there past the best-placed opponent (1 - the worst risk). `speed`
    /// None: the ordinary pass over the distance.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn lane_one(&self, c: &Tuning, table: Option<&GripTable>, face: Option<&ArrayView2<f64>>, ox: f64, oy: f64,
                tx: f64, ty: f64, speed: Option<f64>, delay: f64, friction: f64, pos: &ArrayView2<f64>,
                vel: &ArrayView2<f64>, top: &ArrayView1<f64>, ctrl: &ArrayView1<f64>, read: bool, struck: bool) -> f64 {
        let (sx, sy) = (tx - ox, ty - oy);
        let seg2 = sx * sx + sy * sy;
        if seg2 < EPS {
            return 1.0;
        }
        let seg = seg2.sqrt();
        let speed = speed.unwrap_or_else(|| c.nominal_pass_speed(friction, seg));
        let clamp = |dx: f64, dy: f64| {
            let frac = ((sx * dx + sy * dy) / seg2).clamp(0.0, 1.0);
            (frac, (dx - sx * frac).hypot(dy - sy * frac))
        };
        let mut worst = f64::NEG_INFINITY;
        for j in 0..pos.nrows() {
            let (px, py_, vx, vy) = (pos[[j, 0]], pos[[j, 1]], vel[[j, 0]], vel[[j, 1]]);
            let (dnx, dny) = (px - ox, py_ - oy);
            let (t_now, g_now) = clamp(dnx, dny);
            let (t_mov, g_mov) = clamp(dnx + vx * c.reaction_ticks, dny + vy * c.reaction_ticks);
            let (t, raw_gap) = if g_now < g_mov { (t_now, g_now) } else { (t_mov, g_mov) };
            let dist_along = t * seg;
            let Some(ball) = c.travel_ticks(speed, friction, dist_along) else {
                worst = worst.max(0.0);
                continue;
            };
            let t_ball = ball + delay;
            let (mx, my) = (ox + sx * t - px, oy + sy * t - py_);
            let t_opp = match (table, face) {
                (Some(g), Some(f)) => self.solve_faced(g, mx, my, vx, vy, top[j], ctrl[j], f[[j, 0]], f[[j, 1]]),
                (Some(g), None) => self.solve_grip(g, mx, my, vx, vy, top[j], ctrl[j]),
                (None, _) => self.solve_linear(mx, my, vx, vy, top[j], ctrl[j]),
            };
            let plain = 1.0 / (1.0 + (-(t_ball - t_opp) / c.risk_tau).exp());
            let mut risk = if read {
                1.0 / (1.0 + (-(t_ball - t_opp - c.read_shift) / c.read_width).exp())
            } else {
                plain
            };
            if raw_gap <= c.body_radius && dist_along >= c.min_along && t_ball > 0.0 {
                risk = risk.max(c.blocked_risk);
            }
            let p_dist = dnx.hypot(dny);
            if p_dist > EPS && p_dist <= c.presser_range {
                let along = (dnx * sx + dny * sy) / seg;
                let off_line = (dnx * sy - dny * sx).abs() / seg;
                let on_foot = struck && along > 0.0 && off_line <= c.foot_block_radius;
                if on_foot || (dnx * sx + dny * sy) / (p_dist * seg) >= c.presser_cos {
                    risk = risk.max(c.blocked_risk);
                } else if struck {
                    if !read {
                        risk = risk.min(c.presser_side_risk);
                    } else if plain > c.presser_side_risk {
                        // In front of the passer (his point on the lane
                        // beyond the foot), or beside / behind him.
                        risk = if dist_along > 0.0 { c.read_presser_ahead_risk } else { c.read_presser_side_risk };
                    }
                }
            }
            worst = worst.max(risk);
        }
        if worst >= 1.0 { 0.0 } else { 1.0 - worst }
    }

    /// best_spot's scoring, shared with support_spot: the index of the best, or -1 (the first of equal bests).
    #[allow(clippy::too_many_arguments)]
    fn best_spot_core(&self, c: &Tuning, points: &ArrayView2<f64>, lanes: &[f64], opponents: &ArrayView2<f64>,
                      mates: &ArrayView2<f64>, context: [f64; 6], ball: [f64; 2], anchor: [f64; 2], goal_x: f64,
                      direction: f64, sigma: f64, spacing_radius: f64, carrier_pressure: f64, box_level: f64,
                      support: f64, one_two: f64, onside: f64, last: Option<[f64; 2]>) -> i64 {
        let scores = self.spot_scores_core(c, points, lanes, opponents, mates, context, ball, anchor, goal_x, direction,
                                           sigma, spacing_radius, carrier_pressure, box_level, support, one_two, onside,
                                           last);
        let (mut best, mut best_score) = (-1i64, -1.0f64);
        for (i, &score) in scores.iter().enumerate() {
            if score > best_score {
                best_score = score;
                best = i as i64;
            }
        }
        best
    }

    /// Every candidate spot's score (FB_SOFT_SPOT draws one by them; best_spot_core takes the best).
    #[allow(clippy::too_many_arguments)]
    fn spot_scores_core(&self, c: &Tuning, points: &ArrayView2<f64>, lanes: &[f64], opponents: &ArrayView2<f64>,
                        mates: &ArrayView2<f64>, context: [f64; 6], ball: [f64; 2], anchor: [f64; 2], goal_x: f64,
                        direction: f64, sigma: f64, spacing_radius: f64, carrier_pressure: f64, box_level: f64,
                        support: f64, one_two: f64, onside: f64, last: Option<[f64; 2]>) -> Vec<f64> {
        let mut scores = Vec::with_capacity(points.nrows());
        for i in 0..points.nrows() {
            let (x, y) = (points[[i, 0]], points[[i, 1]]);
            let value = c.position_value(x, y, goal_x);
            let receivable = lanes[i].max(c.receive_floor);
            let nearest = (0..opponents.nrows())
                .map(|j| (x - opponents[[j, 0]]).hypot(y - opponents[[j, 1]]))
                .fold(f64::INFINITY, f64::min);
            let mut space = if opponents.nrows() == 0 { 1.0 } else { (nearest / c.space_radius).min(1.0) };
            let to_ball = (x - ball[0]).hypot(y - ball[1]);
            if carrier_pressure > 0.0 {
                let near_ball = 1.0 - (to_ball / c.compact_reach).min(1.0);
                space = space.powf(1.0 - carrier_pressure * near_ball);
            }
            if box_level > 0.0 && c.in_their_box(x, y, direction) {
                space = space.powf(1.0 - box_level);
            }
            let proximity = 1.0 - (to_ball / c.support_range).min(1.0);
            let support_term = 1.0 + c.support_bonus * support * proximity;
            let leash = (x - anchor[0]).hypot(y - anchor[1]) / sigma;
            let mut score = value * receivable * context[c.zone(x, y, goal_x)] * (-(leash * leash)).exp();

            let mut crowded = 1.0f64;
            for j in 0..mates.nrows() {
                let gap = (x - mates[[j, 0]]).hypot(y - mates[[j, 1]]);
                if gap < spacing_radius {
                    crowded = crowded.min(gap / spacing_radius);
                }
            }
            score *= crowded.max(c.spacing_floor).powf(c.spacing_softness);

            if one_two != 0.0 {
                if to_ball < c.one_two_standoff {
                    score *= c.one_two_penalty;
                } else {
                    let near = 1.0 - (to_ball / c.one_two_range).min(1.0);
                    score *= 1.0 + (one_two - 1.0 + c.one_two_pull) * near;
                }
            }
            score *= space * support_term;

            let over = (x - onside) * direction;
            if over > 0.0 {
                let fade = (1.0 - over / c.offside_fade).max(0.0);
                score *= c.offside_min + (1.0 - c.offside_min) * fade;
            }
            if let Some([lx, ly]) = last {
                if (x - lx).hypot(y - ly) < 2.0 {
                    score *= 1.0 + c.sticky;
                }
            }
            scores.push(score);
        }
        scores
    }

    fn constants(&self) -> PyResult<&Tuning> {
        self.tuning
            .get()
            .ok_or_else(|| PyRuntimeError::new_err("fb_core: constants not set"))
    }

    fn table(&self) -> PyResult<&GripTable> {
        self.table
            .get()
            .ok_or_else(|| PyRuntimeError::new_err("fb_core: grip table not set; call kinematics.grip_table() first"))
    }
}

/// The common shape of arrays broadcast together, numpy's rule.
fn broadcast_shape(shapes: &[&[usize]]) -> PyResult<Vec<usize>> {
    let rank = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1usize; rank];
    for shape in shapes {
        let skip = rank - shape.len();
        for (i, &d) in shape.iter().enumerate() {
            let slot = &mut out[skip + i];
            if d != 1 {
                if *slot != 1 && *slot != d {
                    return Err(PyValueError::new_err("fb_core: shapes do not broadcast"));
                }
                *slot = d;
            }
        }
    }
    Ok(out)
}

/// (x, y) of a (..., 2) array, as two views of its leading shape.
fn split_xy<'a>(a: &'a ArrayViewD<'a, f64>) -> PyResult<(ArrayViewD<'a, f64>, ArrayViewD<'a, f64>)> {
    let last = a.ndim().checked_sub(1).filter(|&l| a.shape()[l] == 2);
    let last = last.ok_or_else(|| PyValueError::new_err("fb_core: expected (..., 2)"))?;
    Ok((a.index_axis(Axis(last), 0), a.index_axis(Axis(last), 1)))
}

#[pymethods]
impl Reach {
    #[new]
    fn new(r: f64, k: f64, tau: f64, grid: Vec<f64>, grid_s: Vec<f64>) -> Self {
        Reach { r, k, tau, grid, grid_s, table: OnceLock::new(), tuning: OnceLock::new() }
    }

    /// Hand over the grip table. Later calls keep the first: it is keyed by
    /// constants that do not change while the process runs.
    #[allow(clippy::too_many_arguments)]
    /// on_ball._reception_probability's race (2026-11-17, speed): the first
    /// tick t[i] (ascending) the receiver, and the first any opponent, can be
    /// within his control radius of the ball at pts[i] (reach_ticks as numpy
    /// priced it: facing if given, under grip), where the ball is low enough
    /// for him (`low_out` / `low_gk`, a lofted ball). Infinity if never.
    /// Stops each man at his first hit, and each opponent once t passes the
    /// best so far: the same two numbers.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (pts, t, low_out, low_gk, me, me_ctrl, me_facing, me_gk, opp_pos, opp_vel, opp_top, opp_ctrl,
                        opp_facing, opp_gk, grip))]
    fn reception_race(
        &self,
        pts: PyReadonlyArray2<'_, f64>,
        t: PyReadonlyArray1<'_, f64>,
        low_out: Option<PyReadonlyArray1<'_, bool>>,
        low_gk: Option<PyReadonlyArray1<'_, bool>>,
        me: [f64; 5],
        me_ctrl: f64,
        me_facing: Option<[f64; 2]>,
        me_gk: bool,
        opp_pos: PyReadonlyArray2<'_, f64>,
        opp_vel: PyReadonlyArray2<'_, f64>,
        opp_top: PyReadonlyArray1<'_, f64>,
        opp_ctrl: PyReadonlyArray1<'_, f64>,
        opp_facing: Option<PyReadonlyArray2<'_, f64>>,
        opp_gk: Vec<bool>,
        grip: bool,
    ) -> PyResult<(f64, f64)> {
        let (pts, t) = (pts.as_array(), t.as_array());
        let low_out = low_out.as_ref().map(|a| a.as_array());
        let low_gk = low_gk.as_ref().map(|a| a.as_array());
        let face = opp_facing.as_ref().map(|f| f.as_array());
        let (pos, vel, top, ctrl) = (opp_pos.as_array(), opp_vel.as_array(), opp_top.as_array(), opp_ctrl.as_array());
        let table = if grip || me_facing.is_some() || face.is_some() { Some(self.table()?) } else { None };
        let solve = |px: f64, py_: f64, vx: f64, vy: f64, tp: f64, reach: f64, f: Option<(f64, f64)>, i: usize| {
            let (ox, oy) = (pts[[i, 0]] - px, pts[[i, 1]] - py_);
            match (table, f) {
                (Some(g), Some((fx, fy))) => self.solve_faced(g, ox, oy, vx, vy, tp, reach, fx, fy),
                (Some(g), None) if grip => self.solve_grip(g, ox, oy, vx, vy, tp, reach),
                _ => self.solve_linear(ox, oy, vx, vy, tp, reach),
            }
        };
        let low = |gk: bool, i: usize| -> bool {
            match (if gk { low_gk.as_ref() } else { low_out.as_ref() }) {
                Some(a) => a[i],
                None => true,
            }
        };
        let [px, py_, vx, vy, tp] = me;
        let mut t_me = f64::INFINITY;
        for i in 0..pts.nrows() {
            if low(me_gk, i) && solve(px, py_, vx, vy, tp, me_ctrl, me_facing.map(|[a, b]| (a, b)), i) <= t[i] {
                t_me = t[i];
                break;
            }
        }
        let mut t_opp = f64::INFINITY;
        if t_me.is_finite() {
            for j in 0..pos.nrows() {
                let f = face.as_ref().map(|f| (f[[j, 0]], f[[j, 1]]));
                for i in 0..pts.nrows() {
                    if t[i] >= t_opp {
                        break;
                    }
                    if low(opp_gk[j], i)
                        && solve(pos[[j, 0]], pos[[j, 1]], vel[[j, 0]], vel[[j, 1]], top[j], ctrl[j], f, i) <= t[i]
                    {
                        t_opp = t[i];
                        break;
                    }
                }
            }
        }
        Ok((t_me, t_opp))
    }

    /// value.position_value and pursuit.space_quality for many points, bit for
    /// bit as Python computes them (Python's grouping of the products; the
    /// nearest opponent by math.hypot). Returns (values, spaces).
    #[pyo3(signature = (points, goal_x, opponents, radius))]
    fn value_space<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
        goal_x: f64,
        opponents: PyReadonlyArray2<'py, f64>,
        radius: f64,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let c = self.constants()?;
        let (pts, opp) = (points.as_array(), opponents.as_array());
        let mut values = Vec::with_capacity(pts.nrows());
        let mut spaces = Vec::with_capacity(pts.nrows());
        for i in 0..pts.nrows() {
            let (x, y) = (pts[[i, 0]], pts[[i, 1]]);
            values.push(c.py_position_value(x, y, goal_x));
            spaces.push(if opp.nrows() == 0 {
                1.0
            } else {
                let nearest = (0..opp.nrows()).map(|j| py_hypot(x - opp[[j, 0]], y - opp[[j, 1]])).fold(f64::INFINITY, f64::min);
                (nearest / radius).min(1.0)
            });
        }
        Ok((PyArray1::from_vec(py, values), PyArray1::from_vec(py, spaces)))
    }

    /// pursuit.ball_intercept_point's search: the first i with his reach time
    /// to path[i] (as reach_ticks prices it: with his facing if given, under
    /// grip if on) at most ts[i] and ok[i]; -1 if none. Stops at the first,
    /// where numpy priced the whole path.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (me, reach, facing, path, ts, ok, grip))]
    fn first_reach(
        &self,
        me: [f64; 5],
        reach: f64,
        facing: Option<[f64; 2]>,
        path: PyReadonlyArray2<'_, f64>,
        ts: PyReadonlyArray1<'_, f64>,
        ok: Option<PyReadonlyArray1<'_, bool>>,
        grip: bool,
    ) -> PyResult<i64> {
        let table = if grip || facing.is_some() { Some(self.table()?) } else { None };
        let (path, ts) = (path.as_array(), ts.as_array());
        let ok = ok.as_ref().map(|o| o.as_array());
        let [px, py_, vx, vy, top] = me;
        for i in 0..path.nrows() {
            if let Some(o) = ok.as_ref() {
                if !o[i] {
                    continue;
                }
            }
            let (ox, oy) = (path[[i, 0]] - px, path[[i, 1]] - py_);
            let need = match (table, facing) {
                (Some(g), Some([fx, fy])) => self.solve_faced(g, ox, oy, vx, vy, top, reach, fx, fy),
                (Some(g), None) => self.solve_grip(g, ox, oy, vx, vy, top, reach),
                (None, _) => self.solve_linear(ox, oy, vx, vy, top, reach),
            };
            if need <= ts[i] {
                return Ok(i as i64);
            }
        }
        Ok(-1)
    }

    /// pursuit._first_in_pitch over his reach times (as first_reach prices
    /// them; `ok` false makes a point unreachable, as numpy's inf did): the
    /// first in-play i with need <= ts[i]; failing that the in-play one he is
    /// least late for (the first of equals); the last in-play one if he can
    /// reach none; 0 if the path starts out of play.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (me, reach, facing, path, ts, ok, grip, pitch_length, pitch_width))]
    fn first_in_pitch(
        &self,
        me: [f64; 5],
        reach: f64,
        facing: Option<[f64; 2]>,
        path: PyReadonlyArray2<'_, f64>,
        ts: PyReadonlyArray1<'_, f64>,
        ok: Option<PyReadonlyArray1<'_, bool>>,
        grip: bool,
        pitch_length: f64,
        pitch_width: f64,
    ) -> PyResult<i64> {
        let table = if grip || facing.is_some() { Some(self.table()?) } else { None };
        let (path, ts) = (path.as_array(), ts.as_array());
        let ok = ok.as_ref().map(|o| o.as_array());
        let [px, py_, vx, vy, top] = me;
        let mut n = path.nrows();
        for i in 0..path.nrows() {
            let (x, y) = (path[[i, 0]], path[[i, 1]]);
            if !(x >= 0.0 && x <= pitch_length && y >= 0.0 && y <= pitch_width) {
                n = i;
                break;
            }
        }
        if n == 0 {
            return Ok(0);
        }
        let (mut best_i, mut best_late) = (-1i64, f64::INFINITY);
        for i in 0..n {
            let need = if ok.as_ref().map_or(true, |o| o[i]) {
                let (ox, oy) = (path[[i, 0]] - px, path[[i, 1]] - py_);
                match (table, facing) {
                    (Some(g), Some([fx, fy])) => self.solve_faced(g, ox, oy, vx, vy, top, reach, fx, fy),
                    (Some(g), None) => self.solve_grip(g, ox, oy, vx, vy, top, reach),
                    (None, _) => self.solve_linear(ox, oy, vx, vy, top, reach),
                }
            } else {
                f64::INFINITY
            };
            if need <= ts[i] {
                return Ok(i as i64);
            }
            let late = need - ts[i];
            if late < best_late {
                best_late = late;
                best_i = i as i64;
            }
        }
        Ok(if best_i < 0 { n as i64 - 1 } else { best_i })
    }

    /// candidates._runway_leads (2026-11-17, speed): the lead along his run
    /// where his arrival matches the ordinary pass's (16 bisections), and the
    /// leads at 0.4, 0.7 and 1.0 of it he can still reach in time.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (passer, mate, mate_facing, run_dir, friction, max_lead, min_lead, late_tolerance, grip))]
    fn runway_leads(
        &self,
        passer: [f64; 2],
        mate: [f64; 5],
        mate_facing: Option<[f64; 2]>,
        run_dir: [f64; 2],
        friction: f64,
        max_lead: f64,
        min_lead: f64,
        late_tolerance: f64,
        grip: bool,
    ) -> PyResult<Vec<f64>> {
        let c = self.constants()?;
        let table = if grip || mate_facing.is_some() { Some(self.table()?) } else { None };
        let [mx, my, vx, vy, top] = mate;
        let mismatch = |lead: f64| -> f64 {
            let (tx, ty) = (mx + run_dir[0] * lead, my + run_dir[1] * lead);
            let (dx, dy) = (tx - passer[0], ty - passer[1]);
            let ball_dist = (dx * dx + dy * dy).sqrt();
            let Some(t_ball) = c.travel_ticks(c.nominal_pass_speed(friction, ball_dist), friction, ball_dist) else {
                return f64::INFINITY;
            };
            let (ox, oy) = (tx - mx, ty - my);
            let mine = match (table, mate_facing) {
                (Some(g), Some([fx, fy])) => self.solve_faced(g, ox, oy, vx, vy, top, 0.0, fx, fy),
                (Some(g), None) => self.solve_grip(g, ox, oy, vx, vy, top, 0.0),
                (None, _) => self.solve_linear(ox, oy, vx, vy, top, 0.0),
            };
            mine - t_ball
        };
        let (mut lo, mut hi) = (0.0f64, max_lead);
        let matched = if mismatch(hi) < 0.0 {
            hi
        } else {
            for _ in 0..16 {
                let mid = 0.5 * (lo + hi);
                if mismatch(mid) < 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            hi
        };
        let mut leads = Vec::new();
        for frac in [0.4, 0.7, 1.0] {
            let lead = matched * frac;
            if lead < min_lead {
                continue;
            }
            let m = mismatch(lead);
            if m != f64::INFINITY && m <= late_tolerance {
                leads.push(lead);
            }
        }
        Ok(leads)
    }

    fn set_table(
        &self,
        flat: PyReadonlyArray1<'_, f64>,
        ns: usize,
        nt: usize,
        s_step: f64,
        th_step: f64,
        d: Vec<f64>,
        r: Vec<f64>,
    ) -> PyResult<()> {
        let flat = flat.as_slice()?.to_vec();
        if flat.len() != ns * nt * d.len() * r.len() {
            return Err(PyValueError::new_err("fb_core: grip table has the wrong size"));
        }
        let _ = self.table.set(GripTable { flat, ns, nt, s_step, th_step, d, r });
        Ok(())
    }

    /// One player, one point, the plain law.
    #[allow(clippy::too_many_arguments)]
    fn linear(&self, px: f64, py: f64, vx: f64, vy: f64, top: f64, qx: f64, qy: f64, reach: f64) -> f64 {
        self.solve_linear(qx - px, qy - py, vx, vy, top, reach)
    }

    /// One player, one point, with grip.
    #[allow(clippy::too_many_arguments)]
    fn ticks(&self, px: f64, py: f64, vx: f64, vy: f64, top: f64, qx: f64, qy: f64, reach: f64) -> PyResult<f64> {
        Ok(self.solve_grip(self.table()?, qx - px, qy - py, vx, vy, top, reach))
    }

    /// One player, one point, with grip and his facing.
    #[allow(clippy::too_many_arguments)]
    fn ticks_faced(&self, px: f64, py: f64, vx: f64, vy: f64, top: f64, qx: f64, qy: f64, reach: f64,
                   fx: f64, fy: f64) -> PyResult<f64> {
        Ok(self.solve_faced(self.table()?, qx - px, qy - py, vx, vy, top, reach, fx, fy))
    }

    /// Hand over the constants. Later calls keep the first.
    fn set_constants(&self, constants: HashMap<String, f64>) -> PyResult<()> {
        let _ = self.tuning.set(Tuning::from_map(&constants)?);
        Ok(())
    }

    /// interception.route_survival_many under inertia: for each target, the
    /// chance a pass gets there past the best-placed opponent. The ball's pace
    /// is the ordinary pass over the distance when `speeds` is empty. `read`:
    /// the passer's reading of the defenders (interception.LANE_READ).
    /// `struck`: false for a ball not just struck (a lofted ball's fall): a
    /// presser then blocks only in his cone, with no foot-block and no side cap
    /// (interception._finish_risk's `struck`).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ox, oy, targets, speeds, delays, friction, pos, vel, top, ctrl, grip, read=false, facing=None, struck=true))]
    fn lanes<'py>(
        &self,
        py: Python<'py>,
        ox: f64,
        oy: f64,
        targets: PyReadonlyArray2<'py, f64>,
        speeds: PyReadonlyArray1<'py, f64>,
        delays: PyReadonlyArray1<'py, f64>,
        friction: f64,
        pos: PyReadonlyArray2<'py, f64>,
        vel: PyReadonlyArray2<'py, f64>,
        top: PyReadonlyArray1<'py, f64>,
        ctrl: PyReadonlyArray1<'py, f64>,
        grip: bool,
        read: bool,
        facing: Option<PyReadonlyArray2<'py, f64>>,
        struck: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let c = self.constants()?;
        let table = if grip { Some(self.table()?) } else { None };
        // Foresight (kinematics.FORESIGHT): each man's facing, priced as in ticks_faced.
        let face = facing.as_ref().map(|f| f.as_array());
        let (targets, speeds, delays) = (targets.as_array(), speeds.as_array(), delays.as_array());
        let (pos, vel, top, ctrl) = (pos.as_array(), vel.as_array(), top.as_array(), ctrl.as_array());
        let m = targets.nrows();
        let mut out = Vec::with_capacity(m);
        for i in 0..m {
            let speed = if speeds.is_empty() { None } else { Some(speeds[i]) };
            out.push(self.lane_one(c, table, face.as_ref(), ox, oy, targets[[i, 0]], targets[[i, 1]], speed, delays[i],
                                   friction, &pos, &vel, &top, &ctrl, read, struck));
        }
        Ok(PyArray1::from_vec(py, out))
    }

    /// off_ball._score_spots in one call (2026-11-17, speed): his time to each
    /// point (reach_ticks, his facing if given), the ordinary pass from the
    /// ball to it (nominal_pass_speed over the np.hypot gap), its lane raced
    /// from when he can be there (lanes), then best_spot. `opp_*`: the
    /// opponents who can move (route_survival_many's); `opponents`: every
    /// opponent's position (best_spot's space).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (points, me, me_facing, opp_pos, opp_vel, opp_top, opp_ctrl, opp_facing, friction, grip,
                        opponents, mates, context, ball, anchor, goal_x, direction, sigma, spacing_radius,
                        carrier_pressure, box_level, support, one_two, onside, last, scores_out=false))]
    fn support_spot<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
        me: [f64; 5],
        me_facing: Option<[f64; 2]>,
        opp_pos: PyReadonlyArray2<'py, f64>,
        opp_vel: PyReadonlyArray2<'py, f64>,
        opp_top: PyReadonlyArray1<'py, f64>,
        opp_ctrl: PyReadonlyArray1<'py, f64>,
        opp_facing: Option<PyReadonlyArray2<'py, f64>>,
        friction: f64,
        grip: bool,
        opponents: PyReadonlyArray2<'py, f64>,
        mates: PyReadonlyArray2<'py, f64>,
        context: [f64; 6],
        ball: [f64; 2],
        anchor: [f64; 2],
        goal_x: f64,
        direction: f64,
        sigma: f64,
        spacing_radius: f64,
        carrier_pressure: f64,
        box_level: f64,
        support: f64,
        one_two: f64,
        onside: f64,
        last: Option<[f64; 2]>,
        scores_out: bool,
    ) -> PyResult<Py<PyAny>> {
        let c = self.constants()?;
        let table = if grip || me_facing.is_some() { Some(self.table()?) } else { None };
        let pts = points.as_array();
        let face = opp_facing.as_ref().map(|f| f.as_array());
        let (pos, vel, top, ctrl) = (opp_pos.as_array(), opp_vel.as_array(), opp_top.as_array(), opp_ctrl.as_array());
        let [px, py_, vx, vy, speed] = me;
        let mut lanes = Vec::with_capacity(pts.nrows());
        for i in 0..pts.nrows() {
            let (x, y) = (pts[[i, 0]], pts[[i, 1]]);
            let (ox, oy) = (x - px, y - py_);
            let arrive = match (table, me_facing) {
                (Some(g), Some([fx, fy])) => self.solve_faced(g, ox, oy, vx, vy, speed, 0.0, fx, fy),
                (Some(g), None) => self.solve_grip(g, ox, oy, vx, vy, speed, 0.0),
                (None, _) => self.solve_linear(ox, oy, vx, vy, speed, 0.0),
            };
            let gap = (x - ball[0]).hypot(y - ball[1]);
            let pace = c.nominal_pass_speed(friction, gap);
            lanes.push(if pos.nrows() == 0 {
                1.0
            } else {
                self.lane_one(c, if grip { table } else { None }, face.as_ref(), ball[0], ball[1], x, y, Some(pace), arrive,
                              friction, &pos, &vel, &top, &ctrl, false, true)
            });
        }
        if scores_out {
            let v = self.spot_scores_core(c, &pts, &lanes, &opponents.as_array(), &mates.as_array(), context, ball, anchor,
                                          goal_x, direction, sigma, spacing_radius, carrier_pressure, box_level, support,
                                          one_two, onside, last);
            return Ok(v.into_pyobject(py)?.into_any().unbind());
        }
        let best = self.best_spot_core(c, &pts, &lanes, &opponents.as_array(), &mates.as_array(), context, ball, anchor,
                                       goal_x, direction, sigma, spacing_radius, carrier_pressure, box_level, support,
                                       one_two, onside, last);
        Ok(best.into_pyobject(py)?.into_any().unbind())
    }

    /// off_ball._score_spots: the index of the best candidate spot for a player
    /// off the ball, or -1 if none scored.
    #[allow(clippy::too_many_arguments)]
    fn best_spot(
        &self,
        points: PyReadonlyArray2<'_, f64>,
        lanes: PyReadonlyArray1<'_, f64>,
        opponents: PyReadonlyArray2<'_, f64>,
        mates: PyReadonlyArray2<'_, f64>,
        context: [f64; 6],
        ball: [f64; 2],
        anchor: [f64; 2],
        goal_x: f64,
        direction: f64,
        sigma: f64,
        spacing_radius: f64,
        carrier_pressure: f64,
        box_level: f64,
        support: f64,
        one_two: f64,
        onside: f64,
        last: Option<[f64; 2]>,
    ) -> PyResult<i64> {
        let c = self.constants()?;
        let lanes: Vec<f64> = lanes.as_array().iter().copied().collect();
        Ok(self.best_spot_core(c, &points.as_array(), &lanes, &opponents.as_array(), &mates.as_array(), context, ball,
                               anchor, goal_x, direction, sigma, spacing_radius, carrier_pressure, box_level, support,
                               one_two, onside, last))
    }

    /// best_spot's every score instead of the best index (FB_SOFT_SPOT).
    #[allow(clippy::too_many_arguments)]
    fn spot_scores(
        &self,
        points: PyReadonlyArray2<'_, f64>,
        lanes: PyReadonlyArray1<'_, f64>,
        opponents: PyReadonlyArray2<'_, f64>,
        mates: PyReadonlyArray2<'_, f64>,
        context: [f64; 6],
        ball: [f64; 2],
        anchor: [f64; 2],
        goal_x: f64,
        direction: f64,
        sigma: f64,
        spacing_radius: f64,
        carrier_pressure: f64,
        box_level: f64,
        support: f64,
        one_two: f64,
        onside: f64,
        last: Option<[f64; 2]>,
    ) -> PyResult<Vec<f64>> {
        let c = self.constants()?;
        let lanes: Vec<f64> = lanes.as_array().iter().copied().collect();
        Ok(self.spot_scores_core(c, &points.as_array(), &lanes, &opponents.as_array(), &mates.as_array(), context, ball,
                                 anchor, goal_x, direction, sigma, spacing_radius, carrier_pressure, box_level, support,
                                 one_two, onside, last))
    }

    /// Broadcast over any leading shape, like kinematics.reach_ticks; with
    /// `facing` (needs grip), plus the turn each man must make first.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (pos, vel, top, point, reach, grip, facing=None))]
    fn many<'py>(
        &self,
        py: Python<'py>,
        pos: PyReadonlyArrayDyn<'py, f64>,
        vel: PyReadonlyArrayDyn<'py, f64>,
        top: PyReadonlyArrayDyn<'py, f64>,
        point: PyReadonlyArrayDyn<'py, f64>,
        reach: PyReadonlyArrayDyn<'py, f64>,
        grip: bool,
        facing: Option<PyReadonlyArrayDyn<'py, f64>>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let table = if grip || facing.is_some() { Some(self.table()?) } else { None };
        let facing_arr = facing.as_ref().map(|f| f.as_array());
        let (pos, vel, point, top, reach) = (pos.as_array(), vel.as_array(), point.as_array(), top.as_array(), reach.as_array());
        let (px, py_) = split_xy(&pos)?;
        let (vx, vy) = split_xy(&vel)?;
        let (qx, qy) = split_xy(&point)?;
        let face_xy = match facing_arr.as_ref() {
            Some(f) => Some(split_xy(f)?),
            None => None,
        };
        let mut shapes: Vec<&[usize]> = vec![px.shape(), vx.shape(), qx.shape(), top.shape(), reach.shape()];
        if let Some((fx, _)) = face_xy.as_ref() {
            shapes.push(fx.shape());
        }
        let shape = broadcast_shape(&shapes)?;
        let dim = IxDyn(&shape);
        let bad = || PyValueError::new_err("fb_core: shapes do not broadcast");
        let px = px.broadcast(dim.clone()).ok_or_else(bad)?;
        let py_ = py_.broadcast(dim.clone()).ok_or_else(bad)?;
        let vx = vx.broadcast(dim.clone()).ok_or_else(bad)?;
        let vy = vy.broadcast(dim.clone()).ok_or_else(bad)?;
        let qx = qx.broadcast(dim.clone()).ok_or_else(bad)?;
        let qy = qy.broadcast(dim.clone()).ok_or_else(bad)?;
        let tops = top.broadcast(dim.clone()).ok_or_else(bad)?;
        let reaches = reach.broadcast(dim.clone()).ok_or_else(bad)?;
        let faces = match face_xy.as_ref() {
            Some((fx, fy)) => Some((fx.broadcast(dim.clone()).ok_or_else(bad)?, fy.broadcast(dim.clone()).ok_or_else(bad)?)),
            None => None,
        };
        if let (Some((fx, fy)), Some(t)) = (faces.as_ref(), table) {
            let mut out = Vec::with_capacity(shape.iter().product());
            let it = px
                .iter()
                .zip(py_.iter())
                .zip(vx.iter().zip(vy.iter()))
                .zip(qx.iter().zip(qy.iter()))
                .zip(tops.iter().zip(reaches.iter()))
                .zip(fx.iter().zip(fy.iter()));
            for (((((p, q_), (vx, vy)), (qx, qy)), (top, reach)), (fx, fy)) in it {
                out.push(self.solve_faced(t, qx - p, qy - q_, *vx, *vy, *top, *reach, *fx, *fy));
            }
            let out = ArrayD::from_shape_vec(dim, out).map_err(|e| PyValueError::new_err(e.to_string()))?;
            return Ok(out.into_pyarray(py));
        }

        let mut out = Vec::with_capacity(shape.iter().product());
        let it = px
            .iter()
            .zip(py_.iter())
            .zip(vx.iter().zip(vy.iter()))
            .zip(qx.iter().zip(qy.iter()))
            .zip(tops.iter().zip(reaches.iter()));
        for ((((p, q_), (vx, vy)), (qx, qy)), (top, reach)) in it {
            let (ox, oy) = (qx - p, qy - q_);
            out.push(match table {
                Some(t) => self.solve_grip(t, ox, oy, *vx, *vy, *top, *reach),
                None => self.solve_linear(ox, oy, *vx, *vy, *top, *reach),
            });
        }
        let out = ArrayD::from_shape_vec(dim, out).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(out.into_pyarray(py))
    }
}

/// Python's math.hypot, bit for bit (CPython 3.10+ vector_norm for two
/// coordinates: lossless scaling to [0.5, 1), lossless squaring and summing,
/// one differential correction). The C library's hypot (numpy's, Rust's own)
/// differs in the last bit for about one pair in six, enough to change a
/// sorted order; code ported from Python that used math.hypot uses this.
#[inline]
pub fn py_hypot(x: f64, y: f64) -> f64 {
    let (ax, ay) = (x.abs(), y.abs());
    let found_nan = ax.is_nan() || ay.is_nan();
    let mut max = 0.0f64;
    if ax > max {
        max = ax;
    }
    if ay > max {
        max = ay;
    }
    if max.is_infinite() {
        return max;
    }
    if found_nan {
        return f64::NAN;
    }
    if max == 0.0 {
        return max;
    }
    let bits = max.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    if exp_bits == 0 {
        // Subnormal: CPython divides through by DBL_MIN first.
        const DBL_MIN: f64 = f64::MIN_POSITIVE;
        return DBL_MIN * py_hypot(ax / DBL_MIN, ay / DBL_MIN);
    }
    let max_e = exp_bits - 1022; // frexp: max = m * 2^max_e, m in [0.5, 1)
    let scale = 2f64.powi(-max_e);
    let (mut csum, mut frac1, mut frac2) = (1.0f64, 0.0f64, 0.0f64);
    for v in [ax, ay] {
        let x = v * scale;
        let hi = x * x;
        let lo = x.mul_add(x, -hi);
        let s = csum + hi;
        let slo = (csum - s) + hi;
        csum = s;
        frac1 += lo;
        frac2 += slo;
    }
    let mut h = (csum - 1.0 + (frac1 + frac2)).sqrt();
    let hi = -h * h;
    let lo = (-h).mul_add(h, -hi);
    let s = csum + hi;
    let slo = (csum - s) + hi;
    csum = s;
    frac1 += lo;
    frac2 += slo;
    let x = csum - 1.0 + (frac1 + frac2);
    h += x / (2.0 * h);
    h / scale
}

/// off_ball._zonal_assignment_compute's pairing (2026-11-17, speed): the
/// sticky marks kept first, then every (gap, defender, attacker) in sorted
/// order taken greedily while within reach. Returns the (defender, attacker)
/// indices in the order they were assigned. gap = w x |d - t| + (1 - w) x
/// |centre - t| (math.hypot); reach = radius x (setting + max(0, 1 - setting)
/// x danger).
#[pyfunction]
#[pyo3(signature = (dpos, centres, tpos, dangers, settings, radius, w, sticky_j, sticky, keep))]
#[allow(clippy::too_many_arguments)]
fn zonal_pairs(
    dpos: PyReadonlyArray2<'_, f64>,
    centres: PyReadonlyArray2<'_, f64>,
    tpos: PyReadonlyArray2<'_, f64>,
    dangers: PyReadonlyArray1<'_, f64>,
    settings: PyReadonlyArray1<'_, f64>,
    radius: f64,
    w: f64,
    sticky_j: Vec<i64>,
    sticky: bool,
    keep: f64,
) -> Vec<(usize, usize)> {
    let (dpos, centres, tpos) = (dpos.as_array(), centres.as_array(), tpos.as_array());
    let (dangers, settings) = (dangers.as_array(), settings.as_array());
    let (nd, nt) = (dpos.nrows(), tpos.nrows());
    let gap = |i: usize, j: usize| {
        w * py_hypot(dpos[[i, 0]] - tpos[[j, 0]], dpos[[i, 1]] - tpos[[j, 1]])
            + (1.0 - w) * py_hypot(centres[[i, 0]] - tpos[[j, 0]], centres[[i, 1]] - tpos[[j, 1]])
    };
    let reach = |i: usize, j: usize| radius * (settings[i] + (1.0 - settings[i]).max(0.0) * dangers[j]);
    let mut out = Vec::new();
    let mut marked = vec![false; nd];
    let mut taken = vec![false; nt];
    if sticky {
        for i in 0..nd {
            let j = sticky_j[i];
            if j < 0 {
                continue;
            }
            let j = j as usize;
            if !taken[j] && gap(i, j) < keep * reach(i, j) {
                marked[i] = true;
                taken[j] = true;
                out.push((i, j));
            }
        }
    }
    let mut pairs: Vec<(f64, usize, usize)> = Vec::with_capacity(nd * nt);
    for i in 0..nd {
        for j in 0..nt {
            pairs.push((gap(i, j), i, j));
        }
    }
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    for (g, i, j) in pairs {
        if g >= reach(i, j) || marked[i] || taken[j] {
            continue;
        }
        marked[i] = true;
        taken[j] = true;
        out.push((i, j));
    }
    out
}

/// numpy's sum of a row (pairwise_sum): below 8 in order from 0.0; up to 128
/// in eight running sums combined ((0+1)+(2+3))+((4+5)+(6+7)), then the rest
/// in order; longer, halved at a multiple of 8.
fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &x in a {
            res += x;
        }
        return res;
    }
    if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    np_sum(&a[..n2]) + np_sum(&a[n2..])
}

/// numpy's x ** e for a scalar e: its fast paths (square, sqrt, reciprocal,
/// one, itself), else C pow.
#[inline]
fn np_pow(x: f64, e: f64) -> f64 {
    if e == 2.0 {
        x * x
    } else if e == 0.5 {
        x.sqrt()
    } else if e == 1.0 {
        x
    } else if e == -1.0 {
        1.0 / x
    } else if e == 0.0 {
        1.0
    } else {
        x.powf(e)
    }
}

/// def_pool.choose's sums for every option of a defender at once (2026-11-17,
/// speed): _Paths.block_many, _threat_rows of what is left, and
/// _Tables.cover_many weighed into the men held -- numpy's arithmetic element
/// by element (its sums, its powers). Returns (threat left, men held) per
/// option; the second is empty when `others` is.
#[pyfunction]
#[pyo3(signature = (s, d, l2, l, speed, r, air, w_now, k, xs, ts, horizon, block_tau, air_ends,
                    others, t_pass, danger, held_wo, d_speed, press_tau))]
#[allow(clippy::too_many_arguments)]
fn def_pool_core<'py>(
    py: Python<'py>,
    s: PyReadonlyArray2<'py, f64>,
    d: PyReadonlyArray2<'py, f64>,
    l2: PyReadonlyArray1<'py, f64>,
    l: PyReadonlyArray1<'py, f64>,
    speed: PyReadonlyArray1<'py, f64>,
    r: PyReadonlyArray1<'py, f64>,
    air: PyReadonlyArray1<'py, bool>,
    w_now: PyReadonlyArray1<'py, f64>,
    k: f64,
    xs: PyReadonlyArray2<'py, f64>,
    ts: PyReadonlyArray1<'py, f64>,
    horizon: f64,
    block_tau: f64,
    air_ends: f64,
    others: PyReadonlyArray2<'py, f64>,
    t_pass: PyReadonlyArray1<'py, f64>,
    danger: PyReadonlyArray1<'py, f64>,
    held_wo: PyReadonlyArray1<'py, f64>,
    d_speed: f64,
    press_tau: f64,
) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
    let (s, d, l2, l, speed, r, air) = (s.as_array(), d.as_array(), l2.as_array(), l.as_array(), speed.as_array(),
                                        r.as_array(), air.as_array());
    let (w_now, xs, ts) = (w_now.as_array(), xs.as_array(), ts.as_array());
    let (others, t_pass, danger, held_wo) = (others.as_array(), t_pass.as_array(), danger.as_array(), held_wo.as_array());
    let (np_, nx, no) = (s.nrows(), xs.nrows(), others.nrows());
    let hi = 1.0 - air_ends;
    let inv_k = 1.0 / k;
    let dsp = if d_speed > 1e-6 { d_speed } else { 1e-6 };
    let mut thr = Vec::with_capacity(nx);
    let mut hx = Vec::with_capacity(if no > 0 { nx } else { 0 });
    let mut w = vec![0.0f64; np_];
    let mut row = vec![0.0f64; np_.max(no)];
    for i in 0..nx {
        let (x0, x1, t) = (xs[[i, 0]], xs[[i, 1]], ts[i]);
        for p in 0..np_ {
            let a0 = (x0 - s[[p, 0]]) * d[[p, 0]];
            let a1 = (x1 - s[[p, 1]]) * d[[p, 1]];
            let f = ((0.0 + a0 + a1) / l2[p]).max(0.0).min(1.0);
            let q0 = s[[p, 0]] + d[[p, 0]] * f;
            let q1 = s[[p, 1]] + d[[p, 1]] * f;
            let dist = (q0 - x0).hypot(q1 - x1);
            let t_q = f * l[p] / speed[p] + horizon;
            let qq = dist / r[p];
            let close = (-(qq * qq)).exp();
            let early = 1.0 / (1.0 + ((t - t_q) / block_tau).exp());
            let b = if air[p] && f > air_ends && f < hi { 0.0 } else { close * early };
            w[p] = w_now[p] * (1.0 - b);
        }
        let m = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        thr.push(if np_ == 0 || !(m > 0.0) {
            0.0
        } else {
            for p in 0..np_ {
                row[p] = np_pow(w[p] / m, k);
            }
            m * np_pow(np_sum(&row[..np_]), inv_k)
        });
        if no > 0 {
            for o in 0..no {
                let tt = (others[[o, 0]] - x0).hypot(others[[o, 1]] - x1) / dsp;
                let cover = 1.0 / (1.0 + ((tt - t_pass[o]) / press_tau).exp());
                let held = if held_wo[o] >= cover { held_wo[o] } else { cover };
                row[o] = danger[o] * held;
            }
            hx.push(np_sum(&row[..no]));
        }
    }
    (PyArray1::from_vec(py, thr), PyArray1::from_vec(py, hx))
}

/// py_hypot over arrays (for tests: pinned to math.hypot).
#[pyfunction]
fn py_hypot_many<'py>(py: Python<'py>, xs: PyReadonlyArray1<'py, f64>, ys: PyReadonlyArray1<'py, f64>) -> Bound<'py, PyArray1<f64>> {
    let (xs, ys) = (xs.as_array(), ys.as_array());
    let out: Vec<f64> = xs.iter().zip(ys.iter()).map(|(&x, &y)| py_hypot(x, y)).collect();
    PyArray1::from_vec(py, out)
}

#[pymodule]
fn fb_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Reach>()?;
    m.add_function(wrap_pyfunction!(py_hypot_many, m)?)?;
    m.add_function(wrap_pyfunction!(zonal_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(def_pool_core, m)?)?;
    Ok(())
}
