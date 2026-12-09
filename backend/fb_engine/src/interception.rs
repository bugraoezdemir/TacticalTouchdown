//! decisions/interception.py, bit for bit (FB_INERTIA=1, FB_GRIP=1, FB_RUST=1, COMBINE_MODE "max", RUST_RISK on).
//!
//! The single interception primitive: route survival, opponent risk, lane checks, lofted balls, the many-route form.
//! Under FB_RUST=1 the field races of the Python engine run in the Rust kernel `backend/fb_core` (`Reach.lanes`):
//! `lanes` below is that kernel's `lane_one` (read-only source, moved in), `rust_worst` is `_rust_worst`.
//!
//! Left out (dead in both configurations): COMBINE_MODE "product" and the no-kernel numpy/scalar fallbacks of
//! `route_survival`, `lofted_survival` and `route_survival_many` (FB_RUST_RISK=0, a missing wheel, WSFB_COMBINE_MODE).
//! The grip table must be set (`kinematics::set_grip_table`) before any reach function works.
//! The twins are in interception/twins.rs.

use crate::ball_flight::{air_dist, air_pace, air_ticks, arc_point, below_window, flight_ticks, height_at};
use crate::ball_physics::travel_ticks;
use crate::consts::constants::*;
use crate::consts::decisions_interception::{P_EPS, P_PRESSER_BLOCK_COS};
use crate::consts::kinematics::INERTIA;
use crate::kinematics::{self, GripTable};
use crate::models::{Player, Position};
use crate::num::{self, crt, py_hypot, py_max, py_min, V2};
use pyo3::prelude::*;

mod twins;

const EPS: f64 = P_EPS;

/// interception.shift_logit(p, shift, slope=1.0): sigmoid(shift + slope x logit p); 0 and 1 stay 0 and 1.
pub fn shift_logit(p: f64, shift: f64, slope: f64) -> f64 {
    if p <= 0.0 || p >= 1.0 {
        return if p <= 0.0 { 0.0 } else { 1.0 };
    }
    let z = shift + slope * crt::log(p / (1.0 - p));
    if z < -700.0 {
        return 0.0;
    }
    1.0 / (1.0 + crt::exp(-z))
}

/// control_radius(player): how far he can reach to touch the ball; keepers use their hands.
#[inline]
pub fn control_radius(p: &Player) -> f64 {
    if p.position == Position::GK {
        return GK_CONTROL_RADIUS * (0.75 + 0.005 * p.goalkeeping);
    }
    OUTFIELD_CONTROL_RADIUS
}

/// keeper_reach(keeper, height): his whole control radius up to his chest, narrowing above it.
#[inline]
pub fn keeper_reach(k: &Player, height: f64) -> f64 {
    let full = control_radius(k);
    if height <= GK_HANDS_HEIGHT {
        return full;
    }
    let over = py_min(1.0, (height - GK_HANDS_HEIGHT) / (GK_REACH_HEIGHT - GK_HANDS_HEIGHT));
    full * (1.0 - over * over).sqrt()
}

/// physics.in_penalty_area (a private copy: physics.rs is behind a feature).
fn in_penalty_area(pos: V2, goal_x: f64) -> bool {
    let depth = (pos[0] - goal_x).abs();
    depth <= PENALTY_AREA_DEPTH && PENALTY_AREA_TOP <= pos[1] && pos[1] <= PENALTY_AREA_BOTTOM
}

/// The keyword arguments of `opponent_risk` (Python's defaults).
#[derive(Clone, Copy, Debug)]
pub struct RiskOpts {
    pub reaction_ticks: f64,
    pub is_shot: bool,
    pub delay_ticks: f64,
    pub struck: bool,
    pub reach: Option<f64>,
    pub read: bool,
}

impl Default for RiskOpts {
    fn default() -> Self {
        RiskOpts { reaction_ticks: REACTION_TICKS, is_shot: false, delay_ticks: 0.0, struck: true, reach: None, read: false }
    }
}

/// opponent_risk: the probability this one opponent cuts the route out (the scalar Python form).
pub fn opponent_risk(opponent: &Player, origin: V2, target: V2, speed: f64, friction: f64, o: &RiskOpts) -> f64 {
    let mut reaction_ticks = o.reaction_ticks;
    let ex = opponent.pos[0] + opponent.velocity[0] * reaction_ticks;
    let ey = opponent.pos[1] + opponent.velocity[1] * reaction_ticks;

    let (ox, oy) = (origin[0], origin[1]);
    let (sx, sy) = (target[0] - ox, target[1] - oy);
    let seg_len_sq = sx * sx + sy * sy;
    if seg_len_sq < EPS {
        return 0.0;
    }
    let clamp = |dx: f64, dy: f64| -> (f64, f64) {
        let frac = py_min(1.0, py_max(0.0, (dx * sx + dy * sy) / seg_len_sq));
        (frac, py_hypot(dx - sx * frac, dy - sy * frac))
    };
    let (t_moved, gap_moved) = clamp(ex - ox, ey - oy);
    let (t_now, gap_now) = clamp(opponent.pos[0] - ox, opponent.pos[1] - oy);
    let (t, raw_gap) = if gap_now < gap_moved { (t_now, gap_now) } else { (t_moved, gap_moved) };

    let gap = py_max(0.0, raw_gap - match o.reach { None => control_radius(opponent), Some(r) => r });

    let dist_along = t * seg_len_sq.sqrt();

    let mut t_ball = travel_ticks(speed, friction, dist_along);
    if t_ball == f64::INFINITY {
        return 0.0;
    }
    t_ball += o.delay_ticks;

    if opponent.speed < EPS {
        return 0.0;
    }

    let gk_shot = opponent.position == Position::GK && o.is_shot;
    if INERTIA && !gk_shot {
        let meet = [ox + sx * t, oy + sy * t];
        let t_opp = kinematics::reach_ticks(opponent.pos, opponent.velocity, opponent.speed, meet, control_radius(opponent),
                                            kinematics::face_if(opponent, kinematics::foresight(None, None)));
        return finish_risk(t_ball, t_opp, raw_gap, dist_along, opponent, ox, oy, sx, sy, seg_len_sq, o.struck, o.read);
    }

    let mut reach_speed = opponent.speed;
    if gk_shot {
        reaction_ticks = GK_REACTION_TICKS;
        reach_speed = GK_DIVE_SPEED;
    } else if o.is_shot {
        reaction_ticks = SHOT_BLOCK_REACTION_TICKS;
    }

    let travel_ticks_needed = gap / reach_speed;
    let t_opp = if gap <= EPS {
        0.0
    } else {
        let ramp = py_min(1.0, gap / REACTION_RAMP_DISTANCE);
        reaction_ticks * ramp + travel_ticks_needed
    };
    finish_risk(t_ball, t_opp, raw_gap, dist_along, opponent, ox, oy, sx, sy, seg_len_sq, o.struck, o.read)
}

/// _finish_risk: the race turned into a risk, plus the two body-in-the-way rules.
#[allow(clippy::too_many_arguments)]
pub fn finish_risk(t_ball: f64, t_opp: f64, raw_gap: f64, dist_along: f64, opponent: &Player, ox: f64, oy: f64, sx: f64,
                   sy: f64, seg_len_sq: f64, struck: bool, read: bool) -> f64 {
    let z = (t_ball - t_opp) / RISK_TAU;
    let mut risk = if z > -700.0 { 1.0 / (1.0 + crt::exp(-z)) } else { 0.0 };
    let plain = risk;
    if read {
        let z = (t_ball - t_opp - READ_SHIFT_TICKS) / READ_WIDTH_TICKS;
        risk = if z > -700.0 { 1.0 / (1.0 + crt::exp(-z)) } else { 0.0 };
    }
    if raw_gap <= BLOCKING_BODY_RADIUS && dist_along >= BLOCKING_MIN_ALONG && t_ball > 0.0 {
        risk = py_max(risk, BLOCKED_LANE_RISK);
    }
    let px = opponent.pos[0] - ox;
    let py = opponent.pos[1] - oy;
    let p_dist = py_hypot(px, py);
    if EPS < p_dist && p_dist <= PRESSER_BLOCK_RANGE {
        let seg_len = seg_len_sq.sqrt();
        let cos_to_presser = (px * sx + py * sy) / (p_dist * seg_len);
        if cos_to_presser >= P_PRESSER_BLOCK_COS || (struck && on_foot(px, py, sx, sy, seg_len)) {
            risk = py_max(risk, BLOCKED_LANE_RISK);
        } else if struck {
            if !read {
                risk = py_min(risk, PRESSER_SIDE_RISK);
            } else if plain > PRESSER_SIDE_RISK {
                risk = if dist_along > 0.0 { READ_PRESSER_AHEAD_RISK } else { READ_PRESSER_SIDE_RISK };
            }
        }
    }
    risk
}

/// _on_foot (kinematics.FACING is on).
pub fn on_foot(px: f64, py: f64, sx: f64, sy: f64, seg_len: f64) -> bool {
    if !crate::consts::kinematics::FACING {
        return false;
    }
    let along = (px * sx + py * sy) / seg_len;
    along > 0.0 && (px * sy - py * sx).abs() / seg_len <= BLOCK_RADIUS
}

// ── the field in one call: fb_core's `lanes` ─────────────────────────────────

/// The opponents' arrays `_rust_worst` / `route_survival_many` hand to the kernel.
pub struct LaneOpps {
    pub pos: Vec<V2>,
    pub vel: Vec<V2>,
    pub top: Vec<f64>,
    pub ctrl: Vec<f64>,
    pub face: Option<Vec<V2>>,
}

impl LaneOpps {
    pub fn new(opps: &[&Player]) -> Self {
        LaneOpps {
            pos: opps.iter().map(|o| o.pos).collect(),
            vel: opps.iter().map(|o| o.velocity).collect(),
            top: opps.iter().map(|o| o.speed).collect(),
            ctrl: opps.iter().map(|o| control_radius(o)).collect(),
            face: kinematics::faces_if(opps, kinematics::foresight(None, None)),
        }
    }
}

/// interception._travel_ticks_many for one element, as the kernel runs it: inf where the ball dies first.
pub fn travel_ticks_many(speed: f64, friction: f64, dist: f64) -> f64 {
    if dist <= 0.0 {
        return 0.0;
    }
    if friction <= EPS {
        return if speed > EPS { dist / speed } else { f64::INFINITY };
    }
    let thr = BALL_STOP_THRESHOLD;
    let n = (((speed - thr) / friction).floor() + 1.0).min((speed / friction).floor());
    let carry = if speed > thr && n > 0.0 { n * speed - friction * n * (n + 1.0) / 2.0 } else { 0.0 };
    let a = friction / 2.0;
    let b = friction / 2.0 - speed;
    let disc = b * b - 4.0 * a * dist;
    if speed >= EPS && dist <= carry && disc >= 0.0 {
        (-b - disc.max(0.0).sqrt()) / (2.0 * a)
    } else {
        f64::INFINITY
    }
}

/// fb_core `Reach.lane_one`: the chance a ball from (ox, oy) to (tx, ty) at `speed` gets there past the best-placed
/// opponent (1 - the worst risk). Needs at least one opponent.
///
/// The same number, bit for bit, as `lane_one_ref` (the kernel as it was), with less work (speed, 2026-11-30): the
/// worst risk is a maximum, which does not depend on the order the opponents are raced in. Each opponent first gets
/// an exact upper bound of his risk from a cheap lower bound of his reach time (`kinematics::reach_lower_bound`;
/// the risk falls as his time grows, and the margin in the exponent covers the C runtime's rounding); they are raced
/// highest bound first, and the race stops when no bound left can raise the worst. A presser (within
/// PRESSER_BLOCK_RANGE of the origin), whose risk the side rules can set outright, is always raced.
#[allow(clippy::too_many_arguments)]
pub fn lane_one(table: &GripTable, o: &LaneOpps, ox: f64, oy: f64, tx: f64, ty: f64, speed: f64, delay: f64, friction: f64,
                read: bool, struck: bool) -> f64 {
    lane_one_cut(table, o, ox, oy, tx, ty, speed, delay, friction, read, struck, None).expect("no cut")
}

/// `lane_one` that may give up: `cut(w)` says whether the caller has no use for a lane whose worst risk is at least
/// w (it must be monotone: true at w means true at any larger w). After every race, if `cut(worst so far)` holds,
/// the worst can only grow, so None is returned (speed, 2026-11-30). Without `cut` it is `lane_one`.
#[allow(clippy::too_many_arguments)]
pub fn lane_one_cut(table: &GripTable, o: &LaneOpps, ox: f64, oy: f64, tx: f64, ty: f64, speed: f64, delay: f64,
                    friction: f64, read: bool, struck: bool, cut: Option<&dyn Fn(f64) -> bool>) -> Option<f64> {
    const MAXN: usize = 16;
    let n = o.pos.len();
    if n > MAXN {
        return Some(lane_one_ref(table, o, ox, oy, tx, ty, speed, delay, friction, read, struck));
    }
    let (sx, sy) = (tx - ox, ty - oy);
    let seg2 = sx * sx + sy * sy;
    if seg2 < EPS {
        return Some(1.0);
    }
    let seg = seg2.sqrt();
    let clamp = |dx: f64, dy: f64| {
        let frac = ((sx * dx + sy * dy) / seg2).clamp(0.0, 1.0);
        (frac, crt::c_hypot(dx - sx * frac, dy - sy * frac))
    };
    let foot_radius = if crate::consts::kinematics::FACING { BLOCK_RADIUS } else { 0.0 };
    let _prof = crate::prof::scope("interception::lane_one");
    let mut worst = f64::NEG_INFINITY;
    // per opponent: (upper bound, t, raw_gap, dist_along, t_ball, dnx, dny)
    let mut pre = [(0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64); MAXN];
    let mut idx = [0usize; MAXN];
    let mut m = 0usize;
    for j in 0..n {
        let (px, py_, vx, vy) = (o.pos[j][0], o.pos[j][1], o.vel[j][0], o.vel[j][1]);
        let (dnx, dny) = (px - ox, py_ - oy);
        let (t_now, g_now) = clamp(dnx, dny);
        let (t_mov, g_mov) = clamp(dnx + vx * REACTION_TICKS, dny + vy * REACTION_TICKS);
        let (t, raw_gap) = if g_now < g_mov { (t_now, g_now) } else { (t_mov, g_mov) };
        let dist_along = t * seg;
        let ball = travel_ticks_many(speed, friction, dist_along);
        if ball == f64::INFINITY {
            worst = worst.max(0.0);
            continue;
        }
        let t_ball = ball + delay;
        let p_dist2 = dnx * dnx + dny * dny;
        // a presser may be within range (with a margin over the C hypot): always raced
        let mut ub = if p_dist2 <= (PRESSER_BLOCK_RANGE * (1.0 + 1e-9)) * (PRESSER_BLOCK_RANGE * (1.0 + 1e-9)) {
            f64::INFINITY
        } else {
            let (mx, my) = (ox + sx * t - px, oy + sy * t - py_);
            let lb = kinematics::reach_lower_bound(table, mx, my, vx, vy, o.top[j], o.ctrl[j]);
            let z = if read { (t_ball - lb - READ_SHIFT_TICKS) / READ_WIDTH_TICKS } else { (t_ball - lb) / RISK_TAU };
            1.0 / (1.0 + crt::exp(-(z + 1e-6)))
        };
        if raw_gap <= BLOCKING_BODY_RADIUS && dist_along >= BLOCKING_MIN_ALONG && t_ball > 0.0 {
            ub = ub.max(BLOCKED_LANE_RISK);
        }
        if ub.is_nan() {
            ub = f64::INFINITY;
        }
        pre[j] = (ub, t, raw_gap, dist_along, t_ball, dnx, dny);
        // insert j into idx[..m], highest bound first (stable: lower j first among equals)
        let mut k = m;
        while k > 0 && pre[idx[k - 1]].0 < ub {
            idx[k] = idx[k - 1];
            k -= 1;
        }
        idx[k] = j;
        m += 1;
    }
    for &j in &idx[..m] {
        let (ub, t, raw_gap, dist_along, t_ball, dnx, dny) = pre[j];
        if ub <= worst {
            break; // no bound left can raise the worst
        }
        let _prof = crate::prof::scope("interception::lane_one.race");
        let (px, py_, vx, vy) = (o.pos[j][0], o.pos[j][1], o.vel[j][0], o.vel[j][1]);
        let (mx, my) = (ox + sx * t - px, oy + sy * t - py_);
        let t_opp = match &o.face {
            Some(f) => kinematics::solve_faced(table, mx, my, vx, vy, o.top[j], o.ctrl[j], f[j][0], f[j][1]),
            None => kinematics::solve_grip(table, mx, my, vx, vy, o.top[j], o.ctrl[j]),
        };
        let plain = 1.0 / (1.0 + crt::exp(-(t_ball - t_opp) / RISK_TAU));
        let mut risk = if read {
            1.0 / (1.0 + crt::exp(-(t_ball - t_opp - READ_SHIFT_TICKS) / READ_WIDTH_TICKS))
        } else {
            plain
        };
        if raw_gap <= BLOCKING_BODY_RADIUS && dist_along >= BLOCKING_MIN_ALONG && t_ball > 0.0 {
            risk = risk.max(BLOCKED_LANE_RISK);
        }
        let p_dist = crt::c_hypot(dnx, dny);
        if p_dist > EPS && p_dist <= PRESSER_BLOCK_RANGE {
            let along = (dnx * sx + dny * sy) / seg;
            let off_line = (dnx * sy - dny * sx).abs() / seg;
            let on_foot = struck && along > 0.0 && off_line <= foot_radius;
            if on_foot || (dnx * sx + dny * sy) / (p_dist * seg) >= P_PRESSER_BLOCK_COS {
                risk = risk.max(BLOCKED_LANE_RISK);
            } else if struck {
                if !read {
                    risk = risk.min(PRESSER_SIDE_RISK);
                } else if plain > PRESSER_SIDE_RISK {
                    risk = if dist_along > 0.0 { READ_PRESSER_AHEAD_RISK } else { READ_PRESSER_SIDE_RISK };
                }
            }
        }
        worst = worst.max(risk);
        if let Some(c) = cut {
            if c(worst) {
                return None;
            }
        }
    }
    Some(if worst >= 1.0 { 0.0 } else { 1.0 - worst })
}

/// fb_core `Reach.lane_one` as it was (every opponent raced, in order): the reference for `lane_one`.
#[allow(clippy::too_many_arguments)]
pub fn lane_one_ref(table: &GripTable, o: &LaneOpps, ox: f64, oy: f64, tx: f64, ty: f64, speed: f64, delay: f64,
                    friction: f64, read: bool, struck: bool) -> f64 {
    let (sx, sy) = (tx - ox, ty - oy);
    let seg2 = sx * sx + sy * sy;
    if seg2 < EPS {
        return 1.0;
    }
    let seg = seg2.sqrt();
    let clamp = |dx: f64, dy: f64| {
        let frac = ((sx * dx + sy * dy) / seg2).clamp(0.0, 1.0);
        (frac, crt::c_hypot(dx - sx * frac, dy - sy * frac))
    };
    let foot_radius = if crate::consts::kinematics::FACING { BLOCK_RADIUS } else { 0.0 };
    let mut worst = f64::NEG_INFINITY;
    for j in 0..o.pos.len() {
        let (px, py_, vx, vy) = (o.pos[j][0], o.pos[j][1], o.vel[j][0], o.vel[j][1]);
        let (dnx, dny) = (px - ox, py_ - oy);
        let (t_now, g_now) = clamp(dnx, dny);
        let (t_mov, g_mov) = clamp(dnx + vx * REACTION_TICKS, dny + vy * REACTION_TICKS);
        let (t, raw_gap) = if g_now < g_mov { (t_now, g_now) } else { (t_mov, g_mov) };
        let dist_along = t * seg;
        let ball = travel_ticks_many(speed, friction, dist_along);
        if ball == f64::INFINITY {
            worst = worst.max(0.0);
            continue;
        }
        let t_ball = ball + delay;
        let (mx, my) = (ox + sx * t - px, oy + sy * t - py_);
        let t_opp = match &o.face {
            Some(f) => kinematics::solve_faced(table, mx, my, vx, vy, o.top[j], o.ctrl[j], f[j][0], f[j][1]),
            None => kinematics::solve_grip(table, mx, my, vx, vy, o.top[j], o.ctrl[j]),
        };
        let plain = 1.0 / (1.0 + crt::exp(-(t_ball - t_opp) / RISK_TAU));
        let mut risk = if read {
            1.0 / (1.0 + crt::exp(-(t_ball - t_opp - READ_SHIFT_TICKS) / READ_WIDTH_TICKS))
        } else {
            plain
        };
        if raw_gap <= BLOCKING_BODY_RADIUS && dist_along >= BLOCKING_MIN_ALONG && t_ball > 0.0 {
            risk = risk.max(BLOCKED_LANE_RISK);
        }
        let p_dist = crt::c_hypot(dnx, dny);
        if p_dist > EPS && p_dist <= PRESSER_BLOCK_RANGE {
            let along = (dnx * sx + dny * sy) / seg;
            let off_line = (dnx * sy - dny * sx).abs() / seg;
            let on_foot = struck && along > 0.0 && off_line <= foot_radius;
            if on_foot || (dnx * sx + dny * sy) / (p_dist * seg) >= P_PRESSER_BLOCK_COS {
                risk = risk.max(BLOCKED_LANE_RISK);
            } else if struck {
                if !read {
                    risk = risk.min(PRESSER_SIDE_RISK);
                } else if plain > PRESSER_SIDE_RISK {
                    risk = if dist_along > 0.0 { READ_PRESSER_AHEAD_RISK } else { READ_PRESSER_SIDE_RISK };
                }
            }
        }
        worst = worst.max(risk);
    }
    if worst >= 1.0 { 0.0 } else { 1.0 - worst }
}

/// kinematics._rust.lanes(...): `lane_one` for every target. `speeds`/`delays` one per target. Needs opponents.
pub fn lanes(origin: V2, targets: &[V2], speeds: &[f64], delays: &[f64], friction: f64, o: &LaneOpps, read: bool,
             struck: bool) -> Vec<f64> {
    let table = kinematics::grip_table().expect("grip table not set");
    (0..targets.len())
        .map(|i| lane_one(table, o, origin[0], origin[1], targets[i][0], targets[i][1], speeds[i], delays[i], friction, read, struck))
        .collect()
}

/// _rust_worst: the worst opponent's risk to each target from `origin` (opponent_risk's rules, its inertia branch).
#[allow(clippy::too_many_arguments)]
pub fn rust_worst(origin: V2, targets: &[V2], speeds: &[f64], delays: &[f64], friction: f64, opps: &[&Player], struck: bool,
                  read: bool) -> Vec<f64> {
    if opps.is_empty() {
        return vec![0.0; targets.len()];
    }
    let lo = LaneOpps::new(opps);
    lanes(origin, targets, speeds, delays, friction, &lo, read, struck).into_iter().map(|s| 1.0 - s).collect()
}

/// The keyword arguments of `route_survival` (Python's defaults).
#[derive(Clone, Copy, Debug)]
pub struct SurvOpts<'a> {
    pub exclude_ids: &'a [i64],
    pub is_shot: bool,
    pub delay_ticks: f64,
    pub struck: bool,
    pub read: bool,
    pub keeper_shift: Option<f64>,
}

impl Default for SurvOpts<'_> {
    fn default() -> Self {
        SurvOpts { exclude_ids: &[], is_shot: false, delay_ticks: 0.0, struck: true, read: false, keeper_shift: None }
    }
}

/// route_survival: P(ball travels origin -> target without being intercepted). In [0, 1].
pub fn route_survival(origin: V2, target: V2, speed: f64, friction: f64, blockers: &[&Player], o: &SurvOpts) -> f64 {
    let _prof = crate::prof::scope("interception::route_survival");
    let mut rest: Vec<&Player> = Vec::new();
    let mut keepers: Vec<&Player> = Vec::new();
    for &opp in blockers {
        if o.exclude_ids.contains(&opp.player_id) || opp.speed < EPS {
            continue;
        }
        if opp.position == Position::GK && (o.is_shot || o.keeper_shift.is_some()) {
            keepers.push(opp);
        } else {
            rest.push(opp);
        }
    }
    let mut worst = 0.0;
    if !rest.is_empty() {
        worst = rust_worst(origin, &[[target[0], target[1]]], &[speed], &[o.delay_ticks], friction, &rest, o.struck, o.read)[0];
    }
    for opp in keepers {
        let ro = RiskOpts { is_shot: o.is_shot, delay_ticks: o.delay_ticks, struck: o.struck, read: o.read, ..Default::default() };
        let mut r = opponent_risk(opp, origin, target, speed, friction, &ro);
        if let Some(ks) = o.keeper_shift {
            r = shift_logit(r, ks, 1.0);
        }
        worst = py_max(worst, r);
    }
    if worst >= 1.0 { 0.0 } else { 1.0 - worst }
}

/// lofted_survival: P(a lofted ball origin -> target is not cut out in flight). In [0, 1].
#[allow(clippy::too_many_arguments)]
pub fn lofted_survival(origin: V2, target: V2, vh: f64, vz0: f64, blockers: &[&Player], exclude_ids: &[i64], upto: f64,
                       delay_ticks: f64) -> f64 {
    let _prof = crate::prof::scope("interception::lofted_survival");
    let offset = num::sub(target, origin);
    let dist = crt::c_hypot(offset[0], offset[1]);
    if dist < EPS || vh < EPS {
        return 1.0;
    }
    let unit = num::div(offset, dist);
    let t_flight = flight_ticks(vz0);
    let mut worst = 0.0;
    // the men grouped by how high they reach (dict order = first appearance)
    let mut groups: Vec<(f64, Vec<&Player>)> = Vec::new();
    for &opp in blockers {
        if exclude_ids.contains(&opp.player_id) || opp.speed < EPS {
            continue;
        }
        let mut ceiling = HEADER_HEIGHT;
        if opp.position == Position::GK && in_penalty_area(target, if opp.assigned_pos[0] < 52.5 { 0.0 } else { 105.0 }) {
            ceiling = GK_REACH_HEIGHT;
        }
        match groups.iter_mut().find(|(c, _)| *c == ceiling) {
            Some((_, v)) => v.push(opp),
            None => groups.push((ceiling, vec![opp])),
        }
    }
    let o = origin;
    for (ceiling, opps) in &groups {
        let ceiling = *ceiling;
        let rise = if opps[0].position == Position::GK { ceiling } else { py_min(ceiling, RISING_REACH) };
        let (up, _) = below_window(vz0, rise);
        let (over, mut down) = below_window(vz0, ceiling);
        if over >= down {
            down = t_flight / 2.0;
        }
        let d_up = py_min(dist * upto, air_dist(vh, up));
        if d_up > 0.05 {
            let tgt = num::add(o, num::mul(unit, d_up));
            worst = py_max(worst, rust_worst(o, &[tgt], &[d_up / air_ticks(vh, d_up)], &[delay_ticks], 0.0, opps, true, false)[0]);
        }
        let d_down = py_min(dist, air_dist(vh, down));
        let d_end = dist * upto;
        if d_down < d_end - 0.05 && down < t_flight {
            let pace = air_pace(vh, down);
            let from = num::add(o, num::mul(unit, d_down));
            let tgt = num::add(o, num::mul(unit, d_end));
            worst = py_max(worst, rust_worst(from, &[tgt], &[(d_end - d_down) / air_ticks(pace, d_end - d_down)],
                                             &[delay_ticks + down], 0.0, opps, false, false)[0]);
        }
        if worst >= 1.0 {
            return 0.0;
        }
    }
    1.0 - worst
}

/// caught_out: is he too far off his line to get back to a ball over his head by a dive?
pub fn caught_out(keeper_pos: V2, goal_x: f64) -> bool {
    (keeper_pos[0] - goal_x).abs() > GK_CAUGHT_OUT
}

/// bend_miss: how far from a bent shot's real arrival his leap leaves him.
pub fn bend_miss(keeper: &Player, origin: V2, target: V2, vh: f64, curl: f64) -> f64 {
    let offset = num::sub(target, origin);
    let bends_to = 1.0f64.copysign(curl * offset[0]);
    let miss = curl.abs() * vh * GK_LEAP_TICKS * GK_LEAP_TICKS / 2.0;
    let across = target[1] - keeper.pos[1];
    if across * bends_to > 0.0 {
        return miss;
    }
    let ticks = air_ticks(vh, crt::c_hypot(offset[0], offset[1]));
    if across.abs() + miss <= GK_DIVE_SPEED * (ticks - GK_REACTION_TICKS) { miss } else { 0.0 }
}

/// lofted_shot_survival: P(a lofted shot gets to the goal line past everybody). In [0, 1].
#[allow(clippy::too_many_arguments)]
pub fn lofted_shot_survival(origin: V2, target: V2, vh: f64, vz0: f64, blockers: &[&Player], curl: f64, delay_ticks: f64,
                            keeper_shift: Option<f64>) -> f64 {
    let _prof = crate::prof::scope("interception::lofted_shot_survival");
    let offset = num::sub(target, origin);
    let dist = crt::c_hypot(offset[0], offset[1]);
    if dist < EPS || vh < EPS {
        return 1.0;
    }
    let at_line = air_ticks(vh, dist);
    let turn = curl * at_line;
    let lane: &[(f64, f64)] = if curl != 0.0 { &[(0.0, 0.5), (0.5, 1.0)] } else { &[(0.0, 1.0)] };

    // along(): the worst of `opp` over the ball's flight from tick t0 to t1
    let along = |opp: &Player, t0: f64, t1: f64, is_shot: bool, struck: bool, reach: Option<f64>| -> f64 {
        let mut out = 0.0;
        for &(a, b) in lane {
            let start = t0 + (t1 - t0) * a;
            let end = t0 + (t1 - t0) * b;
            let s0 = air_dist(vh, start);
            let s1 = air_dist(vh, end);
            let speed = if end > start { (s1 - s0) / py_max(end - start, 1e-9) } else { vh };
            let ro = RiskOpts { delay_ticks: delay_ticks + start, is_shot, struck, reach, ..Default::default() };
            out = py_max(out, opponent_risk(opp, arc_point(origin, target, py_min(1.0, s0 / dist), turn),
                                            arc_point(origin, target, py_min(1.0, s1 / dist), turn), speed, 0.0, &ro));
        }
        out
    };

    let mut worst = 0.0;
    for &opp in blockers {
        let keeper = opp.position == Position::GK;
        let ceiling = if keeper { GK_REACH_HEIGHT } else { HEADER_HEIGHT };
        let rise = if keeper { ceiling } else { py_min(ceiling, RISING_REACH) };
        let (t_up, t_down) = (below_window(vz0, rise).0, below_window(vz0, ceiling).1);
        let dives = !(keeper && caught_out(opp.pos, target[0]));
        let mut reach = if keeper { Some(keeper_reach(opp, height_at(vz0, at_line))) } else { None };
        if keeper && curl != 0.0 {
            reach = Some(py_max(0.0, reach.unwrap() - bend_miss(opp, origin, target, vh, curl)));
        }
        let mut risk = along(opp, 0.0, py_min(at_line, t_up), dives, true, reach);
        if t_down < at_line {
            risk = py_max(risk, along(opp, t_down, at_line, dives, false, reach));
        }
        if keeper {
            if let Some(ks) = keeper_shift {
                risk = shift_logit(risk, ks, 1.0);
            }
        }
        if risk > worst {
            worst = risk;
            if worst >= 1.0 {
                return 0.0;
            }
        }
    }
    1.0 - worst
}

/// route_survival_many: route_survival for many targets at once (passes only, no exclusions), through the kernel's lanes.
pub fn route_survival_many(origin: V2, targets: &[V2], speeds: &[f64], friction: f64, blockers: &[&Player],
                           delays: Option<&[f64]>, read: bool) -> Vec<f64> {
    let _prof = crate::prof::scope("interception::route_survival_many");
    let m = targets.len();
    let zeros;
    let delays = match delays {
        Some(d) => d,
        None => {
            zeros = vec![0.0; m];
            &zeros
        }
    };
    let opps: Vec<&Player> = blockers.iter().copied().filter(|o| o.speed >= EPS).collect();
    if opps.is_empty() {
        return vec![1.0; m];
    }
    let lo = LaneOpps::new(&opps);
    lanes(origin, targets, speeds, delays, friction, &lo, read, true)
}

/// lane_selfcheck(seed, n): `lane_one` against `lane_one_ref` on n random lanes (bits), the reach solvers against
/// their plain references (solve_linear/grip/faced_ref: bits), and `kinematics::reach_lower_bound` against the reach
/// time it bounds; returns (lanes, lane differences, bounds tried, bounds above the reach time, solver cases, solver
/// differences). The grip table must be set.
#[pyfunction]
fn lane_selfcheck(seed: u64, n: usize) -> (usize, usize, usize, usize, usize, usize) {
    let table = kinematics::grip_table().expect("grip table not set");
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) | 1;
    let mut u = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut diffs, mut bounds, mut bad_bounds, mut solvers, mut solver_diffs) = (0, 0, 0, 0, 0);
    for _ in 0..n {
        let k = 1 + (u() * 11.0) as usize;
        let (ox, oy) = (u() * 105.0, u() * 68.0);
        let near = u() < 0.3;
        let (tx, ty) = if near { (ox + (u() - 0.5) * 20.0, oy + (u() - 0.5) * 20.0) } else { (u() * 105.0, u() * 68.0) };
        let mut lo = LaneOpps { pos: vec![], vel: vec![], top: vec![], ctrl: vec![], face: if u() < 0.8 { Some(vec![]) } else { None } };
        for _ in 0..k {
            let r = u();
            let p = if r < 0.15 {
                [ox + (u() - 0.5) * 4.5, oy + (u() - 0.5) * 4.5] // a presser
            } else if r < 0.35 {
                let f = u();
                [ox + (tx - ox) * f + (u() - 0.5) * 2.0, oy + (ty - oy) * f + (u() - 0.5) * 2.0] // on the line
            } else {
                [u() * 105.0, u() * 68.0]
            };
            let top = 0.15 + u() * 0.3;
            let sp = u() * top * if u() < 0.1 { 1.5 } else { 1.0 };
            let a = u() * std::f64::consts::TAU;
            lo.pos.push(p);
            lo.vel.push([sp * crt::cos(a), sp * crt::sin(a)]);
            lo.top.push(top);
            lo.ctrl.push(0.4 + u() * 1.2);
            if let Some(f) = lo.face.as_mut() {
                let b = u() * std::f64::consts::TAU;
                f.push([crt::cos(b), crt::sin(b)]);
            }
        }
        let speed = 0.3 + u() * 1.5;
        let delay = if u() < 0.5 { 0.0 } else { u() * 10.0 };
        let friction = if u() < 0.2 { 0.0 } else { 0.01 + u() * 0.03 };
        let (read, struck) = (u() < 0.3, u() < 0.7);
        let a = lane_one(table, &lo, ox, oy, tx, ty, speed, delay, friction, read, struck);
        let b = lane_one_ref(table, &lo, ox, oy, tx, ty, speed, delay, friction, read, struck);
        if a.to_bits() != b.to_bits() {
            diffs += 1;
        }
        // the bound itself, on random offsets around each man
        for j in 0..k {
            let (mx, my) = ((u() - 0.5) * 120.0 * u(), (u() - 0.5) * 80.0 * u());
            let (vx, vy) = (lo.vel[j][0], lo.vel[j][1]);
            let lb = kinematics::reach_lower_bound(table, mx, my, vx, vy, lo.top[j], lo.ctrl[j]);
            let t = match &lo.face {
                Some(f) => kinematics::solve_faced(table, mx, my, vx, vy, lo.top[j], lo.ctrl[j], f[j][0], f[j][1]),
                None => kinematics::solve_grip(table, mx, my, vx, vy, lo.top[j], lo.ctrl[j]),
            };
            // the solvers against the reference chain, here and at edge distances (just past reach; n* at a grid point)
            let (fx, fy) = lo.face.as_ref().map_or((1.0, 0.0), |f| (f[j][0], f[j][1]));
            let (top, ctrl) = (lo.top[j], lo.ctrl[j]);
            let sp = (vx * vx + vy * vy).sqrt();
            let g = crate::consts::kinematics::P_GRID_L[(u() * 36.0) as usize];
            let (a1, a2, r1, r2) = (u() * std::f64::consts::TAU, u() * std::f64::consts::TAU, u(), u() - 0.5);
            let d1 = ctrl * (1.0 + 1e-12 * r1);
            let d2 = ctrl + g * top.max(sp) * (1.0 + r2 * 1e-8);
            let edge = [(mx, my), (d1 * crt::cos(a1), d1 * crt::sin(a1)), (d2 * crt::cos(a2), d2 * crt::sin(a2))];
            for (ex, ey) in edge {
                solvers += 1;
                let same = kinematics::solve_faced(table, ex, ey, vx, vy, top, ctrl, fx, fy).to_bits()
                    == kinematics::solve_faced_ref(table, ex, ey, vx, vy, top, ctrl, fx, fy).to_bits()
                    && kinematics::solve_grip(table, ex, ey, vx, vy, top, ctrl).to_bits()
                        == kinematics::solve_grip_ref(table, ex, ey, vx, vy, top, ctrl).to_bits()
                    && kinematics::solve_linear(ex, ey, vx, vy, top, ctrl).to_bits()
                        == kinematics::solve_linear_ref(ex, ey, vx, vy, top, ctrl).to_bits();
                if !same {
                    solver_diffs += 1;
                }
                // the upper bound from rest (reach 0), here and at the grid edges of a man at rest
                let gs = crate::consts::kinematics::P_GRID_L[(u() * 36.0) as usize] - crate::consts::kinematics::P_GRID_SL[(u() * 36.0) as usize];
                let (ax, ay) = (crt::cos(a2) * top * gs.abs() * (1.0 + (u() - 0.5) * 1e-12), crt::sin(a2) * top * gs.abs());
                for (px, py) in [(ex, ey), (ax, ay)] {
                    if !(kinematics::still_reach_upper(table, px, py, top) >= kinematics::solve_grip_ref(table, px, py, 0.0, 0.0, top, 0.0)) {
                        bad_bounds += 1;
                    }
                }
                let lbe = kinematics::reach_lower_bound(table, ex, ey, vx, vy, top, ctrl);
                if !(lbe <= kinematics::solve_faced_ref(table, ex, ey, vx, vy, top, ctrl, fx, fy)
                    && lbe <= kinematics::solve_grip_ref(table, ex, ey, vx, vy, top, ctrl))
                {
                    bad_bounds += 1;
                }
            }
            if !(lb <= t) {
                if bad_bounds < 8 {
                    let lin = kinematics::solve_linear(mx, my, vx, vy, lo.top[j], lo.ctrl[j]);
                    eprintln!("bound {lb} > reach {t} (linear {lin}): o=({mx}, {my}) v=({vx}, {vy}) top={} reach={}",
                              lo.top[j], lo.ctrl[j]);
                }
                bad_bounds += 1;
            }
            bounds += 1;
        }
    }
    (n, diffs, bounds, bad_bounds, solvers, solver_diffs)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(lane_selfcheck, m)?)?;
    twins::register(m)
}
