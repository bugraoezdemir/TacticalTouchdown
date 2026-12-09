//! decisions/pursuit.py, bit for bit (FB_INERTIA=1, FB_GRIP=1, FB_RUST=1; both configurations).
//!
//! The loose-ball and pass-reception races: where to meet a ball, whether an opponent closes on its path, how open
//! the carrier's passes are, how free a point is.  `_mind.cur.NAME` (COME_TO_BALL_MARGIN, WAIT_SAFETY_TICKS) is the
//! `mind` argument: the mind of whoever is deciding.  Players are `&Player`; lists of players are `&[&Player]`.
//!
//! Left out / folded:
//!  * the tick_cache lookups (`_shared_path`, the `opp_ticks_all` cache) and the `_OUTLETS` cache are only caches: the
//!    values are computed directly;
//!  * the `INERTIA = False` branches (dead in both configurations);
//!  * `FB_MEET_REACH` (default "0", off in both configurations): the meeting point is always found at reach 0.  The
//!    `reach` argument of `ball_intercept_point` and `_ticks` is kept (the receiver's race, on_ball, passes one);
//!  * `_first_reach`, `_first_in_pitch_rust`, `_first_in_pitch`: the Python wrappers of fb_core's kernels `first_reach`
//!    / `first_in_pitch` are `first_reach` / `first_in_pitch` here (same search, stopping at the first hit).

use crate::ball_flight::{airborne, trajectory, within_reach};
use crate::ball_physics::{carry_distance_default, nominal_pass_speed, nominal_pass_speeds, travel_distance};
use crate::consts::constants::*;
use crate::consts::decisions_pursuit::{IN_PITCH_MEET, P_EPS};
use crate::interception::{control_radius, route_survival_many};
use crate::kinematics;
use crate::mind::Mind;
use crate::models::{GameState, Player, Position};
use crate::num::{crt, np_maximum, np_minimum, np_norm2, py_hypot, py_max, py_min, py_pow, V2};
use crate::tunables::ci;
use crate::value::position_value;
use crate::wstate::WState;
use pyo3::prelude::*;

const EPS: f64 = P_EPS;

/// models.GameState.teammates_of(player_id): his squad, himself left out.
pub fn teammates_of<'a>(state: &'a GameState, player: &Player) -> Vec<&'a Player> {
    let _prof = crate::prof::scope("pursuit::teammates_of");
    state
        .team(player.team_id)
        .players
        .iter()
        .map(|&i| &state.players[i])
        .filter(|q| q.player_id != player.player_id)
        .collect()
}

/// models.GameState.opponents_of(team_id).
pub fn opponents_of_team(state: &GameState, team_id: i64) -> Vec<&Player> {
    let _prof = crate::prof::scope("pursuit::opponents_of_team");
    crate::offside::opponents_of(state, team_id).iter().map(|&i| &state.players[i]).collect()
}

pub fn prediction_confidence(carrier_speed: f64, straightness: f64, t_arrive: f64) -> f64 {
    let _prof = crate::prof::scope("pursuit::prediction_confidence");
    let spd = py_min(1.0, carrier_speed / py_max(PLAYER_BASE_SPEED, EPS));
    let decay = crt::exp(-t_arrive / LAMBDA_CONFIDENCE_HORIZON);
    py_max(0.0, py_min(1.0, spd * straightness * decay))
}

pub fn compute_lambda(confidence: f64, cover: f64, outlets: f64, pressing: f64) -> f64 {
    let _prof = crate::prof::scope("pursuit::compute_lambda");
    let c = py_max(0.0, py_min(1.0, cover));
    let o = py_max(0.0, py_min(1.0, outlets));
    let mut raw = confidence * (LAMBDA_COVER_FLOOR + (1.0 - LAMBDA_COVER_FLOOR) * c);
    raw *= 1.0 - LAMBDA_OUTLET_WEIGHT * o;
    raw /= 1.0 + PRESSING_LAMBDA_WEIGHT * (pressing - 1.0);
    py_max(0.0, py_min(1.0, raw))
}

pub fn aim_point(ball_pos: V2, carrier_heading: V2, carrier_speed: f64, t_arrive: f64, lam: f64) -> V2 {
    let _prof = crate::prof::scope("pursuit::aim_point");
    let lead = lam * carrier_speed * t_arrive;
    [ball_pos[0] + carrier_heading[0] * lead, ball_pos[1] + carrier_heading[1] * lead]
}

/// Fraction of the carrier's teammates who are open for a pass. In [0, 1].
pub fn opponent_outlets(state: &GameState, carrier: &Player) -> f64 {
    // pursuit._OUTLETS: one entry, keyed by (id(state), tick, carrier, his position, sum(x + 3 y) of everyone)
    let terms: Vec<f64> = state.players.iter().map(|p| p.pos[0] + 3.0 * p.pos[1]).collect();
    let key = (crate::off_ball_def::state_id(), state.tick, carrier.player_id, carrier.pos[0].to_bits(),
               carrier.pos[1].to_bits(), crate::num::py_sum(&terms).to_bits());
    if let Some(v) = OUTLETS.with(|c| c.borrow().filter(|e| e.0 == key).map(|e| e.1)) {
        return v;
    }
    let v = opponent_outlets_compute(state, carrier);
    OUTLETS.with(|c| *c.borrow_mut() = Some((key, v)));
    v
}

type OutletKey = (u64, i64, i64, u64, u64, u64);
thread_local! {
    static OUTLETS: std::cell::RefCell<Option<(OutletKey, f64)>> = const { std::cell::RefCell::new(None) };
}

fn opponent_outlets_compute(state: &GameState, carrier: &Player) -> f64 {
    let _prof = crate::prof::scope("pursuit::opponent_outlets");
    let mates = teammates_of(state, carrier);
    let mut value = 0.0;
    if !mates.is_empty() {
        let far: Vec<&Player> = mates.iter().copied().filter(|m| np_norm2([m.pos[0] - carrier.pos[0], m.pos[1] - carrier.pos[1]]) >= 5.0).collect();
        if !far.is_empty() {
            let pts: Vec<V2> = far.iter().map(|m| m.pos).collect();
            let gaps: Vec<f64> = pts.iter().map(|p| crt::c_hypot(p[0] - carrier.pos[0], p[1] - carrier.pos[1])).collect();
            let paces = nominal_pass_speeds(BALL_FRICTION_COEFF, &gaps);
            let opps = opponents_of_team(state, carrier.team_id);
            let lanes = route_survival_many(carrier.pos, &pts, &paces, BALL_FRICTION_COEFF, &opps, None, false);
            let open_count = lanes.iter().filter(|&&l| l > 0.5).count() as f64;
            value = py_min(1.0, open_count / py_max(1.0, mates.len() as f64 * 0.5));
        }
    }
    value
}

pub fn carrier_straightness(carrier: &Player) -> f64 {
    let _prof = crate::prof::scope("pursuit::carrier_straightness");
    let speed = np_norm2(carrier.velocity);
    py_min(1.0, speed / py_max(PLAYER_BASE_SPEED, EPS))
}

/// his reach time to `p` for the search (reach_ticks as the kernel prices it: with his facing if the plan uses it).
#[inline]
fn need_at(chaser: &Player, p: V2, reach: f64) -> f64 {
    kinematics::reach_ticks(chaser.pos, chaser.velocity, chaser.speed, p, reach, kinematics::face_of(chaser))
}

/// A lower bound of `need_at(chaser, p, reach)` (kinematics::reach_lower_bound): a point whose bound is later than
/// the ball cannot be reached in time, so its race is skipped (speed, 2026-11-30; the same answers bit for bit).
#[inline]
fn need_lb(table: &kinematics::GripTable, chaser: &Player, p: V2, reach: f64) -> f64 {
    let lb = kinematics::reach_lower_bound(table, p[0] - chaser.pos[0], p[1] - chaser.pos[1], chaser.velocity[0],
                                           chaser.velocity[1], chaser.speed, reach);
    if lb.is_nan() { f64::NEG_INFINITY } else { lb }
}

/// `_first_reach`: the first i where reach_ticks(chaser, path[i], reach) <= ts[i] (and ok[i]); -1 if none.
pub fn first_reach(chaser: &Player, path: &[V2], ts: &[f64], reach: f64, ok: Option<&[bool]>) -> i64 {
    let _prof = crate::prof::scope("pursuit::first_reach");
    let table = kinematics::grip_table().expect("grip table not set");
    for i in 0..path.len() {
        if let Some(o) = ok {
            if !o[i] {
                continue;
            }
        }
        if need_lb(table, chaser, path[i], reach) > ts[i] {
            continue; // he needs longer than the ball: not this point
        }
        if need_at(chaser, path[i], reach) <= ts[i] {
            return i as i64;
        }
    }
    -1
}

/// `_first_in_pitch_rust` (fb_core first_in_pitch): the first in-play i with need <= ts[i]; failing that the in-play
/// one he is least late for (the first of equals); the last in-play one if he can reach none; 0 if the path starts
/// out of play.  `ok` false makes a point unreachable.
pub fn first_in_pitch(chaser: &Player, path: &[V2], ts: &[f64], reach: f64, ok: Option<&[bool]>) -> usize {
    let _prof = crate::prof::scope("pursuit::first_in_pitch");
    let mut n = path.len();
    for (i, p) in path.iter().enumerate() {
        if !(p[0] >= 0.0 && p[0] <= PITCH_LENGTH && p[1] >= 0.0 && p[1] <= PITCH_WIDTH) {
            n = i;
            break;
        }
    }
    if n == 0 {
        return 0;
    }
    // The answer is the first i he reaches in time, else the i of the smallest lateness (the first of equals; an
    // infinite or NaN lateness never counts), else n - 1. Pass 1 looks for the first reached i, racing only points
    // whose lower bound is in time; pass 2 (only when none is reached) finds the least late, racing only points whose
    // bound could still beat or tie the best. The same answer as racing every point in order (speed, 2026-11-30).
    let table = kinematics::grip_table().expect("grip table not set");
    let usable = |i: usize| ok.map_or(true, |o| o[i]);
    let mut lbs: Vec<f64> = Vec::with_capacity(n);
    let mut lates: Vec<Option<f64>> = vec![None; n];
    for i in 0..n {
        let lb = if usable(i) { need_lb(table, chaser, path[i], reach) } else { f64::INFINITY };
        lbs.push(lb);
        if lb > ts[i] {
            continue;
        }
        let need = need_at(chaser, path[i], reach);
        if need <= ts[i] {
            return i;
        }
        lates[i] = Some(need - ts[i]);
    }
    let better = |late: f64, i: usize, best_late: f64, best_i: i64| late < best_late || (late == best_late && (i as i64) < best_i);
    let (mut best_i, mut best_late) = (-1i64, f64::INFINITY);
    for i in 0..n {
        if let Some(late) = lates[i] {
            if better(late, i, best_late, best_i) {
                best_late = late;
                best_i = i as i64;
            }
        }
    }
    for i in 0..n {
        if lates[i].is_some() || !usable(i) {
            continue; // raced already; an unusable point is infinitely late
        }
        if !better(lbs[i] - ts[i], i, best_late, best_i) {
            continue; // its lateness is at least the bound's: it cannot win
        }
        let late = need_at(chaser, path[i], reach) - ts[i];
        if better(late, i, best_late, best_i) {
            best_late = late;
            best_i = i as i64;
        }
    }
    if best_i < 0 { n - 1 } else { best_i as usize }
}

/// Earliest point on the ball's own trajectory the chaser can reach, and the tick.
#[allow(clippy::too_many_arguments)]
pub fn ball_intercept_point(ball_pos: V2, ball_velocity: V2, friction: f64, chaser: &Player, max_ticks: usize, height: f64,
                            vz: f64, reach: f64, in_pitch: bool) -> (V2, f64) {
    let _prof = crate::prof::scope("pursuit::ball_intercept_point");
    let speed = py_hypot(ball_velocity[0], ball_velocity[1]);
    let ts: Vec<f64> = (1..=max_ticks).map(|t| t as f64).collect();
    if airborne(height, vz) && chaser.speed > 1e-9 {
        let (path, hs) = trajectory(ball_pos, ball_velocity, height, vz, friction, max_ticks);
        let gk = chaser.position == Position::GK;
        let up = if gk { GK_REACH_HEIGHT } else { HEADER_HEIGHT };
        let low: Vec<bool> = if gk { hs.iter().map(|&h| h <= up).collect() } else { within_reach(height, &hs, up) };
        if in_pitch && IN_PITCH_MEET {
            let i = first_in_pitch(chaser, &path, &ts, reach, Some(&low));
            return (path[i], ts[i]);
        }
        let i = first_reach(chaser, &path, &ts, reach, Some(&low));
        if i >= 0 {
            return (path[i as usize], ts[i as usize]);
        }
        return (path[path.len() - 1], max_ticks as f64);
    }
    if speed < 1e-9 || chaser.speed <= 1e-9 {
        return (ball_pos, 0.0);
    }
    let direction = crate::geometry::normalize(ball_velocity);
    // the whole path at once: the ball's, the same for every chaser
    let path: Vec<V2> = ts
        .iter()
        .map(|&t| {
            let along = travel_distance(speed, friction, t);
            [ball_pos[0] + along * direction[0], ball_pos[1] + along * direction[1]]
        })
        .collect();
    if in_pitch && IN_PITCH_MEET {
        let i = first_in_pitch(chaser, &path, &ts, reach, None);
        return (path[i], ts[i]);
    }
    let i = first_reach(chaser, &path, &ts, reach, None);
    if i >= 0 {
        return (path[i as usize], ts[i as usize]);
    }
    // Cannot catch it in flight: aim for where it comes to rest.
    let rest = carry_distance_default(speed, friction);
    let end = [ball_pos[0] + direction[0] * rest, ball_pos[1] + direction[1] * rest];
    (end, max_ticks as f64)
}

/// Is an opponent getting too close to this ball on its way (from `from_tick` to `until_tick` ticks ahead)?
#[allow(clippy::too_many_arguments)]
pub fn closing_on_path(ball_pos: V2, ball_velocity: V2, friction: f64, opponents: &[&Player], from_tick: i64, until_tick: f64,
                       height: f64, vz: f64, mind: &Mind) -> bool {
    let _prof = crate::prof::scope("pursuit::closing_on_path");
    let last = until_tick.ceil() as i64;
    let outfield: Vec<&Player> = opponents.iter().copied().filter(|o| o.speed > 1e-9).collect();
    if last < from_tick || outfield.is_empty() {
        return false;
    }
    let n = last.max(0) as usize;
    let ts: Vec<f64> = (1..=n).map(|t| t as f64).collect();
    let path: Vec<V2>;
    let mut low: Option<Vec<Vec<bool>>> = None; // [tick][opponent]
    if airborne(height, vz) {
        let (p, hs) = trajectory(ball_pos, ball_velocity, height, vz, friction, n);
        path = p;
        let cols: Vec<Vec<bool>> = outfield
            .iter()
            .map(|o| if o.position == Position::GK { hs.iter().map(|&h| h <= GK_REACH_HEIGHT).collect() } else { within_reach(height, &hs, HEADER_HEIGHT) })
            .collect();
        low = Some((0..n).map(|r| cols.iter().map(|c| c[r]).collect()).collect());
    } else {
        let speed = py_hypot(ball_velocity[0], ball_velocity[1]);
        if speed < EPS {
            return false;
        }
        let d = crate::geometry::normalize(ball_velocity);
        path = ts
            .iter()
            .map(|&t| {
                let along = travel_distance(speed, friction, t);
                [ball_pos[0] + along * d[0], ball_pos[1] + along * d[1]]
            })
            .collect();
    }
    let margin = mind.vals[ci("COME_TO_BALL_MARGIN")];
    let ctrl: Vec<f64> = outfield.iter().map(|o| control_radius(o)).collect();
    // close[r][j] over rows from from_tick-1 (python slice; a negative start counts from the end)
    let rows = n as i64;
    let mut start = from_tick - 1;
    if start < 0 {
        start += rows;
        if start < 0 {
            start = 0;
        }
    }
    let table = kinematics::grip_table().expect("grip table not set");
    for r in (start as usize)..n {
        for (j, o) in outfield.iter().enumerate() {
            if let Some(l) = &low {
                if !l[r][j] {
                    continue; // over his head: not close whatever his time
                }
            }
            if need_lb(table, o, path[r], ctrl[j]) > ts[r] * (1.0 + margin) {
                continue; // he cannot be there in time (exact bound, speed 2026-11-30)
            }
            let need = kinematics::reach_ticks(o.pos, o.velocity, o.speed, path[r], ctrl[j], kinematics::face_of(o));
            let mut close = need <= ts[r] * (1.0 + margin);
            if let Some(l) = &low {
                close &= l[r][j];
            }
            if close {
                return true;
            }
        }
    }
    false
}

pub fn support_need(best_pass_safety: f64) -> f64 {
    let _prof = crate::prof::scope("pursuit::support_need");
    let safety = py_min(1.0, py_max(0.0, best_pass_safety));
    py_pow(1.0 - safety, SUPPORT_FALLOFF)
}

/// Survival of the carrier's most reliable pass to a teammate. In [0, 1].
pub fn best_pass_safety(state: &GameState, carrier: &Player) -> f64 {
    let _prof = crate::prof::scope("pursuit::best_pass_safety");
    let mates: Vec<V2> = teammates_of(state, carrier)
        .iter()
        .filter(|m| m.position != Position::GK && crate::geometry::distance(m.pos, carrier.pos) >= MIN_SUPPORT_PASS_DIST)
        .map(|m| m.pos)
        .collect();
    if mates.is_empty() {
        return 0.0;
    }
    let speeds: Vec<f64> = mates.iter().map(|&p| nominal_pass_speed(BALL_FRICTION_COEFF, crate::geometry::distance(p, carrier.pos))).collect();
    let opps = opponents_of_team(state, carrier.team_id);
    let lanes = route_survival_many(carrier.pos, &mates, &speeds, BALL_FRICTION_COEFF, &opps, None, false);
    // ndarray.max(): the first element, replaced by a larger one (NaN propagates)
    let mut m = lanes[0];
    for &l in &lanes[1..] {
        if m.is_nan() {
            break;
        }
        if l > m || l.is_nan() {
            m = l;
        }
    }
    m
}

/// How free `point` is of opponents. 1.0 = nobody near, 0.0 = crowded.
pub fn space_quality(point: V2, opponents: &[&Player], radius: f64) -> f64 {
    let _prof = crate::prof::scope("pursuit::space_quality");
    if opponents.is_empty() {
        return 1.0;
    }
    // min(generator): the first, replaced by a smaller one
    let mut nearest = py_hypot(point[0] - opponents[0].pos[0], point[1] - opponents[0].pos[1]);
    for o in &opponents[1..] {
        let d = py_hypot(point[0] - o.pos[0], point[1] - o.pos[1]);
        if d < nearest {
            nearest = d;
        }
    }
    py_min(1.0, nearest / radius)
}

/// value.position_value and space_quality for many points (fb_core value_space's result).
pub fn values_spaces(points: &[V2], goal_x: f64, opponents: &[&Player], radius: f64) -> (Vec<f64>, Vec<f64>) {
    let _prof = crate::prof::scope("pursuit::values_spaces");
    (
        points.iter().map(|&p| position_value(p, goal_x)).collect(),
        points.iter().map(|&p| space_quality(p, opponents, radius)).collect(),
    )
}

/// A meeting point off the pitch is not a meeting point.
pub fn on_pitch(point: V2) -> bool {
    0.0 <= point[0] && point[0] <= PITCH_LENGTH && 0.0 <= point[1] && point[1] <= PITCH_WIDTH
}

/// `_ticks`: ticks for `player` to get within `reach` of (x, y).
pub fn ticks(player: &Player, x: f64, y: f64, reach: f64) -> f64 {
    let _prof = crate::prof::scope("pursuit::ticks");
    if reach > 0.0 {
        return kinematics::reach_ticks(player.pos, player.velocity, player.speed, [x, y], reach, kinematics::face_of(player));
    }
    kinematics::reach_ticks_scalar(player.pos[0], player.pos[1], player.velocity[0], player.velocity[1], player.speed, x, y, 0.0)
}

/// `_ticks_many`: `_ticks` to many points.
pub fn ticks_many(player: &Player, xs: &[f64], ys: &[f64], reach: f64) -> Vec<f64> {
    let _prof = crate::prof::scope("pursuit::ticks_many");
    xs.iter().zip(ys).map(|(&x, &y)| ticks(player, x, y, reach)).collect()
}

/// Can we hold this spot with room to spare (no opponent beats us to it)?
pub fn comfortably_ours(point: V2, my_ticks: f64, _receiver: &Player, opponents: &[&Player], mind: &Mind) -> bool {
    let _prof = crate::prof::scope("pursuit::comfortably_ours");
    let movers: Vec<&Player> = opponents.iter().copied().filter(|o| o.speed > 1e-9).collect();
    if movers.is_empty() {
        return true;
    }
    let safety = mind.vals[ci("WAIT_SAFETY_TICKS")];
    // every opponent priced at reach 0, no facing (_reach_ticks_core); one whose lower bound is too late is skipped
    let table = kinematics::grip_table().expect("grip table not set");
    let any = movers.iter().any(|o| {
        if need_lb(table, o, point, 0.0) > my_ticks + safety {
            return false;
        }
        let t = kinematics::reach_ticks_scalar(o.pos[0], o.pos[1], o.velocity[0], o.velocity[1], o.speed, point[0], point[1], 0.0);
        t <= my_ticks + safety
    });
    !any
}

/// Where along the ball's path this player should meet it, and the tick.
#[allow(clippy::too_many_arguments)]
pub fn best_meeting_point(ball_pos: V2, ball_velocity: V2, friction: f64, receiver: &Player, attacking_goal_x: f64,
                          opponents: &[&Player], max_ticks: usize, height: f64, vz: f64, receiver_of_pass: bool,
                          mind: &Mind) -> (V2, f64) {
    let _prof = crate::prof::scope("pursuit::best_meeting_point");
    let reach = 0.0;
    let earliest = ball_intercept_point(ball_pos, ball_velocity, friction, receiver, max_ticks, height, vz, reach, IN_PITCH_MEET && receiver_of_pass);
    let speed = py_hypot(ball_velocity[0], ball_velocity[1]);
    if speed < 1e-9 || receiver.speed <= 1e-9 || airborne(height, vz) {
        return earliest;
    }
    let (early_point, early_tick) = earliest;
    let early_value = position_value(early_point, attacking_goal_x);
    let direction = crate::geometry::normalize(ball_velocity);
    let (mut best_point, mut best_tick, mut best_value) = (early_point, early_tick, early_value);
    let horizon = std::cmp::min(max_ticks as i64, early_tick as i64 + WAIT_HORIZON_TICKS);
    let mut samples: Vec<i64> = Vec::new();
    let mut s = early_tick as i64 + WAIT_STRIDE_TICKS;
    while s < horizon + 1 {
        samples.push(s);
        s += WAIT_STRIDE_TICKS;
    }
    if samples.is_empty() {
        return (best_point, best_tick);
    }
    let big: Vec<f64> = samples.iter().map(|&s| s as f64).collect();
    let travelled_all: Vec<f64> = big
        .iter()
        .map(|&t| {
            if friction <= 1e-9 {
                speed * t
            } else {
                np_minimum(np_maximum(0.0, speed * t - friction * t * (t + 1.0) / 2.0), carry_distance_default(speed, friction))
            }
        })
        .collect();
    let xs: Vec<f64> = travelled_all.iter().map(|&d| ball_pos[0] + direction[0] * d).collect();
    let ys: Vec<f64> = travelled_all.iter().map(|&d| ball_pos[1] + direction[1] * d).collect();
    let mine_all = ticks_many(receiver, &xs, &ys, reach);
    for (k, &t) in samples.iter().enumerate() {
        let (x, y, mine) = (xs[k], ys[k], mine_all[k]);
        if mine > t as f64 {
            continue; // cannot get there in time
        }
        let point = [x, y];
        if !on_pitch(point) {
            break;
        }
        if !comfortably_ours(point, mine, receiver, opponents, mind) {
            continue;
        }
        let value = position_value(point, attacking_goal_x);
        if value > best_value * (1.0 + WAIT_VALUE_MARGIN) && value > best_value {
            best_point = point;
            best_tick = t as f64;
            best_value = value;
        }
    }
    (best_point, best_tick)
}

// ---- twins (parity checks) --------------------------------------------------------------------------------------

fn ps<'a>(st: &'a GameState, idx: &[usize]) -> Vec<&'a Player> {
    idx.iter().map(|&i| &st.players[i]).collect()
}

/// `_mind.enter(team, player)`: the decider's mind (a fresh variant of a split mind).
fn mind_enter(w: &mut WState, p: usize) -> std::sync::Arc<Mind> {
    let tid = w.st.players[p].team_id;
    crate::mind::of(&mut w.st, tid, Some(p), None, true)
}

#[pyfunction]
fn pu_prediction_confidence(carrier_speed: f64, straightness: f64, t_arrive: f64) -> f64 {
    prediction_confidence(carrier_speed, straightness, t_arrive)
}
#[pyfunction]
fn pu_compute_lambda(confidence: f64, cover: f64, outlets: f64, pressing: f64) -> f64 {
    compute_lambda(confidence, cover, outlets, pressing)
}
#[pyfunction]
fn pu_aim_point(ball_pos: V2, heading: V2, carrier_speed: f64, t_arrive: f64, lam: f64) -> V2 {
    aim_point(ball_pos, heading, carrier_speed, t_arrive, lam)
}
#[pyfunction]
fn pu_opponent_outlets(w: &WState, carrier: usize) -> f64 {
    opponent_outlets(&w.st, &w.st.players[carrier])
}
#[pyfunction]
fn pu_carrier_straightness(w: &WState, carrier: usize) -> f64 {
    carrier_straightness(&w.st.players[carrier])
}
#[pyfunction]
#[pyo3(signature = (w, chaser, ball_pos, ball_velocity, friction, max_ticks=120, height=0.0, vz=0.0, reach=0.0, in_pitch=false))]
#[allow(clippy::too_many_arguments)]
fn pu_ball_intercept_point(w: &WState, chaser: usize, ball_pos: V2, ball_velocity: V2, friction: f64, max_ticks: usize, height: f64,
                           vz: f64, reach: f64, in_pitch: bool) -> (V2, f64) {
    ball_intercept_point(ball_pos, ball_velocity, friction, &w.st.players[chaser], max_ticks, height, vz, reach, in_pitch)
}
#[pyfunction]
#[pyo3(signature = (w, decider, ball_pos, ball_velocity, friction, opponents, from_tick, until_tick, height=0.0, vz=0.0))]
#[allow(clippy::too_many_arguments)]
fn pu_closing_on_path(mut w: PyRefMut<WState>, decider: usize, ball_pos: V2, ball_velocity: V2, friction: f64, opponents: Vec<usize>,
                      from_tick: i64, until_tick: f64, height: f64, vz: f64) -> bool {
    let m = mind_enter(&mut w, decider);
    closing_on_path(ball_pos, ball_velocity, friction, &ps(&w.st, &opponents), from_tick, until_tick, height, vz, &m)
}
#[pyfunction]
fn pu_support_need(best_pass_safety: f64) -> f64 {
    support_need(best_pass_safety)
}
#[pyfunction]
fn pu_best_pass_safety(w: &WState, carrier: usize) -> f64 {
    best_pass_safety(&w.st, &w.st.players[carrier])
}
#[pyfunction]
#[pyo3(signature = (w, point, opponents, radius=SPACE_RADIUS))]
fn pu_space_quality(w: &WState, point: V2, opponents: Vec<usize>, radius: f64) -> f64 {
    space_quality(point, &ps(&w.st, &opponents), radius)
}
#[pyfunction]
#[pyo3(signature = (w, points, goal_x, opponents, radius=SPACE_RADIUS))]
fn pu_values_spaces(w: &WState, points: Vec<V2>, goal_x: f64, opponents: Vec<usize>, radius: f64) -> (Vec<f64>, Vec<f64>) {
    values_spaces(&points, goal_x, &ps(&w.st, &opponents), radius)
}
#[pyfunction]
fn pu_on_pitch(point: V2) -> bool {
    on_pitch(point)
}
#[pyfunction]
#[pyo3(signature = (w, player, x, y, reach=0.0))]
fn pu_ticks(w: &WState, player: usize, x: f64, y: f64, reach: f64) -> f64 {
    ticks(&w.st.players[player], x, y, reach)
}
#[pyfunction]
#[pyo3(signature = (w, player, xs, ys, reach=0.0))]
fn pu_ticks_many(w: &WState, player: usize, xs: Vec<f64>, ys: Vec<f64>, reach: f64) -> Vec<f64> {
    ticks_many(&w.st.players[player], &xs, &ys, reach)
}
#[pyfunction]
fn pu_comfortably_ours(mut w: PyRefMut<WState>, decider: usize, point: V2, my_ticks: f64, receiver: usize, opponents: Vec<usize>) -> bool {
    let m = mind_enter(&mut w, decider);
    comfortably_ours(point, my_ticks, &w.st.players[receiver], &ps(&w.st, &opponents), &m)
}
#[pyfunction]
#[pyo3(signature = (w, ball_pos, ball_velocity, friction, receiver, attacking_goal_x, opponents, max_ticks=120, height=0.0, vz=0.0, receiver_of_pass=false))]
#[allow(clippy::too_many_arguments)]
fn pu_best_meeting_point(mut w: PyRefMut<WState>, ball_pos: V2, ball_velocity: V2, friction: f64, receiver: usize, attacking_goal_x: f64,
                         opponents: Vec<usize>, max_ticks: usize, height: f64, vz: f64, receiver_of_pass: bool) -> (V2, f64) {
    let m = mind_enter(&mut w, receiver);
    best_meeting_point(ball_pos, ball_velocity, friction, &w.st.players[receiver], attacking_goal_x, &ps(&w.st, &opponents), max_ticks,
                       height, vz, receiver_of_pass, &m)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pu_prediction_confidence, m)?)?;
    m.add_function(wrap_pyfunction!(pu_compute_lambda, m)?)?;
    m.add_function(wrap_pyfunction!(pu_aim_point, m)?)?;
    m.add_function(wrap_pyfunction!(pu_opponent_outlets, m)?)?;
    m.add_function(wrap_pyfunction!(pu_carrier_straightness, m)?)?;
    m.add_function(wrap_pyfunction!(pu_ball_intercept_point, m)?)?;
    m.add_function(wrap_pyfunction!(pu_closing_on_path, m)?)?;
    m.add_function(wrap_pyfunction!(pu_support_need, m)?)?;
    m.add_function(wrap_pyfunction!(pu_best_pass_safety, m)?)?;
    m.add_function(wrap_pyfunction!(pu_space_quality, m)?)?;
    m.add_function(wrap_pyfunction!(pu_values_spaces, m)?)?;
    m.add_function(wrap_pyfunction!(pu_on_pitch, m)?)?;
    m.add_function(wrap_pyfunction!(pu_ticks, m)?)?;
    m.add_function(wrap_pyfunction!(pu_ticks_many, m)?)?;
    m.add_function(wrap_pyfunction!(pu_comfortably_ours, m)?)?;
    m.add_function(wrap_pyfunction!(pu_best_meeting_point, m)?)?;
    Ok(())
}

/// perception.rs: fresh per-tick answers for a decider with a view of his own (Python clears pursuit._OUTLETS).
pub fn forget_tick_caches() {
    OUTLETS.with(|c| *c.borrow_mut() = None);
}
