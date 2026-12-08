//! decisions/on_ball.py, bit for bit: every option the man on the ball has is scored as P x V x C, and the best one
//! becomes his action (`on_ball_decision`).  Porter I (Workplan WP11).
//!
//! Port notes:
//! * `_mind.enter(team, player)` is `mind::of(st, team_id, Some(i), None, true)` at the top of `on_ball_decision`;
//!   `_mind.cur.NAME` and `_mind.of(team, player).NAME` (the same mind during his decision: the variant is cached on
//!   him for the tick) are `Cx::m`.  `kinematics.DECIDER` and `judgement.NOW` are arguments (`foresight(None, ..)`,
//!   `st.tick`).  `commit._override` is `Cx::ovr` (what `tunables::tempo_bias_with` takes).
//! * Python's per-decision caches (`_MG`, `_ANGLE_HERE`, `_NEAREST`, `pace._WAIT`) are only caches: computed directly
//!   (`_ANGLE_HERE` kept in a Cell: the same number each time).
//! * learning.py: every call is behind `player.profile is not None` (no player has one: state_io refuses profiles) or
//!   `cand.learn_cell is not None` (set only by a profile): no-ops, left out.  `action.learn` is therefore always
//!   None (OnBallAction has no such field).  `cand.learn_through = True` IS set (live, as Python).
//! * hold.py (FB_DECIDE_EVERY) and soft.py (FB_SOFT_CARRIER) are off in both configurations: their branches are left
//!   out, as `_HOLD_NOW`.  adapt.ACTIVE is off: left out.
//! * LEFT OUT (switches off in both configurations; the consts say so): the value map (`_vm.on` false: `_map_v`,
//!   `_net_values` and every `_vm` branch, which also takes the clearing headers' `danger` to the plain `threat`),
//!   LOOKAHEAD (`_add_lookahead`, `_follow_up_value`), FEET_CLEAR (`_pressed_near_goal`, `_pressed_clearance`,
//!   `_second_ball`), OWN_CLEAR_TEAM (`_own_third_clearance`), POSSESSION_GRADUAL, `_may_idle` (needs `not
//!   pace.PACE`), READY (pace.readiness_gain), the PRUNE_RECEPTION=off path (`_best_pruned`), the legacy trap of
//!   `_first_touch_decision` (needs `not control.physics_for`: always true), TOUCH_COUNTS / OWN_CLEAR_COUNTS (counters).
//! * The reception race is fb_core's `reception_race` (FB_RECEPTION_RUST=1 with FB_RUST=1: the numbers the engine
//!   has), `along` of a lofted ball is NumPy's matrix-vector product (FMA: `fma(dx, dirx, dy * diry)`).
//! * temporary copy of off_ball.box_spot_weight: replace at merge.

use crate::actions::{Aim, OnBallAction, OnKind};
use crate::ball_flight::{air_pace, air_ticks, bend_start, height_after, trajectory, turned, within_reach, flight_ticks};
use crate::ball_physics::{carry_distance_default, nominal_pass_speeds, travel_ticks};
use crate::candidates::{self, box_slots, build_candidates, Candidate, Kind, RaceInfo};
use crate::carrier_view::{CarrierViews, ViewCand};
use crate::consts::constants as C;
use crate::consts::decisions_candidates as KC;
use crate::consts::decisions_control as KT;
use crate::consts::decisions_interception::{LANE_READ, P_PRESSER_BLOCK_COS};
use crate::consts::decisions_on_ball as K;
use crate::consts::decisions_pace::PACE;
use crate::consts::decisions_runs::RUNNER_CALLS;
use crate::consts::kinematics as KK;
use crate::control;
use crate::geometry::{distance, normalize};
use crate::interception::{control_radius, lofted_shot_survival, lofted_survival, route_survival, route_survival_many,
                          shift_logit, SurvOpts};
use crate::judgement::{seen, Judged};
use crate::kinematics;
use crate::mind::{self, Mind};
use crate::models::{GameState, Player, Position, Team, TurnAim};
use crate::num::{crt, degrees, dot2, np_clip, np_norm2, py_hypot, py_max, py_min, py_pow, py_sum, V2};
use crate::tunables::{ci, context_multiplier, crossing_bias, direct_bias, lofted_bias, pass_range_bias, possession_bias,
                      risk_bias, tactical_bias, tempo_bias_with, wing_attacks_bias};
use crate::value::{clear_path_bonus, goalside_value, penetration_value, position_value, shot_value, threat};
use crate::zones::classify_zone;
use std::cell::Cell;

macro_rules! mv {
    ($m:expr, $n:ident) => {
        $m.get(ci(stringify!($n)))
    };
}

#[inline]
fn hyp(v: V2) -> f64 {
    crt::c_hypot(v[0], v[1]) // np.hypot
}
#[inline]
fn sub(a: V2, b: V2) -> V2 {
    [a[0] - b[0], a[1] - b[1]]
}
#[inline]
fn add(a: V2, b: V2) -> V2 {
    [a[0] + b[0], a[1] + b[1]]
}
#[inline]
fn mulk(a: V2, k: f64) -> V2 {
    [a[0] * k, a[1] * k]
}
#[inline]
fn divk(a: V2, k: f64) -> V2 {
    [a[0] / k, a[1] / k]
}

/// What a decision reads: the state, who decides, his mind (`_mind.cur`) and the commit override.
pub struct Cx<'a> {
    pub st: &'a GameState,
    pub pi: usize,
    pub m: &'a Mind,
    /// commit._override: the team id the carrier who spots the gap plays for
    pub ovr: Option<i64>,
    pub opp: Vec<usize>,
    here: Cell<Option<f64>>,
}

impl<'a> Cx<'a> {
    pub fn new(st: &'a GameState, pi: usize, m: &'a Mind, ovr: Option<i64>) -> Self {
        let opp = crate::offside::opponents_of(st, st.players[pi].team_id).to_vec();
        Cx { st, pi, m, ovr, opp, here: Cell::new(None) }
    }
    #[inline]
    pub fn player(&self) -> &'a Player {
        &self.st.players[self.pi]
    }
    #[inline]
    pub fn team(&self) -> &'a Team {
        self.st.team(self.player().team_id)
    }
    pub fn opps(&self) -> Vec<&'a Player> {
        self.opp.iter().map(|&i| &self.st.players[i]).collect()
    }
    #[inline]
    pub fn goal_x(&self) -> f64 {
        if self.team().direction == 1 { C::PITCH_LENGTH } else { 0.0 }
    }
    #[inline]
    pub fn tempo(&self) -> f64 {
        tempo_bias_with(self.player(), self.team(), self.ovr)
    }
}

fn opp_ids(cx: &Cx) -> Vec<usize> {
    cx.opp.clone()
}

fn on_pitch_mask_one(s: V2) -> bool {
    (s[0] >= C::TOUCHLINE_MARGIN) & (s[0] <= C::PITCH_LENGTH - C::TOUCHLINE_MARGIN) & (s[1] >= C::TOUCHLINE_MARGIN)
        & (s[1] <= C::PITCH_WIDTH - C::TOUCHLINE_MARGIN)
}

fn np_min_all(a: &[f64]) -> f64 {
    let mut m = a[0];
    for &x in a {
        if x.is_nan() {
            return x;
        }
        if x < m {
            m = x;
        }
    }
    m
}

fn np_max_all(a: &[f64]) -> f64 {
    let mut m = a[0];
    for &x in a {
        if x.is_nan() {
            return x;
        }
        if x > m {
            m = x;
        }
    }
    m
}

// ── small factors ────────────────────────────────────────────────────────────

/// _pass_range_factor(dist, bias)
pub fn pass_range_factor(dist: f64, bias: f64) -> f64 {
    if bias == 1.0 || dist <= 1e-9 || bias <= 0.0 {
        return 1.0;
    }
    py_pow(bias, C::PASS_RANGE_EXPONENT * crt::log(dist / C::PASS_RANGE_PIVOT_M))
}

/// direct_factor(run, direct)
pub fn direct_factor(run: f64, direct: f64) -> f64 {
    if direct == 1.0 || direct <= 0.0 {
        return 1.0;
    }
    py_pow(direct, 1.0 - 2.0 * py_min(1.0, run / C::DIRECT_RUN_M))
}

/// _receiver_run(cand, player, state)
pub fn receiver_run(cand: &Candidate, cx: &Cx) -> f64 {
    if let Some(rid) = cand.recipient_id {
        return distance(cx.st.get_player(rid).expect("recipient").pos, cand.target);
    }
    let mut best: Option<f64> = None;
    for q in candidates::teammates_of(cx.st, cx.pi) {
        let d = distance(cx.st.players[q].pos, cand.target);
        best = Some(match best {
            Some(b) if !(d < b) => b,
            _ => d,
        });
    }
    best.unwrap_or(0.0)
}

/// _wing_tilt(target, wing)
pub fn wing_tilt(target: V2, wing: f64) -> f64 {
    if wing == 1.0 {
        return 1.0;
    }
    let out = (target[1] - C::PITCH_WIDTH / 2.0).abs();
    let flank = py_min(1.0, py_max(0.0, (out - C::WING_INNER_M) / (C::WING_OUTER_M - C::WING_INNER_M)));
    if flank > 0.0 { py_pow(wing, C::WING_TILT_GAIN * flank) } else { 1.0 }
}

/// aim_of(cand): what a kick is, to find it again next tick (Player.turn_aim).
pub fn aim_of(c: &Candidate) -> Aim {
    Aim { kind: c.kind.name().to_string(), recipient: c.recipient_id, target: Some(c.target), lofted: c.vz > 0.0,
          cross: c.is_cross }
}

/// _is_aim(cand, player, state)
pub fn is_aim(cand: &Candidate, player: &Player, tick: i64) -> bool {
    let a: &TurnAim = player.turn_aim.as_ref().expect("turn_aim");
    if tick - a.tick > 2 || cand.kind.name() != a.kind || cand.recipient_id != a.recipient {
        return false;
    }
    if (cand.vz > 0.0) != a.lofted || cand.is_cross != a.cross {
        return false;
    }
    let lim = if a.kind == "shot" { K::TURN_AIM_SHOT_M } else { K::TURN_AIM_M };
    distance(cand.target, a.target.expect("turn_aim target")) <= lim
}

/// _doubles_back(cand, player, state): does this dribble go more than DRIBBLE_BACK_RAD off his last one?
pub fn doubles_back(cand: &Candidate, player: &Player, tick: i64) -> bool {
    let (heading, t) = match player.dribble_heading {
        Some(h) => h,
        None => return false,
    };
    if tick - t > K::DRIBBLE_STICK_TICKS {
        return false;
    }
    let way = sub(cand.target, player.pos);
    let n = crt::c_hypot(way[0], way[1]);
    if n < 1e-9 {
        return false;
    }
    dot2(divk(way, n), heading) < crt::cos(K::DRIBBLE_BACK_RAD) - 1e-9
}

/// _clear_path(player, opponents, attacking_goal_x)
pub fn clear_path(cx: &Cx, opponents: &[&Player]) -> f64 {
    let _prof = crate::prof::scope("on_ball::clear_path");
    let player = cx.player();
    let goal = cx.goal_x();
    let bonus = clear_path_bonus(player.pos, opponents, goal, cx.m);
    if !K::CLEAR_PATH_FADE || bonus == 1.0 {
        return bonus;
    }
    let left = py_max(0.0, 1.0 - shot_value(player.pos, goal) / K::CLEAR_PATH_FADE_SV);
    1.0 + (bonus - 1.0) * left
}

// ── shots: the frame and the posts ───────────────────────────────────────────

/// _normal_cdf(z)
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * (1.0 + crt::erf(z / 2.0f64.sqrt()))
}

/// _strike_sigma(player, kick)
pub fn strike_sigma(player: &Player, kick: Option<V2>) -> f64 {
    strike_sigma_g(player, kick, false)
}

/// _strike_sigma(player, kick, graded)
pub fn strike_sigma_g(player: &Player, kick: Option<V2>, graded: bool) -> f64 {
    let s = strike_sigma_plain(player, kick);
    if graded { py_max(s, control::strike_floor(player, kick, true)) } else { s }
}

fn strike_sigma_plain(player: &Player, kick: Option<V2>) -> f64 {
    let sigma = C::SHOT_ERROR_MAX_RAD * (1.0 - py_min(1.0, py_max(0.0, player.shooting / 100.0)));
    sigma * control::strike_error_factor(player, kick)
}

/// _inside_posts(origin, target, sigma)
pub fn inside_posts(origin: V2, target: V2, sigma: f64) -> f64 {
    if sigma <= 0.0 {
        return 1.0;
    }
    let aim = sub(target, origin);
    let bearing = crt::atan2(aim[1], aim[0]);
    let mut off = [0.0f64; 2];
    for (k, post) in [C::GOAL_TOP_Y, C::GOAL_BOTTOM_Y].into_iter().enumerate() {
        let angle = crt::atan2(post - origin[1], target[0] - origin[0]) - bearing;
        off[k] = crt::atan2(crt::sin(angle), crt::cos(angle));
    }
    normal_cdf(py_max(off[0], off[1]) / sigma) - normal_cdf(py_min(off[0], off[1]) / sigma)
}

/// _on_frame(cand, player)
pub fn on_frame(cand: &Candidate, player: &Player) -> f64 {
    on_frame_g(cand, player, false)
}

/// _on_frame(cand, player, graded)
pub fn on_frame_g(cand: &Candidate, player: &Player, graded: bool) -> f64 {
    let miss = 1.0 - py_min(1.0, py_max(0.0, player.shooting / 100.0));
    if miss <= 0.0 {
        return 1.0;
    }
    let aim = sub(cand.target, player.pos);
    let ticks = air_ticks(cand.speed, np_norm2(aim));
    let angle = if KC::AIM_IN_THE_AIR { strike_sigma_g(player, Some(aim), graded) } else { C::SHOT_ERROR_MAX_RAD * miss };
    let sigma = py_hypot(angle * C::LOFT_ANGLE_ERROR_GAIN, 0.5 * cand.curl * ticks * C::SHOT_CURL_ERROR_MAX * miss);
    let wide = inside_posts(player.pos, cand.target, sigma);
    let rise = height_after(0.0, cand.vz, ticks);
    wide * normal_cdf((C::CROSSBAR_HEIGHT - rise) / (cand.vz * C::SHOT_LIFT_ERROR_MAX * miss * ticks))
}

/// _on_target(cand, player)
pub fn on_target(cand: &Candidate, player: &Player) -> f64 {
    on_target_g(cand, player, false)
}

/// _on_target(cand, player, graded)
pub fn on_target_g(cand: &Candidate, player: &Player, graded: bool) -> f64 {
    inside_posts(player.pos, cand.target, strike_sigma_g(player, Some(sub(cand.target, player.pos)), graded))
}

// ── receivers ────────────────────────────────────────────────────────────────

/// _keep_after_jump(pace, receiver, state, aerial)
pub fn keep_after_jump(cx: &Cx, pace: f64, receiver: &Player, aerial: bool) -> f64 {
    let _prof = crate::prof::scope("on_ball::keep_after_jump");
    let j = control::roll_distance(control::jump_speed_g(pace, receiver, aerial, mv!(cx.m, JUDGE_TOUCH_JUMP), cx.st.aerial, 1.0));
    if j <= C::CAPTURE_RADIUS {
        return 1.0;
    }
    let mut t_opp = 1e9;
    let mut first = true;
    for &oi in crate::offside::opponents_of(cx.st, receiver.team_id) {
        let o = &cx.st.players[oi];
        if o.speed > 1e-9 {
            let d = distance(o.pos, receiver.pos) / py_max(o.speed, 1e-9);
            if first || d < t_opp {
                t_opp = d;
                first = false;
            }
        }
    }
    let t_me = j / py_max(control::dribble_top_speed(receiver), 1e-9);
    let win = |gap: f64| 1.0 / (1.0 + crt::exp(-py_max(-50.0, py_min(50.0, gap / C::DRIBBLE_RACE_TAU))));
    py_min(1.0, win(t_opp - t_me) / py_max(win(t_opp), 1e-9))
}

/// _receivable_pace(cand, passer, state)
pub fn receivable_pace(cand: &Candidate, cx: &Cx) -> f64 {
    let _prof = crate::prof::scope("on_ball::receivable_pace");
    let passer = cx.player();
    let rid = match cand.recipient_id {
        Some(r) => r,
        None => return 1.0,
    };
    let receiver = match cx.st.get_player(rid) {
        Some(r) => r,
        None => return 1.0,
    };
    let offset = sub(cand.target, passer.pos);
    let dist = hyp(offset);
    if dist < 1e-9 {
        return 1.0;
    }
    let take = |pace: f64| -> f64 {
        if cand.is_cross { control::first_time_quality(pace, receiver, 1.0, 1.0) } else { control::control_probability(pace, receiver) }
    };
    if control::physics_for(receiver.team_id) && !cand.is_cross {
        if cand.vz > 0.0 {
            if cand.clip {
                let ahead = air_pace(cand.speed, flight_ticks(cand.vz)) * C::BOUNCE_KEEP;
                let across = control::relative_speed(mulk(divk(offset, dist), ahead), receiver.velocity);
                return keep_after_jump(cx, hyp([across, cand.vz * C::BOUNCE_RESTITUTION]), receiver, true);
            }
            let across = control::relative_speed(mulk(divk(offset, dist), cand.speed), receiver.velocity);
            return keep_after_jump(cx, hyp([across, cand.vz]), receiver, true);
        }
        let t = travel_ticks(cand.speed, cand.friction, dist);
        if t == f64::INFINITY {
            return 1.0;
        }
        let arrival = py_max(0.0, cand.speed - cand.friction * t);
        return keep_after_jump(cx, control::relative_speed(mulk(divk(offset, dist), arrival), receiver.velocity), receiver, false);
    }
    if cand.vz > 0.0 {
        if cand.clip {
            let ahead = air_pace(cand.speed, flight_ticks(cand.vz)) * C::BOUNCE_KEEP;
            let across = control::relative_speed(mulk(divk(offset, dist), ahead), receiver.velocity);
            let pace = hyp([across, cand.vz * C::BOUNCE_RESTITUTION]);
            return take(pace) * C::AERIAL_CONTROL_FACTOR;
        }
        let across = control::relative_speed(mulk(divk(offset, dist), cand.speed), receiver.velocity);
        let pace = hyp([across, cand.vz]);
        return take(pace) * (if cand.is_cross { 1.0 } else { C::AERIAL_CONTROL_FACTOR });
    }
    let t = travel_ticks(cand.speed, cand.friction, dist);
    if t == f64::INFINITY {
        return 1.0;
    }
    let arrival = py_max(0.0, cand.speed - cand.friction * t);
    take(control::relative_speed(mulk(divk(offset, dist), arrival), receiver.velocity))
}

/// _reception_probability(cand, passer, state, opponents): P(the intended receiver, not an opponent, is first to the
/// moving ball) -- fb_core's race.
pub fn reception_probability(cand: &Candidate, cx: &Cx) -> f64 {
    let _prof = crate::prof::scope("on_ball::reception_probability");
    let passer = cx.player();
    let st = cx.st;
    let rid = match cand.recipient_id {
        Some(r) => r,
        None => return 1.0,
    };
    let receiver = match st.get_player(rid) {
        Some(r) => r,
        None => return 0.0,
    };
    let origin = passer.pos;
    let offset = sub(cand.target, origin);
    let dist = np_norm2(offset);
    if dist < 1e-9 || cand.speed <= 1e-9 {
        return 0.0;
    }
    let direction = divk(offset, dist);

    // np.arange(1.0, H + 1.0, 2.0)
    let mut t: Vec<f64> = Vec::new();
    let mut x = 1.0;
    while x < C::RECEPTION_HORIZON_TICKS as f64 + 1.0 {
        t.push(x);
        x += 2.0;
    }
    let n = t.len();
    let mut reach_out: Option<Vec<bool>> = None;
    let mut reach_gk: Option<Vec<bool>> = None;
    let mut pts: Vec<V2> = Vec::with_capacity(n);
    let mut along: Vec<f64> = Vec::with_capacity(n);
    if cand.vz > 0.0 {
        let (path, hs) = trajectory(origin, mulk(direction, cand.speed), 0.0, cand.vz, cand.friction, t[n - 1] as usize);
        let idx: Vec<usize> = t.iter().map(|&v| v as usize - 1).collect();
        let wr = within_reach(0.0, &hs, C::HEADER_HEIGHT);
        reach_out = Some(idx.iter().map(|&i| wr[i]).collect());
        reach_gk = Some(idx.iter().map(|&i| hs[i] <= C::GK_REACH_HEIGHT).collect());
        for &i in &idx {
            let p = path[i];
            pts.push(p);
            let d = sub(p, origin);
            // (pts - origin) @ direction: NumPy's matrix-vector product, fused (n >= 2 rows)
            along.push(d[0].mul_add(direction[0], d[1] * direction[1]));
        }
    } else {
        let stop = cand.speed / py_max(cand.friction, 1e-12);
        for &ti in &t {
            let tt = crate::num::np_minimum(ti, stop);
            let a = cand.speed * tt - cand.friction * tt * (tt + 1.0) / 2.0;
            along.push(a);
            pts.push([origin[0] + a * direction[0], origin[1] + a * direction[1]]);
        }
    }
    let on_pitch: Vec<bool> = pts
        .iter()
        .map(|p| (p[0] >= 0.0) & (p[0] <= C::PITCH_LENGTH) & (p[1] >= 0.0) & (p[1] <= C::PITCH_WIDTH))
        .collect();
    let mask: Vec<bool> = (0..n).map(|i| (along[i] >= C::RECEPTION_FROM_FRACTION * dist) & on_pitch[i]).collect();
    if !mask.iter().any(|&b| b) {
        return 0.0;
    }
    let mut t_line = f64::INFINITY;
    if K::LINE_RACE {
        if let Some(g) = (0..n).find(|&i| !on_pitch[i] && along[i] > 0.0) {
            t_line = t[g] + cand.turn;
        }
    }
    let keep: Vec<usize> = (0..n).filter(|&i| mask[i]).collect();
    let tm: Vec<f64> = keep.iter().map(|&i| t[i] + cand.turn).collect();
    let pm: Vec<V2> = keep.iter().map(|&i| pts[i]).collect();
    let ro: Option<Vec<bool>> = reach_out.as_ref().map(|v| keep.iter().map(|&i| v[i]).collect());
    let rg: Option<Vec<bool>> = reach_gk.as_ref().map(|v| keep.iter().map(|&i| v[i]).collect());
    let low = |gk: bool, i: usize| -> bool {
        match (&ro, &rg) {
            (Some(o), Some(g)) => if gk { g[i] } else { o[i] },
            _ => true,
        }
    };
    let opponents = cx.opps();
    // fb_core reception_race
    let me_face = kinematics::face_of(receiver);
    let me_ctrl = control_radius(receiver);
    let me_gk = receiver.position == Position::GK;
    let mut t_receiver = f64::INFINITY;
    for i in 0..pm.len() {
        if low(me_gk, i)
            && kinematics::reach_within(receiver.pos, receiver.velocity, receiver.speed, pm[i], me_ctrl, me_face, tm[i])
        {
            t_receiver = tm[i];
            break;
        }
    }
    let mut t_opponent = f64::INFINITY;
    if t_receiver.is_finite() {
        let faces = kinematics::faces_of(&opponents);
        for (j, o) in opponents.iter().enumerate() {
            let f = faces.as_ref().map(|f| f[j]);
            let ctrl = control_radius(o);
            let gk = o.position == Position::GK;
            for i in 0..pm.len() {
                if tm[i] >= t_opponent {
                    break;
                }
                if low(gk, i) && kinematics::reach_within(o.pos, o.velocity, o.speed, pm[i], ctrl, f, tm[i]) {
                    t_opponent = tm[i];
                    break;
                }
            }
        }
    }
    if t_receiver == f64::INFINITY {
        return 0.0;
    }
    let t_opponent = py_min(t_opponent, t_line);
    if t_opponent == f64::INFINITY {
        return 1.0;
    }
    1.0 / (1.0 + crt::exp(-(t_opponent - t_receiver) / C::RECEPTION_TAU))
}

// ── the new pass decision (GameState.pass_race, 2026-12-05/06, Workplan 10.30) ──────────────────────────────────

/// _race_pass(cand, state, team_id): is this option judged by the new pass decision? A pass to a team-mate, not a
/// cross, not a clearance, by a side on the new decision (candidates::pass_race_on).
pub fn race_pass(cand: &Candidate, cx: &Cx) -> bool {
    candidates::pass_race_on(cx.st, cx.player().team_id)
        && cand.kind == Kind::Pass
        && cand.recipient_id.is_some()
        && !cand.is_cross
        && !cand.is_clearance
}

/// _intercept_guess(): the passer's guess that a defender who can get to the ball goes for it (mind: intercept_guess)
fn intercept_guess(cx: &Cx) -> f64 {
    py_min(1.0, py_max(0.0, mv!(cx.m, PASS_RACE_GUESS)))
}

#[inline]
fn race_sig(z: f64) -> f64 {
    1.0 / (1.0 + crt::exp(-py_max(-50.0, py_min(50.0, z))))
}

/// the race of a candidate, worked out once (Python Candidate.race_info)
pub fn race_of(cand: &mut Candidate, cx: &Cx) -> RaceInfo {
    if let Some(r) = cand.race_info {
        return r;
    }
    let r = pass_race(cand, cx);
    cand.race_info = Some(r);
    r
}

/// _pass_race(cand, passer, state, opponents): ONE race along the whole path of the ball from PASS_RACE_FROM_TICK;
/// the receiver at the pass point unless an opponent can get to the path first (PASS_RACE_RECEIVER_POINT); each
/// opponent with the guess g, by his best lateness before the receiver has it (PASS_RACE_LATE), the old lane's body
/// and presser rules (PASS_RACE_BODY); the line; PASS_RACE_BASE.
/// The path of a pass for the race (pass_race's first part, shared with race_bound): the points from
/// PASS_RACE_FROM_TICK until the ball leaves the pitch, their ticks (with the turn), how far along each is, where the
/// ball is low enough (in the air), and the tick it leaves the pitch.
struct RacePath {
    direction: V2,
    dist: f64,
    pts: Vec<V2>,
    along: Vec<f64>,
    tt: Vec<f64>,
    reach_out: Option<Vec<bool>>,
    reach_gk: Option<Vec<bool>>,
    t_line: f64,
    n: usize,
}

impl RacePath {
    #[inline]
    fn low(&self, gk: bool, i: usize) -> bool {
        match (&self.reach_out, &self.reach_gk) {
            (Some(o), Some(g)) => if gk { g[i] } else { o[i] },
            _ => true,
        }
    }
}

/// None where pass_race gives up before the receiver (no length, no pace, no point on the pitch): p 0, never had.
fn race_path(cand: &Candidate, origin: V2) -> Option<RacePath> {
    let offset = sub(cand.target, origin);
    let dist = np_norm2(offset);
    if dist < 1e-9 || cand.speed <= 1e-9 {
        return None;
    }
    let direction = divk(offset, dist);
    // np.arange(PASS_RACE_FROM_TICK, H + 1.0, 1.0)
    let mut t: Vec<f64> = Vec::new();
    let mut x = C::PASS_RACE_FROM_TICK;
    while x < C::RECEPTION_HORIZON_TICKS as f64 + 1.0 {
        t.push(x);
        x += 1.0;
    }
    let nt = t.len();
    if nt == 0 {
        return None;
    }
    let mut reach_out: Option<Vec<bool>> = None;
    let mut reach_gk: Option<Vec<bool>> = None;
    let mut pts: Vec<V2> = Vec::with_capacity(nt);
    let mut along: Vec<f64> = Vec::with_capacity(nt);
    if cand.vz > 0.0 {
        let (path, hs) = trajectory(origin, mulk(direction, cand.speed), 0.0, cand.vz, cand.friction, t[nt - 1] as usize);
        let idx: Vec<usize> = t.iter().map(|&v| v as usize - 1).collect();
        let wr = within_reach(0.0, &hs, C::HEADER_HEIGHT);
        reach_out = Some(idx.iter().map(|&i| wr[i]).collect());
        reach_gk = Some(idx.iter().map(|&i| hs[i] <= C::GK_REACH_HEIGHT).collect());
        for &i in &idx {
            let p = path[i];
            pts.push(p);
            let d = sub(p, origin);
            // (pts - origin) @ direction: NumPy's matrix-vector product, fused (n >= 2 rows)
            along.push(d[0].mul_add(direction[0], d[1] * direction[1]));
        }
    } else {
        let stop = cand.speed / py_max(cand.friction, 1e-12);
        for &ti in &t {
            let tt = crate::num::np_minimum(ti, stop);
            let a = cand.speed * tt - cand.friction * tt * (tt + 1.0) / 2.0;
            along.push(a);
            pts.push([origin[0] + a * direction[0], origin[1] + a * direction[1]]);
        }
    }
    let gone = (0..nt).find(|&i| {
        let p = pts[i];
        !((p[0] >= 0.0) & (p[0] <= C::PITCH_LENGTH) & (p[1] >= 0.0) & (p[1] <= C::PITCH_WIDTH))
    });
    let t_line = match gone {
        Some(g) => t[g] + cand.turn,
        None => f64::INFINITY,
    };
    let n = gone.unwrap_or(nt);
    if n == 0 {
        return None;
    }
    let tt: Vec<f64> = (0..n).map(|i| t[i] + cand.turn).collect();
    Some(RacePath { direction, dist, pts, along, tt, reach_out, reach_gk, t_line, n })
}

/// Can the receiver get to point i in time (in the air: where it is low enough for him)?
#[inline]
fn receiver_ok(rp: &RacePath, receiver: &Player, me_ctrl: f64, me_face: Option<V2>, i: usize) -> bool {
    rp.low(receiver.position == Position::GK, i)
        && kinematics::reach_within(receiver.pos, receiver.velocity, receiver.speed, rp.pts[i], me_ctrl, me_face, rp.tt[i])
}

/// The receiver's two possible points (pass_race): the first he gets to, and the first at or past the pass point (he
/// takes it there unless an opponent can get to the path first, PASS_RACE_RECEIVER_POINT); the second is None when it
/// is the first or there is none. None: he gets to no point.
fn receiver_points(rp: &RacePath, receiver: &Player) -> Option<(usize, Option<usize>)> {
    let me_face = kinematics::face_of(receiver);
    let me_ctrl = control_radius(receiver);
    let n = rp.n;
    let ok = |i: usize| receiver_ok(rp, receiver, me_ctrl, me_face, i);
    let first = (0..n).find(|&i| ok(i))?;
    if !C::PASS_RACE_RECEIVER_POINT {
        return Some((first, None));
    }
    let i_t = (0..n).find(|&i| rp.along[i] >= rp.dist - 1e-6).unwrap_or(n - 1);
    // ok(i) for i >= first is the same question; the first true one at or past i_t
    let late = (i_t.max(first)..n).find(|&i| i == first || ok(i)).filter(|&l| l != first);
    Some((first, late))
}

pub fn pass_race(cand: &Candidate, cx: &Cx) -> RaceInfo {
    let _prof = crate::prof::scope("on_ball::pass_race");
    let passer = cx.player();
    let st = cx.st;
    let mut out = RaceInfo { p: 0.0, t_r: f64::INFINITY, spot: cand.target, dir: [0.0, 0.0], i_r: 0 };
    let rid = match cand.recipient_id {
        Some(r) => r,
        None => return out,
    };
    let receiver = match st.get_player(rid) {
        Some(r) => r,
        None => return out,
    };
    let origin = passer.pos;
    let rp = match race_path(cand, origin) {
        Some(rp) => rp,
        None => {
            // (Python sets dir before it gives up on an empty path; nothing reads it with p 0 and t_r inf)
            return out;
        }
    };
    let direction = rp.direction;
    out.dir = direction;
    let n = rp.n;
    let (pts, tt, t_line) = (&rp.pts, &rp.tt, rp.t_line);
    let low = |gk: bool, i: usize| rp.low(gk, i);
    // the receiver's reach of each point, asked only as far as needed: the first point he gets to, and (below) the
    // first at or past the pass point -- Python works out all of them and reads those two (speed, 2026-12-06)
    let _p_ok = crate::prof::scope("on_ball::pass_race.receiver");
    let (first, late_point) = match receiver_points(&rp, receiver) {
        Some(x) => x,
        None => return out,
    };
    let mut i_r = first;
    drop(_p_ok);
    let opponents = cx.opps();
    let faces = kinematics::faces_of(&opponents);
    let ctrls: Vec<f64> = opponents.iter().map(|o| control_radius(o)).collect();
    let gks: Vec<bool> = opponents.iter().map(|o| o.position == Position::GK).collect();
    let reaches = |j: usize, k: usize| -> bool {
        let o = opponents[j];
        low(gks[j], k) && kinematics::reach_within(o.pos, o.velocity, o.speed, pts[k], ctrls[j], faces.as_ref().map(|f| f[j]), tt[k])
    };
    if C::PASS_RACE_RECEIVER_POINT {
        // the receiver runs to the point it was played to (off_ball._timed_run) unless an opponent can get to the path
        // first (off_ball._comes_to_ball); late, he takes it wherever he catches it beyond
        if let Some(l) = late_point {
            let _p = crate::prof::scope("on_ball::pass_race.contested");
            let i_t = (0..n).find(|&i| rp.along[i] >= rp.dist - 1e-6).unwrap_or(n - 1);
            let contested = !opponents.is_empty() && (0..=i_t).any(|k| (0..opponents.len()).any(|j| reaches(j, k)));
            if !contested {
                i_r = l;
            }
        }
    }
    let t_r = tt[i_r];
    out.t_r = t_r;
    out.spot = pts[i_r];
    out.i_r = i_r;
    let mut p = 1.0 - C::PASS_RACE_BASE;
    if !opponents.is_empty() {
        let g = intercept_guess(cx);
        let spot = pts[i_r];
        let seg = sub(spot, origin);
        let seg_len = np_norm2(seg);
        let u = if seg_len > 1e-9 { divk(seg, seg_len) } else { direction };
        for (j, o) in opponents.iter().enumerate() {
            let f = faces.as_ref().map(|f| f[j]);
            let mut risk;
            if C::PASS_RACE_LATE {
                // his best lateness to the ball before the receiver has it (ticks; below 0: in time): np.min over the
                // path of nd[k] - t[k], exactly, racing only the points whose lower bound can still beat the best so
                // far, lowest first (speed, 2026-12-06: the race made a tick 5x dearer; kinematics::reach_min's rule)
                let _p = crate::prof::scope("on_ball::pass_race.late");
                let sure_in = -C::PASS_RACE_SHIFT - 37.5 * C::PASS_RACE_TAU;
                let sure_out = -C::PASS_RACE_SHIFT + 38.5 * C::PASS_RACE_TAU;
                let late = late_min(o, f, ctrls[j], &pts[..=i_r], &tt[..=i_r], |k| low(gks[j], k), sure_in, sure_out);
                drop(_p);
                risk = if late.is_finite() { g * race_sig((-late - C::PASS_RACE_SHIFT) / C::PASS_RACE_TAU) } else { 0.0 };
            } else {
                let first = match (0..n).find(|&k| reaches(j, k)) {
                    Some(k) => tt[k],
                    None => continue,
                };
                risk = g * race_sig((t_r - first - C::PASS_RACE_SHIFT) / C::PASS_RACE_TAU);
            }
            if C::PASS_RACE_BODY {
                // the old lane's two body rules (interception._finish_risk)
                let rel = sub(o.pos, origin);
                let along_j = dot2(rel, u);
                let gap_j = (rel[0] * u[1] - rel[1] * u[0]).abs();
                if cand.vz <= 0.0 && gap_j <= C::BLOCKING_BODY_RADIUS && C::BLOCKING_MIN_ALONG <= along_j && along_j <= seg_len {
                    risk = py_max(risk, C::BLOCKED_LANE_RISK);
                }
                let d_j = crt::c_hypot(rel[0], rel[1]);
                if 1e-9 < d_j && d_j <= C::PRESSER_BLOCK_RANGE
                    && (along_j / d_j >= P_PRESSER_BLOCK_COS || (along_j > 0.0 && gap_j <= C::BLOCK_RADIUS))
                {
                    risk = py_max(risk, C::BLOCKED_LANE_RISK);
                }
            }
            p *= 1.0 - risk;
        }
    }
    if t_line.is_finite() {
        p *= 1.0 - race_sig((t_r - t_line - C::PASS_RACE_SHIFT) / C::PASS_RACE_TAU);
    }
    out.p = p;
    out
}

/// min over k of (reach_ticks(o -> pts[k]) - t[k]) with inf where `low(k)` is false, as np.min gives it (NaN if any
/// is NaN), racing a point only while its lower bound minus t[k] is below the best so far, lowest bound first. A NaN
/// time needs a non-finite input, and then the bound is -inf, so that point is always raced. No t[k] is 0, so a
/// difference is never -0.0 and the order cannot pick another zero.
///
/// The answer only enters through risk = g * sig((-late - SHIFT) / TAU) and p *= 1 - risk, so beyond two points its
/// exact value cannot change a bit of p: at z >= 37.5, exp(-z) < 2^-53 and sig is exactly 1.0 (risk = g); at
/// z <= -38.5, risk < 2^-54 and 1 - risk is exactly 1.0 (as risk 0, which an infinite late gives). The search stops
/// at either (speed, 2026-12-06): `sure_in` / `sure_out` are those lateness limits.
fn late_min(o: &Player, face: Option<V2>, reach: f64, pts: &[V2], tt: &[f64], low: impl Fn(usize) -> bool,
            sure_in: f64, sure_out: f64) -> f64 {
    let t = kinematics::grip_table().expect("grip table not set");
    let mut order: Vec<(f64, usize)> = Vec::with_capacity(pts.len());
    for k in 0..pts.len() {
        if !low(k) {
            continue; // inf - t: never the minimum unless all are (then inf)
        }
        let b = kinematics::reach_lower_bound(t, pts[k][0] - o.pos[0], pts[k][1] - o.pos[1], o.velocity[0], o.velocity[1],
                                              o.speed, reach);
        let b = if b.is_nan() { f64::NEG_INFINITY } else { b - tt[k] };
        order.push((b, k));
    }
    let lowest = order.iter().fold(f64::INFINITY, |a, x| if x.0 < a { x.0 } else { a });
    if lowest >= sure_out {
        return f64::INFINITY; // at least sure_out late everywhere: 1 - risk is exactly 1.0, as with risk 0
    }
    let _ps = crate::prof::scope("on_ball::pass_race.late.sort");
    order.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    drop(_ps);
    let mut m = f64::INFINITY;
    for &(b, k) in &order {
        if b >= m {
            break; // every point left is at least m late
        }
        if m <= sure_in {
            break; // this early or earlier: sig is exactly 1.0 whatever the minimum is
        }
        let _p = crate::prof::scope("on_ball::pass_race.late.exact");
        let x = kinematics::reach_ticks(o.pos, o.velocity, o.speed, pts[k], reach, face) - tt[k];
        drop(_p);
        if x.is_nan() {
            return x;
        }
        if x < m {
            m = x;
        }
    }
    m
}

/// _arrival_pace(cand, passer, receiver, ticks): the pace a pass reaches him at, relative to his run
fn arrival_pace(cand: &Candidate, passer: &Player, receiver: &Player, ticks: f64) -> f64 {
    let offset = sub(cand.target, passer.pos);
    let dist = crt::c_hypot(offset[0], offset[1]);
    if dist < 1e-9 {
        return 0.0;
    }
    if cand.vz > 0.0 {
        return crt::c_hypot(control::relative_speed(mulk(divk(offset, dist), cand.speed), receiver.velocity), cand.vz);
    }
    let pace = py_max(0.0, cand.speed - cand.friction * py_max(0.0, ticks));
    control::relative_speed(mulk(divk(offset, dist), pace), receiver.velocity)
}

/// _worth_at_reception(cand, passer, state, opponents, attacking_goal_x): where and when the receiver has it, moved on
/// by how far it runs off his touch; his free time there; the better of the place and his chance from there; tastes.
pub fn worth_at_reception(cand: &mut Candidate, cx: &Cx, opponents: &[&Player], goal_x: f64) -> f64 {
    let _prof = crate::prof::scope("on_ball::worth_at_reception");
    let race = race_of(cand, cx);
    if !race.t_r.is_finite() {
        return 0.0;
    }
    // worked out already by race_bound at this point (the same call on the same numbers)
    if let Some(v) = cand.worth_cache.iter().flatten().find(|c| c.0 == race.i_r).map(|c| c.1) {
        return v;
    }
    worth_from(cand, cx, opponents, goal_x, race.spot, race.t_r, race.dir, false)
}

/// worth_at_reception's body: the receiver has it at `spot0` at tick `t_have0`, the ball going `dir`.
/// hi: an upper bound of it instead (race_bound's first level): the defenders' time to the spot is the nearest
/// one's (the earliest of them is at most any one's), and the through chance is through_chance_hi.
fn worth_from(cand: &Candidate, cx: &Cx, opponents: &[&Player], goal_x: f64, spot0: V2, t_have0: f64, dir: V2,
              hi: bool) -> f64 {
    let passer = cx.player();
    let m = cx.m;
    let receiver = cx.st.get_player(cand.recipient_id.expect("recipient")).expect("receiver");
    let mut spot = spot0;
    let mut t_have = t_have0;
    if control::physics_for(receiver.team_id) {
        let arr = arrival_pace(cand, passer, receiver, t_have - cand.turn);
        let j = control::roll_distance(control::jump_speed_g(arr, receiver, cand.vz > 0.0, mv!(m, JUDGE_TOUCH_JUMP), cx.st.aerial, 1.0));
        if j > C::CAPTURE_RADIUS {
            spot = add(spot, mulk(dir, j));
            t_have += j / py_max(control::dribble_top_speed(receiver), 1e-9);
        }
    }
    let spot = [py_min(py_max(spot[0], 0.0), C::PITCH_LENGTH), py_min(py_max(spot[1], 0.0), C::PITCH_WIDTH)];
    let mut free = 1.0;
    let _pf = crate::prof::scope("on_ball::worth_from.free");
    if !opponents.is_empty() {
        let t_def = if hi { reach_nearest(opponents, spot) } else { reach_many_min(opponents, spot, true) };
        let spare = py_max(0.0, t_def - t_have);
        let floor = mv!(m, CROSS_FREE_FLOOR);
        free = floor + (1.0 - floor) * (1.0 - crt::exp(-spare / mv!(m, CROSS_FREE_TAU)));
        if hi {
            // free is monotone in spare, and the exact spare lies in 0..=this one: at most the larger end (spare 0
            // gives the floor)
            free = py_max(free, floor);
        }
    }
    drop(_pf);
    let _pv = crate::prof::scope("on_ball::worth_from.place");
    let mut v = position_value(spot, goal_x) * free;
    drop(_pv);
    v = py_max(v, if hi { through_chance_hi(cand, cx, opponents, goal_x, spot, t_have) }
                  else { through_chance_at(cand, cx, opponents, goal_x, false, Some(spot), Some(t_have)) });
    v *= mv!(m, PASS_CONTINUATION_DISCOUNT);
    let _pg = crate::prof::scope("on_ball::worth_from.pen_gs");
    let pen = penetration_value(passer.pos, spot, opponents, goal_x, m);
    let gs = goalside_value(passer.pos, spot, opponents, goal_x, m);
    v *= pen;
    v *= gs;
    drop(_pg);
    if hi && !(pen >= 0.0 && gs >= 0.0) {
        return f64::INFINITY; // the bound needs factors that cannot turn it round: none here
    }
    v
}

/// What race_bound needs of a race pass, worked out once: its path and the receiver's two possible points
/// (receiver_points). None: the race gives up before the defenders (p 0, worth 0: the bound is the exact score).
pub struct RacePoints {
    rp: RacePath,
    first: usize,
    late: Option<usize>,
}

pub fn race_points(cand: &Candidate, cx: &Cx) -> Option<RacePoints> {
    let _p = crate::prof::scope("on_ball::race_points");
    let receiver = cand.recipient_id.and_then(|r| cx.st.get_player(r))?;
    let rp = race_path(cand, cx.player().pos)?;
    let (first, late) = receiver_points(&rp, receiver)?;
    Some(RacePoints { rp, first, late })
}

/// An upper bound of a race pass's race chance (race_bound's p alone, for commit::clearly_on).
pub fn race_p_hi(rpts: &Option<RacePoints>) -> f64 {
    let r = match rpts {
        Some(r) => r,
        None => return 0.0,
    };
    let mut p_hi = f64::NEG_INFINITY;
    for i in [Some(r.first), r.late].into_iter().flatten() {
        let mut p = 1.0 - C::PASS_RACE_BASE;
        if r.rp.t_line.is_finite() {
            p *= 1.0 - race_sig((r.rp.tt[i] - r.rp.t_line - C::PASS_RACE_SHIFT) / C::PASS_RACE_TAU);
        }
        p_hi = py_max(p_hi, p);
    }
    if p_hi.is_nan() { f64::INFINITY } else { p_hi }
}

/// Upper bounds (p, worth) of a race pass's race chance and worth_at_reception without racing the defenders, so
/// best_two_stage can leave out the race of a pass that cannot be the best (speed, 2026-12-06; no Python twin: it
/// changes no choice, and Python racing every pass is the check). The receiver has it at one of two points
/// (receiver_points). The chance is (1 - PASS_RACE_BASE) x the line's term at that point, times each defender's
/// 1 - risk in the race, every one at most 1 (rounding is monotone, so the product cannot pass the bound). The worth:
/// level 1 an upper bound at each point (worth_from's `hi`), level 2 exactly (kept for worth_at_reception).
pub fn race_bound(cand: &mut Candidate, cx: &Cx, rpts: &Option<RacePoints>, opponents: &[&Player], goal_x: f64,
                  level: u8) -> (f64, f64) {
    let _prof = crate::prof::scope(if level == 1 { "on_ball::race_bound.1" } else { "on_ball::race_bound.2" });
    if level == 2 {
        cand.worth_cache = [None, None];
    }
    let r = match rpts {
        Some(r) => r,
        None => return (0.0, 0.0),
    };
    let (mut p_hi, mut v_hi) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (slot, i) in [Some(r.first), r.late].into_iter().enumerate() {
        let i = match i {
            Some(i) => i,
            None => continue,
        };
        let t_r = r.rp.tt[i];
        let mut p = 1.0 - C::PASS_RACE_BASE;
        if r.rp.t_line.is_finite() {
            p *= 1.0 - race_sig((t_r - r.rp.t_line - C::PASS_RACE_SHIFT) / C::PASS_RACE_TAU);
        }
        let v = worth_from(cand, cx, opponents, goal_x, r.rp.pts[i], t_r, r.rp.direction, level == 1);
        if level == 2 {
            cand.worth_cache[slot] = Some((i, v));
        }
        p_hi = py_max(p_hi, p);
        v_hi = py_max(v_hi, v);
    }
    if v_hi.is_nan() || p_hi.is_nan() {
        return (f64::INFINITY, f64::INFINITY); // nothing to prune with
    }
    (p_hi, v_hi)
}

/// The time of the opponent nearest `point` to reach it (an upper bound of reach_many_min's earliest, which is at
/// most any one's; the same reach_ticks call, facing as reach_many_min gives it).
fn reach_nearest(opps: &[&Player], point: V2) -> f64 {
    let mut best: Option<usize> = None;
    let mut bd = f64::INFINITY;
    for (j, o) in opps.iter().enumerate() {
        let d = (o.pos[0] - point[0]).powi(2) + (o.pos[1] - point[1]).powi(2);
        if best.is_none() || d < bd {
            best = Some(j);
            bd = d;
        }
    }
    let j = match best {
        Some(j) => j,
        None => return f64::INFINITY,
    };
    let f = kinematics::faces_of(opps);
    let o = opps[j];
    kinematics::reach_ticks(o.pos, o.velocity, o.speed, point, control_radius(o), f.as_ref().map(|f| f[j]))
}

/// An upper bound of through_chance_at(cand, cx, opponents, goal_x, false, Some(spot0), Some(t_runner0)): the
/// defenders' time to each spot on his run is the nearest one's (reach_nearest: at least the earliest, so his spare
/// time at least the exact one); the shot (the keeper and the posts) exact. It stops where the exact loop is sure to
/// have stopped: spare surely below 0 (this spare is) with a chance surely above 0 before it (a spot with a shot and
/// a head above 0, the free floor above 0: the exact free is at least min(floor, 1)).
fn through_chance_hi(cand: &Candidate, cx: &Cx, opponents: &[&Player], goal_x: f64, spot0: V2, t_runner0: f64) -> f64 {
    let _prof = crate::prof::scope("on_ball::through_chance_hi");
    let rid = match cand.recipient_id {
        Some(r) => r,
        None => return 0.0,
    };
    let runner = cx.st.get_player(rid).expect("runner");
    let goal = [goal_x, C::PITCH_WIDTH / 2.0];
    let start = spot0;
    let to_goal = sub(goal, start);
    let dist = hyp(to_goal);
    let run = py_max(0.0, dist - mv!(cx.m, THROUGH_SHOT_FROM_M));
    let one_rule = cx.st.one_pass || candidates::pass_race_on(cx.st, runner.team_id);
    let free_tau = if one_rule { mv!(cx.m, CROSS_FREE_TAU) } else { mv!(cx.m, THROUGH_FREE_TAU) };
    let free_floor = if one_rule { mv!(cx.m, CROSS_FREE_FLOOR) } else { mv!(cx.m, THROUGH_FREE_FLOOR) };
    let react = mv!(cx.m, THROUGH_REACT_TICKS);
    let shares: &[f64] = if run > 0.0 { &[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0] } else { &[0.0] };
    let field: Vec<&Player> = opponents.iter().copied().filter(|o| o.position != Position::GK).collect();
    let keeper: Vec<&Player> = opponents.iter().copied().filter(|o| o.position == Position::GK).collect();
    let sigma = strike_sigma(runner, None);
    let mut best = 0.0;
    let mut sure_pos = false;
    for &k in shares {
        let spot = add(start, mulk(mulk(divk(to_goal, py_max(dist, 1e-9)), run), k));
        let t_runner = t_runner0 + (k * run) / py_max(C::PACE_SPRINT_FROM * runner.speed, 1e-9);
        let t_def = if !field.is_empty() { reach_nearest(&field, spot) } else { f64::INFINITY };
        let spare = (t_def + react) - t_runner;
        if spare < 0.0 && sure_pos {
            break;
        }
        let free = py_max(free_floor + (1.0 - free_floor) * (1.0 - crt::exp(-py_max(0.0, spare) / free_tau)), free_floor);
        let mut shot = 0.0;
        for y in [C::GOAL_TOP_Y + C::SHOT_AIM_INSIDE_M, C::GOAL_BOTTOM_Y - C::SHOT_AIM_INSIDE_M] {
            let aim = [goal_x, y];
            let o = SurvOpts { is_shot: true, ..Default::default() };
            shot = py_max(shot, route_survival(spot, aim, C::SHOT_SPEED, C::SHOT_FRICTION_COEFF, &keeper, &o) * inside_posts(spot, aim, sigma));
        }
        let head = shot_value(spot, goal_x) * mv!(cx.m, SHOT_DECISIVENESS);
        if head > 0.0 && shot > 0.0 && free_floor > 0.0 && free_tau > 0.0 {
            sure_pos = true;
        }
        best = py_max(best, head * shot * free);
    }
    best
}

/// _in_play_probability(cand, passer)
pub fn in_play_probability(cand: &Candidate, passer: &Player) -> f64 {
    let direction = sub(cand.target, passer.pos);
    let length = hyp(direction);
    if length < 1e-9 {
        return 1.0;
    }
    let unit = divk(direction, length);
    let carry = if cand.vz > 0.0 { f64::INFINITY } else { carry_distance_default(cand.speed, cand.friction) };
    let overrun = py_min(carry, length + C::BALL_OVERRUN_DIST);
    let end = add(passer.pos, mulk(unit, overrun));
    let margin = py_min(py_min(py_min(end[0], C::PITCH_LENGTH - end[0]), end[1]), C::PITCH_WIDTH - end[1]);
    if margin >= C::TOUCHLINE_MARGIN {
        return 1.0;
    }
    if margin <= 0.0 {
        return C::OUT_OF_PLAY_FLOOR;
    }
    C::OUT_OF_PLAY_FLOOR + (1.0 - C::OUT_OF_PLAY_FLOOR) * (margin / C::TOUCHLINE_MARGIN)
}

// ── the dribble ──────────────────────────────────────────────────────────────

/// _motion_gaps(opponents, point): each opponent's distance to `point` as his motion makes it.
pub fn motion_gaps(opponents: &[&Player], point: V2) -> Vec<f64> {
    if opponents.is_empty() {
        return Vec::new();
    }
    let foresight = kinematics::foresight(None, None);
    let f = kinematics::faces_if(opponents, foresight);
    opponents
        .iter()
        .enumerate()
        .map(|(j, o)| {
            let moving = kinematics::reach_ticks(o.pos, o.velocity, o.speed, point, 0.0, f.as_ref().map(|f| f[j]));
            let still = kinematics::reach_ticks(o.pos, [0.0, 0.0], o.speed, point, 0.0, None);
            let dist = hyp([o.pos[0] - point[0], o.pos[1] - point[1]]);
            dist * moving / crate::num::np_maximum(still, 1e-9)
        })
        .collect()
}

/// One opponent's motion gap to `point` (one element of `motion_gaps`; `face` as there).
#[inline]
fn motion_gap(o: &Player, face: Option<V2>, point: V2) -> f64 {
    let moving = kinematics::reach_ticks(o.pos, o.velocity, o.speed, point, 0.0, face);
    let still = kinematics::reach_ticks(o.pos, [0.0, 0.0], o.speed, point, 0.0, None);
    let dist = hyp([o.pos[0] - point[0], o.pos[1] - point[1]]);
    dist * moving / crate::num::np_maximum(still, 1e-9)
}

/// A lower bound of `motion_gap(o, face, point)`: dist x (a lower bound of his time moving) / (an upper bound of his
/// time from rest); -inf when there is none (a non-finite input or a bound below 0). Every step is monotone, so a man
/// whose bound reaches a radius has a gap that does too (speed, 2026-11-30).
#[inline]
fn motion_gap_lb(o: &Player, point: V2) -> f64 {
    let t = kinematics::grip_table().expect("grip table not set");
    let (ox, oy) = (point[0] - o.pos[0], point[1] - o.pos[1]);
    let lb = kinematics::reach_lower_bound(t, ox, oy, o.velocity[0], o.velocity[1], o.speed, 0.0);
    let ub = kinematics::still_reach_upper(t, ox, oy, o.speed);
    if !(lb >= 0.0 && ub.is_finite()) {
        return f64::NEG_INFINITY;
    }
    let dist = hyp([o.pos[0] - point[0], o.pos[1] - point[1]]);
    dist * lb / crate::num::np_maximum(ub, 1e-9)
}

/// _dribble_room(cand, player, opponents)
pub fn dribble_room(cand: &Candidate, player: &Player, opponents: &[&Player]) -> f64 {
    let _prof = crate::prof::scope("on_ball::dribble_room");
    let direction = sub(cand.target, player.pos);
    let length = hyp(direction);
    if length < 1e-9 {
        return 1.0;
    }
    let unit = divk(direction, length);
    let mut room = 1.0;
    for reach in [1.0, C::DRIBBLE_LOOKAHEAD_FACTOR] {
        let probe = add(player.pos, mulk(unit, length * reach));
        let nearest = if PACE && K::MOTION_GAPS {
            // np.min of the motion gaps, capped at the radius right after: a man whose gap is surely >= the radius
            // cannot change the room, so only the others are raced (no gap is NaN unless an input is non-finite, and
            // then its bound is -inf and it is raced; with nobody raced the min is >= the radius: room 1, as before)
            if opponents.is_empty() {
                C::DRIBBLE_ROOM_RADIUS
            } else {
                let f = kinematics::faces_if(opponents, kinematics::foresight(None, None));
                let mut m = f64::INFINITY;
                for (j, o) in opponents.iter().enumerate() {
                    if motion_gap_lb(o, probe) >= C::DRIBBLE_ROOM_RADIUS {
                        continue;
                    }
                    let g = motion_gap(o, f.as_ref().map(|f| f[j]), probe);
                    if g.is_nan() {
                        m = g;
                        break;
                    }
                    if g < m {
                        m = g;
                    }
                }
                m
            }
        } else {
            let mut best = C::DRIBBLE_ROOM_RADIUS;
            let mut first = true;
            for o in opponents {
                let d = distance(probe, o.pos);
                if first || d < best {
                    best = d;
                    first = false;
                }
            }
            best
        };
        room = py_min(room, py_min(1.0, nearest / C::DRIBBLE_ROOM_RADIUS));
    }
    py_max(C::DRIBBLE_ROOM_FLOOR, room)
}

/// _dribble_contest(cand, player, opponents)
pub fn dribble_contest(cand: &Candidate, cx: &Cx, opponents: &[&Player]) -> f64 {
    let _prof = crate::prof::scope("on_ball::dribble_contest");
    let player = cx.player();
    let mut challengers = 0.0;
    let outfield: Vec<&Player> = opponents.iter().copied().filter(|o| o.position != Position::GK).collect();
    let motion = PACE && K::MOTION_GAPS;
    let faces = if motion { kinematics::faces_if(&outfield, kinematics::foresight(None, None)) } else { None };
    for (i, opp) in outfield.iter().enumerate() {
        // a man whose motion gap is surely >= the radius adds nothing: not raced (speed, 2026-11-30)
        if motion && motion_gap_lb(opp, cand.target) >= C::DRIBBLE_CONTEST_RADIUS {
            continue;
        }
        let gap = if motion { motion_gap(opp, faces.as_ref().map(|f| f[i]), cand.target) } else { distance(opp.pos, cand.target) };
        if gap < C::DRIBBLE_CONTEST_RADIUS {
            challengers += 1.0 - gap / C::DRIBBLE_CONTEST_RADIUS;
        }
    }
    let _ = player;
    py_max(C::DRIBBLE_CONTEST_FLOOR, 1.0 / (1.0 + mv!(cx.m, DRIBBLE_CONTEST_WEIGHT) * challengers))
}

/// _angle_gain(cand, player, state, opponents)
pub fn angle_gain(cand: &Candidate, cx: &Cx, opponents: &[&Player]) -> f64 {
    let _prof = crate::prof::scope("on_ball::angle_gain");
    let player = cx.player();
    let mates: Vec<&Player> = candidates::teammates_of(cx.st, cx.pi)
        .into_iter()
        .map(|i| &cx.st.players[i])
        .filter(|m| m.position != Position::GK && distance(m.pos, player.pos) >= C::MIN_PASS_DIST)
        .collect();
    if mates.is_empty() {
        return 1.0;
    }
    let pts: Vec<V2> = mates.iter().map(|m| m.pos).collect();
    let best_lane = |origin: V2| -> f64 {
        let gaps: Vec<f64> = pts.iter().map(|p| hyp([p[0] - origin[0], p[1] - origin[1]])).collect();
        let paces = nominal_pass_speeds(C::BALL_FRICTION_COEFF, &gaps);
        np_max_all(&route_survival_many(origin, &pts, &paces, C::BALL_FRICTION_COEFF, opponents, None, LANE_READ))
    };
    let here = match cx.here.get() {
        Some(h) => h,
        None => {
            let h = best_lane(player.pos);
            cx.here.set(Some(h));
            h
        }
    };
    if here >= C::ANGLE_GAIN_NEED_BELOW {
        return 1.0;
    }
    let there = best_lane(cand.target);
    let gain = py_max(0.0, there - here);
    py_min(C::ANGLE_GAIN_MAX, 1.0 + mv!(cx.m, ANGLE_GAIN_WEIGHT) * gain)
}

/// pace.wait_gain(player, state, opponents) as it reads `tempo_bias` under the commit override.
fn wait_gain(cx: &Cx) -> f64 {
    let player = cx.player();
    let goal_x = cx.goal_x();
    let stay = position_value(player.pos, goal_x) * mv!(cx.m, PASS_CONTINUATION_DISCOUNT) * mv!(cx.m, DRIBBLE_CONTINUATION_DISCOUNT);
    let discount = py_pow(mv!(cx.m, PACE_WAIT_DISCOUNT), cx.tempo());
    py_max(1.0, discount * crate::pace::wait_value(cx.st, cx.pi, &opp_ids(cx), cx.m) / py_max(stay, 1e-9))
}

// ── through balls ────────────────────────────────────────────────────────────

/// _last_line(player, state): how far up the pitch the deepest outfield opponent stands.
pub fn last_line(cx: &Cx) -> f64 {
    let direction = cx.team().direction;
    let mut best: Option<f64> = None;
    for o in cx.opps() {
        if o.position == Position::GK {
            continue;
        }
        let v = if direction == 1 { o.pos[0] } else { C::PITCH_LENGTH - o.pos[0] };
        best = Some(match best {
            Some(b) if !(v > b) => b,
            _ => v,
        });
    }
    best.expect("an outfield opponent")
}

/// _through_ball(cand, player, state, last)
pub fn through_ball(cand: &Candidate, cx: &Cx, last: Option<f64>) -> bool {
    let _prof = crate::prof::scope("on_ball::through_ball");
    if !(K::RUNWAY_LANE && cand.is_runway && !cand.is_cross) {
        return false;
    }
    let direction = cx.team().direction;
    let up = if direction == 1 { cand.target[0] } else { C::PITCH_LENGTH - cand.target[0] };
    up > last.unwrap_or_else(|| last_line(cx)) + mv!(cx.m, THROUGH_BEYOND_M)
}

/// _lane_end(cand, player, state, last)
pub fn lane_end(cand: &Candidate, cx: &Cx, last: Option<f64>) -> V2 {
    if through_ball(cand, cx, last) {
        let p = cx.player().pos;
        return add(p, mulk(sub(cand.target, p), mv!(cx.m, THROUGH_LANE_FRACTION)));
    }
    cand.target
}

/// _ground_lane_end(cand, player, state, last)
pub fn ground_lane_end(cand: &Candidate, cx: &Cx, last: Option<f64>) -> V2 {
    if cand.is_cross {
        let p = cx.player().pos;
        return add(p, mulk(sub(cand.target, p), C::RECEPTION_FROM_FRACTION));
    }
    lane_end(cand, cx, last)
}

/// _ground_lane(cand, player, state)
pub fn ground_lane(cand: &mut Candidate, cx: &Cx) -> f64 {
    if cand.ground_lane.is_none() {
        let end = ground_lane_end(cand, cx, None);
        let o = SurvOpts { delay_ticks: cand.turn, read: LANE_READ, ..Default::default() };
        cand.ground_lane = Some(route_survival(cx.player().pos, end, C::PASS_SPEED_MAX, C::BALL_FRICTION_COEFF, &cx.opps(), &o));
    }
    cand.ground_lane.unwrap()
}

/// _reads(cand): does the passer read the defenders on this option's lane?
pub fn reads(cand: &Candidate) -> bool {
    LANE_READ && cand.kind == Kind::Pass && cand.vz == 0.0 && !cand.is_cross && !cand.is_clearance
}

/// _batch_lanes(candidates, player, state)
pub fn batch_lanes(cs: &mut [Candidate], cx: &Cx) {
    let group: Vec<usize> = (0..cs.len())
        .filter(|&i| cs[i].kind == Kind::Pass && cs[i].vz == 0.0 && !cs[i].is_cross && !cs[i].is_clearance)
        .collect();
    if group.is_empty() {
        return;
    }
    let friction = cs[group[0]].friction;
    if group.iter().any(|&i| cs[i].friction != friction) {
        return;
    }
    let last = last_line(cx);
    let targets: Vec<V2> = group.iter().map(|&i| lane_end(&cs[i], cx, Some(last))).collect();
    let speeds: Vec<f64> = group.iter().map(|&i| cs[i].speed).collect();
    let delays: Vec<f64> = group.iter().map(|&i| cs[i].turn).collect();
    let lanes = route_survival_many(cx.player().pos, &targets, &speeds, friction, &cx.opps(), Some(&delays), LANE_READ);
    for (k, &i) in group.iter().enumerate() {
        cs[i].lane = Some(lanes[k]);
    }
}

/// _batch_ground_lanes(candidates, player, state)
pub fn batch_ground_lanes(cs: &mut [Candidate], cx: &Cx) {
    if !K::LOFTED_BLOCKED || lofted_bias(cx.player(), cx.team()) == 1.0 {
        return;
    }
    let group: Vec<usize> = (0..cs.len()).filter(|&i| cs[i].kind == Kind::Pass && cs[i].vz > 0.0 && !cs[i].is_clearance).collect();
    if group.is_empty() {
        return;
    }
    let last = last_line(cx);
    let targets: Vec<V2> = group.iter().map(|&i| ground_lane_end(&cs[i], cx, Some(last))).collect();
    let speeds = vec![C::PASS_SPEED_MAX; group.len()];
    let delays: Vec<f64> = group.iter().map(|&i| cs[i].turn).collect();
    let lanes = route_survival_many(cx.player().pos, &targets, &speeds, C::BALL_FRICTION_COEFF, &cx.opps(), Some(&delays), LANE_READ);
    for (k, &i) in group.iter().enumerate() {
        cs[i].ground_lane = Some(lanes[k]);
    }
}

/// np.array of the opponents' (pos, velocity, speed, control radius) the way reach_ticks is asked about them
fn reach_many_min(opps: &[&Player], point: V2, facing: bool) -> f64 {
    let f = if facing { kinematics::faces_of(opps) } else { None };
    let v: Vec<f64> = opps
        .iter()
        .enumerate()
        .map(|(j, o)| kinematics::reach_ticks(o.pos, o.velocity, o.speed, point, control_radius(o), f.as_ref().map(|f| f[j])))
        .collect();
    np_min_all(&v)
}

/// _through_chance(cand, state, opponents, attacking_goal_x, xg)
pub fn through_chance(cand: &Candidate, cx: &Cx, opponents: &[&Player], goal_x: f64, xg: bool) -> f64 {
    through_chance_at(cand, cx, opponents, goal_x, xg, None, None)
}

/// _through_chance(..., spot, t_runner0): from where and when he has the ball, if given (the new pass decision's
/// worth_at_reception), else the target and his run to it
pub fn through_chance_at(cand: &Candidate, cx: &Cx, opponents: &[&Player], goal_x: f64, xg: bool, spot0: Option<V2>,
                         t_runner0: Option<f64>) -> f64 {
    let _prof = crate::prof::scope("on_ball::through_chance");
    let rid = match cand.recipient_id {
        Some(r) => r,
        None => return 0.0,
    };
    let runner = cx.st.get_player(rid).expect("runner");
    let goal = [goal_x, C::PITCH_WIDTH / 2.0];
    let start = spot0.unwrap_or(cand.target);
    let to_goal = sub(goal, start);
    let dist = hyp(to_goal);
    let run = py_max(0.0, dist - mv!(cx.m, THROUGH_SHOT_FROM_M));
    // one pass formula (and the new pass decision): one rule for how free the man on the end is, a pass's or a cross's
    let one_rule = cx.st.one_pass || candidates::pass_race_on(cx.st, runner.team_id);
    let free_tau = if one_rule { mv!(cx.m, CROSS_FREE_TAU) } else { mv!(cx.m, THROUGH_FREE_TAU) };
    let free_floor = if one_rule { mv!(cx.m, CROSS_FREE_FLOOR) } else { mv!(cx.m, THROUGH_FREE_FLOOR) };
    let react = mv!(cx.m, THROUGH_REACT_TICKS);
    let shares: Vec<f64> = if run > 0.0 { vec![0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0] } else { vec![0.0] };
    let spots: Vec<V2> = shares.iter().map(|&k| add(start, mulk(mulk(divk(to_goal, py_max(dist, 1e-9)), run), k))).collect();
    let t0 = match t_runner0 {
        Some(t) => t,
        None => kinematics::reach_ticks(runner.pos, runner.velocity, runner.speed, cand.target, control_radius(runner),
                                        kinematics::face_of(runner)),
    };
    let t_runner: Vec<f64> = shares.iter().map(|&k| t0 + (k * run) / py_max(C::PACE_SPRINT_FROM * runner.speed, 1e-9)).collect();
    let field: Vec<&Player> = opponents.iter().copied().filter(|o| o.position != Position::GK).collect();
    let keeper: Vec<&Player> = opponents.iter().copied().filter(|o| o.position == Position::GK).collect();
    // the defenders' time to each spot, asked only when the loop gets there (it often stops early; Python works out
    // all four first): the same numbers (speed, 2026-12-06)
    let t_def = |k: usize| if !field.is_empty() { reach_many_min(&field, spots[k], true) } else { f64::INFINITY };
    let sigma = strike_sigma(runner, None);
    let mut best = 0.0;
    for k in 0..spots.len() {
        let spot = spots[k];
        let spare = (t_def(k) + react) - t_runner[k];
        if spare < 0.0 && best > 0.0 {
            break;
        }
        let free = free_floor + (1.0 - free_floor) * (1.0 - crt::exp(-py_max(0.0, spare) / free_tau));
        let mut shot = 0.0;
        for y in [C::GOAL_TOP_Y + C::SHOT_AIM_INSIDE_M, C::GOAL_BOTTOM_Y - C::SHOT_AIM_INSIDE_M] {
            let aim = [goal_x, y];
            let o = SurvOpts { is_shot: true, ..Default::default() };
            shot = py_max(shot, route_survival(spot, aim, C::SHOT_SPEED, C::SHOT_FRICTION_COEFF, &keeper, &o) * inside_posts(spot, aim, sigma));
        }
        let head = if xg { 1.0 } else { shot_value(spot, goal_x) * mv!(cx.m, SHOT_DECISIVENESS) };
        best = py_max(best, head * shot * free);
    }
    best
}

/// _cross_setup(cand, player, state, opponents, attacking_goal_x)
pub fn cross_setup(cand: &Candidate, cx: &Cx, opponents: &[&Player], goal_x: f64) -> f64 {
    let _prof = crate::prof::scope("on_ball::cross_setup");
    let rid = match cand.recipient_id {
        Some(r) => r,
        None => return 0.0,
    };
    let d = cx.team().direction;
    let up = if d == 1 { cand.target[0] } else { C::PITCH_LENGTH - cand.target[0] };
    if up < C::PITCH_LENGTH - C::CROSS_GROUND_DEPTH_M || (cand.target[1] - C::PITCH_WIDTH / 2.0).abs() < C::CROSS_WIDE {
        return 0.0;
    }
    let runner = cx.st.get_player(rid).expect("runner");
    let mine = kinematics::reach_ticks(runner.pos, runner.velocity, runner.speed, cand.target, control_radius(runner),
                                       kinematics::face_of(runner));
    let field: Vec<&Player> = opponents.iter().copied().filter(|o| o.position != Position::GK).collect();
    let theirs = if !field.is_empty() { reach_many_min(&field, cand.target, true) } else { f64::INFINITY };
    let free = C::CROSS_FREE_FLOOR + (1.0 - C::CROSS_FREE_FLOOR) * (1.0 - crt::exp(-py_max(0.0, theirs - mine) / C::CROSS_FREE_TAU));
    let spot = [goal_x - d as f64 * C::CROSS_SETUP_SPOT_M, C::PITCH_WIDTH / 2.0];
    free * position_value(spot, goal_x)
}

// ── crosses ──────────────────────────────────────────────────────────────────

/// _cross_strike(cand, passer, state, goal)
pub fn cross_strike(cand: &Candidate, cx: &Cx, goal: V2) -> f64 {
    let _prof = crate::prof::scope("on_ball::cross_strike");
    let passer = cx.player();
    if !KT::STRIKE_DIRECTION {
        return 1.0;
    }
    let rid = match cand.recipient_id {
        Some(r) => r,
        None => return 1.0,
    };
    let receiver = cx.st.get_player(rid).expect("receiver");
    let way = sub(cand.target, passer.pos);
    let dist = hyp(way);
    if dist < 1e-9 {
        return 1.0;
    }
    let pace = if cand.vz > 0.0 {
        air_pace(cand.speed, air_ticks(cand.speed, dist))
    } else {
        py_max(0.0, cand.speed - cand.friction * travel_ticks(cand.speed, cand.friction, dist))
    };
    let mut q = control::planned_first_time_quality(receiver, mulk(divk(way, dist), pace), Some(sub(goal, cand.target)), cand.vz > 0.0,
                                                    mv!(cx.m, CROSS_JUDGE_PACE), mv!(cx.m, CROSS_JUDGE_BLIND));
    if cx.st.aerial && cand.vz > 0.0 {
        q *= header_worth(cand, receiver, mulk(divk(way, dist), pace), goal, &cx.opps());
    }
    q
}

/// _header_worth(cand, receiver, incoming, goal, opponents): a lofted cross's finish as a header (GameState.aerial)
fn header_worth(cand: &Candidate, receiver: &Player, incoming: V2, goal: V2, opponents: &[&Player]) -> f64 {
    let o = SurvOpts { is_shot: true, ..Default::default() };
    let full = route_survival(cand.target, goal, C::SHOT_SPEED, C::SHOT_FRICTION_COEFF, opponents, &o);
    if full <= 1e-9 {
        return 0.0;
    }
    let pace = control::planned_header_pace(incoming, receiver.velocity, sub(goal, cand.target));
    py_min(1.0, route_survival(cand.target, goal, pace, C::SHOT_FRICTION_COEFF, opponents, &o) / full)
}

/// _finisher_freedom(cand, state, opponents)
pub fn finisher_freedom(cand: &Candidate, cx: &Cx, opponents: &[&Player]) -> f64 {
    let _prof = crate::prof::scope("on_ball::finisher_freedom");
    let rid = match cand.recipient_id {
        Some(r) if !opponents.is_empty() => r,
        _ => return 1.0,
    };
    let receiver = cx.st.get_player(rid).expect("receiver");
    let t_recv = kinematics::reach_ticks(receiver.pos, receiver.velocity, receiver.speed, cand.target, control_radius(receiver),
                                         kinematics::face_of(receiver));
    let t_def = reach_many_min(opponents, cand.target, true);
    let spare = py_max(0.0, t_def - t_recv);
    let floor = mv!(cx.m, CROSS_FREE_FLOOR);
    let tau = mv!(cx.m, CROSS_FREE_TAU);
    floor + (1.0 - floor) * (1.0 - crt::exp(-spare / tau))
}

/// temporary copy of off_ball.box_spot_weight: replace at merge
pub fn box_spot_weight(point: V2, team: &Team, ball_y: f64, m: &Mind) -> f64 {
    if mv!(m, BOX_NEAR_POST) == 1.0 && mv!(m, BOX_FAR_POST) == 1.0 && mv!(m, BOX_CUT_BACK) == 1.0 {
        return 1.0;
    }
    let side = if ball_y >= C::GOAL_CENTER_Y { 1.0 } else { -1.0 };
    let (mut best, mut weight) = (C::BOX_ROLE_RADIUS, 1.0);
    for (_, depth, across, belief) in box_slots(m) {
        let x = if team.direction == 1 { depth } else { C::PITCH_LENGTH - depth };
        let gap = py_hypot(point[0] - x, point[1] - (C::GOAL_CENTER_Y + side * across));
        if gap <= best {
            best = gap;
            weight = belief;
        }
    }
    weight
}

/// _cross_taste(cand, player, team)
pub fn cross_taste(cand: &Candidate, cx: &Cx) -> f64 {
    let m = cx.m;
    let player = cx.player();
    let team = cx.team();
    let mut f = 1.0;
    if cand.vz > 0.0 {
        if mv!(m, CROSS_FLOAT_WORTH) != 1.0 {
            let angle = degrees(crt::atan2(cand.vz, py_max(cand.speed, 1e-9)));
            let t = (angle - mv!(m, CROSS_WHIP_DEG)) / py_max(mv!(m, CROSS_FLOAT_DEG) - mv!(m, CROSS_WHIP_DEG), 1e-9);
            f *= py_pow(mv!(m, CROSS_FLOAT_WORTH), py_min(1.0, py_max(0.0, t)));
        }
    } else {
        f *= mv!(m, CROSS_LOW_WORTH);
    }
    if mv!(m, CROSS_BYLINE_PULL) != 0.0 {
        let up = if team.direction == 1 { player.pos[0] } else { C::PITCH_LENGTH - player.pos[0] };
        let t = (up - mv!(m, CROSS_FROM)) / py_max(C::PITCH_LENGTH - mv!(m, CROSS_FROM), 1e-9);
        f *= py_max(0.1, 1.0 + mv!(m, CROSS_BYLINE_PULL) * py_min(1.0, py_max(0.0, t)));
    }
    f * box_spot_weight(cand.target, team, player.pos[1], m)
}

// ── utility ──────────────────────────────────────────────────────────────────

/// _turnover_cost(cand, player, team, p)
pub fn turnover_cost(cand: &Candidate, cx: &Cx, p: f64) -> f64 {
    let _prof = crate::prof::scope("on_ball::turnover_cost");
    let player = cx.player();
    let team = cx.team();
    let extra = possession_bias(player, team) - 1.0;
    if extra <= 0.0 {
        return 0.0;
    }
    let own_goal_x = if team.direction == 1 { 0.0 } else { C::PITCH_LENGTH };
    let lost_at = if cand.kind == Kind::Shot { player.pos } else { cand.target };
    let danger = threat(lost_at, own_goal_x);
    (1.0 - p) * extra * (C::POSSESSION_LOSS_BASE + C::POSSESSION_LOSS_THREAT * danger)
}

/// _set_utility(cand, player, team, risky)
pub fn set_utility(cand: &mut Candidate, cx: &Cx, risky: bool) {
    let _prof = crate::prof::scope("on_ball::set_utility");
    let player = cx.player();
    let team = cx.team();
    // judgement.seen, with the arena's lenses for a player who has one (none in the league: plain `seen`)
    let (mut p, v) = crate::judgement::seen_lens(
        &Judged { p: cand.p, v: cand.v, kind: cand.kind.name(), recipient_id: cand.recipient_id, target: cand.target, vz: cand.vz,
                  is_cross: cand.is_cross },
        &crate::judgement::KindFacts { pace: cand.pace, is_clearance: cand.is_clearance, speed: cand.speed, is_runway: cand.is_runway },
        player.player_id,
        player.pos,
        player.intelligence,
        cx.st.tick,
        cx.st.lenses.get(&player.player_id),
    );
    let p_seen = p;
    if risky && (cand.kind == Kind::Pass || cand.kind == Kind::Dribble) && p > 0.0 {
        let risk = risk_bias(player, team);
        if risk != 1.0 {
            p = py_pow(p, 1.0 / risk);
        }
    }
    cand.utility = p * v * cand.context;
    let cost = if matches!(cand.kind, Kind::Pass | Kind::Dribble | Kind::Shot) { turnover_cost(cand, cx, p_seen) } else { 0.0 };
    let cost = cost + (1.0 - p_seen) * cand.learn_cost;
    cand.utility -= cost;
    cand.plain = if cand.flavour == 1.0 {
        cand.utility
    } else {
        p * v * (cand.context / cand.flavour) - cost + 0.0 // (+ v_fail if net: the value map is off)
    };
    if crate::judgement::log_open() {
        crate::judgement::log_push(format!("U:{}", cand.kind.name()), cand.target, cand.utility, cand.plain, p_seen, v);
    }
}

/// score_candidate(cand, player, state): fill in p / v / context / utility for one option.
pub fn score_candidate(cand: &mut Candidate, cx: &Cx) {
    let _prof = crate::prof::scope("on_ball::score_candidate");
    let player = cx.player();
    let team = cx.team();
    let st = cx.st;
    let m = cx.m;
    let attacking_goal_x = cx.goal_x();
    let opponents = cx.opps();

    if cand.kind == Kind::Hold {
        let mut parts: Vec<f64> = Vec::new();
        for o in &opponents {
            if distance(player.pos, o.pos) <= C::HOLD_CONTEST_RADIUS {
                parts.push(o.strength / py_max(player.strength, 1e-9));
            }
        }
        let contest = py_sum(&parts);
        cand.p = 1.0 / (1.0 + C::HOLD_LOSS_PER_PRESSER * contest);
        cand.p *= crt::exp(-(player.hold_ticks as f64) / C::HOLD_PATIENCE_TICKS as f64);
        cand.v = position_value(player.pos, attacking_goal_x) * C::HOLD_VALUE_DISCOUNT;
    } else if race_pass(cand, cx) {
        // the new pass decision (GameState.pass_race): no lane -- the one race below is the whole contest
        cand.p = 1.0;
    } else if cand.is_cross {
        let end = add(player.pos, mulk(sub(cand.target, player.pos), C::RECEPTION_FROM_FRACTION));
        if cand.vz > 0.0 {
            cand.p = lofted_survival(player.pos, cand.target, cand.speed, cand.vz, &opponents, &[], C::RECEPTION_FROM_FRACTION, cand.turn);
        } else {
            let o = SurvOpts { delay_ticks: cand.turn, ..Default::default() };
            cand.p = route_survival(player.pos, end, cand.speed, cand.friction, &opponents, &o);
        }
    } else if cand.kind == Kind::Shot && cand.vz > 0.0 {
        cand.p = lofted_shot_survival(player.pos, cand.target, cand.speed, cand.vz, &opponents, cand.curl, cand.turn,
                                      if LANE_READ { Some(C::READ_KEEPER_LOFTED) } else { None });
    } else if cand.vz > 0.0 {
        cand.p = lofted_survival(player.pos, cand.target, cand.speed, cand.vz, &opponents, &[], 1.0, cand.turn);
    } else if let Some(l) = cand.lane {
        cand.p = l;
    } else {
        let end = lane_end(cand, cx, None);
        let o = SurvOpts {
            exclude_ids: &[],
            is_shot: cand.kind == Kind::Shot,
            delay_ticks: cand.turn,
            struck: cand.kind != Kind::Dribble,
            read: reads(cand),
            keeper_shift: if LANE_READ && cand.kind == Kind::Shot { Some(C::READ_KEEPER_GROUND) } else { None },
        };
        cand.p = route_survival(player.pos, end, cand.speed, cand.friction, &opponents, &o);
    }
    if cand.kind != Kind::Hold {
        if cand.kind == Kind::Pass {
            let reception = match cand.reception {
                Some(r) => r,
                None => {
                    if race_pass(cand, cx) {
                        race_of(cand, cx).p
                    } else {
                        reception_probability(cand, cx)
                    }
                }
            };
            if LANE_READ && cand.is_cross && cand.vz > 0.0 {
                cand.p = shift_logit(reception, C::READ_CROSS_A, C::READ_CROSS_B);
            } else {
                cand.p *= reception;
                cand.p *= receivable_pace(cand, cx);
            }
        }
        if cand.kind == Kind::Dribble {
            cand.p *= dribble_contest(cand, cx, &opponents);
            if let Some(r) = cand.race {
                cand.p *= r;
            }
        }
        if (cand.kind == Kind::Pass || cand.kind == Kind::Dribble) && !race_pass(cand, cx) {
            // (the new pass decision's race has the line in it already)
            cand.p *= in_play_probability(cand, player);
        }
        if cand.kind == Kind::Pass && !cand.is_cross {
            // mind: pass_react (2026-12-02 evening): how much later than the ball he expects a defender to react
            let react = mv!(m, PASS_REACT_TICKS);
            if react != 0.0 {
                cand.p = shift_logit(cand.p, react / C::RISK_TAU, 1.0);
            }
        }
        if cand.kind == Kind::Pass && cand.is_runway && !cand.is_cross {
            let shift = mv!(m, THROUGH_READ_SHIFT);
            if shift != 0.0 && through_ball(cand, cx, None) {
                cand.p = shift_logit(cand.p, shift, 1.0);
            }
            let loft = mv!(m, THROUGH_LOFT_READ_SHIFT);
            if loft != 0.0 && cand.vz > 0.0 && through_ball(cand, cx, None) {
                cand.p = shift_logit(cand.p, loft, 1.0);
            }
        }
        if cand.kind == Kind::Dribble && LANE_READ {
            cand.p = shift_logit(cand.p, C::READ_DRIBBLE_A, C::READ_DRIBBLE_B);
        }
        if cand.kind == Kind::Shot {
            cand.v = shot_value(player.pos, attacking_goal_x) * mv!(m, SHOT_DECISIVENESS);
            if cand.vz > 0.0 {
                cand.v = on_frame_g(cand, player, cx.st.aerial) * C::LOFT_SHOT_VALUE * mv!(m, SHOT_DECISIVENESS);
            } else if KC::SHOT_AIM {
                cand.p *= on_target_g(cand, player, cx.st.aerial);
            }
        } else if cand.is_cross {
            let goal = [attacking_goal_x, C::PITCH_WIDTH / 2.0];
            // (grip and CROSS_REASONING are on)
            cand.v = position_value(cand.target, attacking_goal_x)
                * mv!(m, PASS_CONTINUATION_DISCOUNT)
                * finisher_freedom(cand, cx, &opponents)
                * cross_strike(cand, cx, goal);
            if LANE_READ && cand.vz > 0.0 {
                cand.v *= C::READ_CROSS_VALUE;
            }
            cand.v *= cross_taste(cand, cx);
        } else if race_pass(cand, cx) {
            // the new pass decision (GameState.pass_race): worth where and when he has it (best_two_stage's bound: an
            // upper bound of it, race_bound)
            cand.v = match cand.worth_bound {
                Some(b) => b,
                None => worth_at_reception(cand, cx, &opponents, attacking_goal_x),
            };
        } else {
            cand.v = position_value(cand.target, attacking_goal_x);
            if cx.st.one_pass && cand.kind == Kind::Pass && cand.recipient_id.is_some() && !cand.is_clearance {
                // one pass formula (GameState.one_pass, on_ball.py): the better of the place and the receiver's chance
                cand.v = py_max(cand.v, through_chance(cand, cx, &opponents, attacking_goal_x, false));
            }
            cand.v *= mv!(m, PASS_CONTINUATION_DISCOUNT);
            cand.v *= penetration_value(player.pos, cand.target, &opponents, attacking_goal_x, m);
            cand.v *= goalside_value(player.pos, cand.target, &opponents, attacking_goal_x, m);
            if cand.kind == Kind::Dribble {
                cand.v *= angle_gain(cand, cx, &opponents);
                cand.v *= clear_path(cx, &opponents);
                cand.v *= dribble_room(cand, player, &opponents);
                cand.v *= mv!(m, DRIBBLE_CONTINUATION_DISCOUNT);
                if cand.late > 0.0 {
                    cand.v *= py_pow(
                        py_pow(mv!(m, PACE_WAIT_DISCOUNT), cx.tempo()),
                        cand.late / C::PACE_WAIT_TICKS as f64 * mv!(m, TOUCH_LATE_WEIGHT),
                    );
                }
                // (pace.READY is off)
                if cand.pace == Some("walk") {
                    cand.v *= wait_gain(cx);
                }
            } else if K::THROUGH_CHANCE && !cx.st.one_pass && through_ball(cand, cx, None) {
                cand.learn_through = true;
                let as_a_pass = cand.v;
                cand.v = mv!(m, PASS_CONTINUATION_DISCOUNT)
                    * py_max(position_value(cand.target, attacking_goal_x), through_chance(cand, cx, &opponents, attacking_goal_x, false));
                if mv!(m, THROUGH_BEHIND_SHARE) > 0.0 {
                    cand.v = py_max(cand.v, mv!(m, THROUGH_BEHIND_SHARE) * as_a_pass);
                }
                let taste = if cand.clip { mv!(m, THROUGH_CLIP_TASTE) } else if cand.vz > 0.0 { mv!(m, THROUGH_LOFT_TASTE) } else { 1.0 };
                cand.v *= mv!(m, THROUGH_WORTH) * taste;
            }
        }
    }

    if cand.kind == Kind::Pass && cand.is_runway && !cand.is_cross && !cand.is_clearance {
        let cw = mv!(m, THROUGH_CROSS_WORTH);
        if cw > 0.0 {
            let setup = cross_setup(cand, cx, &opponents, attacking_goal_x);
            if setup > 0.0 {
                cand.v = py_max(cand.v, mv!(m, PASS_CONTINUATION_DISCOUNT) * cw * setup);
            }
        }
    }

    if cand.kind == Kind::Pass && cand.p < mv!(m, PASS_VIABILITY_FLOOR) {
        let shortfall = 1.0 - cand.p / mv!(m, PASS_VIABILITY_FLOOR);
        cand.p *= 1.0 - (1.0 - C::PASS_UNVIABLE_PENALTY) * shortfall;
    }

    let zone = classify_zone(player.pos, attacking_goal_x);
    cand.context = context_multiplier(zone.value(), player.position.name(), &player.tactical, cand.kind.name());
    cand.context *= tactical_bias(player, team, cand.kind.name());
    if cand.kind == Kind::Pass && !cand.is_clearance {
        let lofted = lofted_bias(player, team);
        let tilt = if K::LOFTED_BLOCKED {
            if cand.vz > 0.0 && lofted != 1.0 {
                py_pow(lofted, K::LOFTED_BLOCKED_GAIN * (1.0 - ground_lane(cand, cx)))
            } else {
                1.0
            }
        } else if cand.vz > 0.0 {
            lofted
        } else {
            1.0 / lofted
        };
        cand.context *= tilt;
        cand.flavour = tilt;
    }
    if cand.pace.is_some() {
        cand.context *= crate::pace::tempo_factor(cand.pace_share, cx.tempo());
    }
    if cand.kind == Kind::Pass && !cand.is_clearance {
        cand.context *= crate::pace::progress_factor((cand.target[0] - player.pos[0]) * team.direction as f64, cx.tempo());
    }
    if cand.is_cross {
        cand.context *= crossing_bias(player, team);
    } else if cand.kind == Kind::Pass {
        let tilt = direct_factor(receiver_run(cand, cx), direct_bias(player, team));
        cand.context *= tilt;
        cand.flavour *= tilt;
        let tilt = wing_tilt(cand.target, wing_attacks_bias(player, team));
        cand.context *= tilt;
        cand.flavour *= tilt;
        let tilt = pass_range_factor(np_norm2(sub(cand.target, player.pos)), pass_range_bias(player, team));
        cand.context *= tilt;
        cand.flavour *= tilt;
    }
    if K::TURN_COMMIT && player.turn_aim.is_some() && is_aim(cand, player, st.tick) {
        cand.context *= K::TURN_COMMIT_STICK;
    }
    if RUNNER_CALLS && cand.kind == Kind::Pass {
        if let Some(rid) = cand.recipient_id {
            if candidates::calling_spot(st.get_player(rid).expect("recipient"), st).is_some() {
                cand.context *= mv!(m, CALL_PASS_BONUS);
            }
        }
    }
    if K::DRIBBLE_STICK && cand.kind == Kind::Dribble && doubles_back(cand, player, st.tick) {
        cand.context /= K::DRIBBLE_STICK_FACTOR;
    }
    // (learning: no profile; adapt: off)
    set_utility(cand, cx, true);
}

// ── choosing ─────────────────────────────────────────────────────────────────

/// _stage_group(c): 1 = pass, 2 = cross, 0 = none
fn stage_group(c: &Candidate) -> u8 {
    if c.kind != Kind::Pass {
        0
    } else if c.is_cross {
        2
    } else {
        1
    }
}

/// _final_stage(options, finalists): the option (position in `opts`) and the utility it competed with.
fn final_stage(cs: &[Candidate], opts: &[usize], finalists: &[usize]) -> (usize, f64) {
    let mut best_i: Option<usize> = None;
    let mut best_u = f64::NEG_INFINITY;
    for (pos, &ci_) in opts.iter().enumerate() {
        let c = &cs[ci_];
        let g = stage_group(c);
        if g != 0 && !finalists.contains(&pos) {
            continue;
        }
        let u = if g != 0 { c.plain } else { c.utility };
        if u > best_u {
            best_i = Some(pos);
            best_u = u;
        }
    }
    // Python: options[-1] when nothing beat -inf
    (best_i.unwrap_or(opts.len() - 1), best_u)
}

/// _two_stage(scored): (the chosen option as an index into `cs`, the utility it competed with).
pub fn two_stage(cs: &[Candidate], opts: &[usize]) -> (usize, f64) {
    let mut best: [Option<(usize, f64)>; 3] = [None, None, None];
    for (pos, &ci_) in opts.iter().enumerate() {
        let c = &cs[ci_];
        let g = stage_group(c) as usize;
        if g != 0 && (best[g].is_none() || c.utility > best[g].unwrap().1) {
            best[g] = Some((pos, c.utility));
        }
    }
    let finalists: Vec<usize> = [1usize, 2].iter().filter_map(|&g| best[g].map(|b| b.0)).collect();
    let (pos, u) = final_stage(cs, opts, &finalists);
    (opts[pos], u)
}

/// The defenders' view of the carrier (carrier_view.keep: his KEEP best options by p x v, with their p and v) must be
/// the one Python leaves, which races every race pass: a race pass best_two_stage left with its bound is raced here
/// if it could be among them. Its exact p x v is at most its bound's, so one whose bound is below the KEEP-th best
/// cannot be; the KEEP-th best only falls as passes are raced, so this goes round until none is left to race.
fn view_exact(cs: &mut [Candidate], cx: &Cx) {
    let _prof = crate::prof::scope("on_ball::view_exact");
    use crate::consts::decisions_carrier_view::KEEP;
    if crate::reclog::on() {
        // a recording match logs every option's utility (reclog): all as Python has them
        for c in cs.iter_mut().filter(|c| c.race_bounded) {
            score_candidate(c, cx);
            c.race_bounded = false;
        }
        return;
    }
    loop {
        // keep's rows: (w, index), sorted by -w, stable
        let mut rows: Vec<(f64, usize)> = cs
            .iter()
            .enumerate()
            .filter(|(_, c)| c.kind != Kind::Hold && c.p > 0.0 && c.v > 0.0)
            .map(|(i, c)| (c.p * c.v, i))
            .collect();
        rows.sort_by(|a, b| (-a.0).partial_cmp(&(-b.0)).unwrap_or(std::cmp::Ordering::Equal));
        let thr = if rows.len() >= KEEP as usize { rows[KEEP as usize - 1].0 } else { f64::NEG_INFINITY };
        let todo: Vec<usize> = rows.iter().filter(|&&(w, i)| cs[i].race_bounded && !(w < thr)).map(|&(_, i)| i).collect();
        if todo.is_empty() {
            return;
        }
        for i in todo {
            let _p = crate::prof::scope("on_ball::view_exact.race");
            score_candidate(&mut cs[i], cx);
            cs[i].race_bounded = false;
        }
    }
}

/// _best_two_stage(candidates, player, state): `_two_stage` without the reception race for passes or crosses that cannot
/// be their group's tilted best.
pub fn best_two_stage(cs: &mut [Candidate], cx: &Cx) -> usize {
    let mut bounds: Vec<(f64, usize, bool)> = Vec::new();
    let opponents = cx.opps();
    let goal_x = cx.goal_x();
    // the new pass decision's race passes: bounded without the defenders' race (race_bound), first loosely, then with
    // their exact worth, and raced only if they can still be the best (speed, 2026-12-06; Python races every one:
    // the same choice). Per candidate: (its path and points, its race chance's bound).
    let mut rb: Vec<Option<(Option<RacePoints>, f64)>> = (0..cs.len()).map(|_| None).collect();
    // The bounds hold where a higher chance and a higher worth can only raise the score: no lens of the arena on the
    // player (it may reshape P and V), and the mind's discount, decisiveness, free time and risk the right way round.
    // Otherwise every race pass is raced, as before.
    let prune_ok = cx.st.lenses.get(&cx.player().player_id).is_none()
        && mv!(cx.m, PASS_CONTINUATION_DISCOUNT) >= 0.0
        && mv!(cx.m, SHOT_DECISIVENESS) >= 0.0
        && mv!(cx.m, CROSS_FREE_TAU) > 0.0
        && risk_bias(cx.player(), cx.team()) > 0.0;
    for i in 0..cs.len() {
        let pending = cs[i].kind == Kind::Pass && cs[i].recipient_id.is_some() && cs[i].reception.is_none();
        let rpass = pending && race_pass(&cs[i], cx);
        let race = rpass && prune_ok;
        // a race pass not bounded is scored in full here, once (its worth needs the race), as before
        let racing = pending && (race || !rpass);
        if race {
            let rpts = race_points(&cs[i], cx);
            let (p_hi, v_hi) = race_bound(&mut cs[i], cx, &rpts, &opponents, goal_x, 1);
            cs[i].reception = Some(p_hi);
            cs[i].worth_bound = Some(v_hi);
            cs[i].race_bounded = true;
            rb[i] = Some((rpts, p_hi));
        } else if racing {
            cs[i].reception = Some(1.0);
        }
        score_candidate(&mut cs[i], cx);
        if racing {
            cs[i].reception = None;
            cs[i].worth_bound = None;
        }
        if race && !(cs[i].context >= 0.0 && cs[i].learn_cost >= 0.0) {
            // a score that falls as P x V rises: no bound -- raced now, its exact score its bound
            rb[i] = None;
            cs[i].race_bounded = false;
            score_candidate(&mut cs[i], cx);
            bounds.push((cs[i].utility, i, false));
            continue;
        }
        bounds.push((cs[i].utility, i, racing));
    }
    let mut finalists: Vec<usize> = Vec::new();
    for g in [1u8, 2u8] {
        let mut group: Vec<(f64, usize, bool)> = bounds.iter().copied().filter(|b| stage_group(&cs[b.1]) == g).collect();
        // sorted(key=(-bound, i)): stable
        group.sort_by(|a, b| {
            let (ka, kb) = (-a.0, -b.0);
            ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1))
        });
        let (mut best_u, mut best_i): (f64, i64) = (f64::NEG_INFINITY, -1);
        for (bound, i, racing) in group {
            if bound < best_u {
                break;
            }
            if let Some((rpts, p_hi)) = rb[i].take() {
                // level 2: the exact worth at his two points (kept for the race's worth_at_reception)
                let (p2, v2) = race_bound(&mut cs[i], cx, &rpts, &opponents, goal_x, 2);
                cs[i].reception = Some(if p2.is_finite() { p_hi } else { p2 });
                cs[i].worth_bound = Some(v2);
                score_candidate(&mut cs[i], cx);
                cs[i].reception = None;
                cs[i].worth_bound = None;
                if cs[i].utility < best_u {
                    continue; // cannot be the best: no race
                }
            }
            let u = if racing {
                score_candidate(&mut cs[i], cx);
                cs[i].race_bounded = false;
                cs[i].utility
            } else {
                bound
            };
            if u > best_u || (u == best_u && (i as i64) < best_i) {
                best_u = u;
                best_i = i as i64;
            }
        }
        if best_i >= 0 {
            finalists.push(best_i as usize);
        }
    }
    let opts: Vec<usize> = (0..cs.len()).collect();
    let (pos, _) = final_stage(cs, &opts, &finalists);
    pos
}

// ── turning, the action ──────────────────────────────────────────────────────

/// _kick_velocity(c, player)
pub fn kick_velocity(c: &Candidate, player: &Player) -> V2 {
    let mut velocity = mulk(normalize(sub(c.target, player.pos)), c.speed);
    if c.curl != 0.0 {
        velocity = turned(velocity, bend_start(c.curl, air_ticks(c.speed, distance(c.target, player.pos))));
    }
    velocity
}

/// _face_options(candidates, player, first_time): each pass and shot's turn; a ball played first time cannot wait for
/// a turn, so those options go.
pub fn face_options(cands: Vec<Candidate>, player: &Player, first_time: bool) -> Vec<Candidate> {
    if !KK::FACING || player.facing.is_none() {
        return cands;
    }
    let speed = hyp(player.velocity);
    let mut out = Vec::with_capacity(cands.len());
    for mut c in cands {
        if (c.kind == Kind::Pass || c.kind == Kind::Shot) && c.speed > 0.0 {
            c.turn = kinematics::kick_turn_ticks(player.facing, kick_velocity(&c, player), speed, player.speed);
            if first_time && c.turn > 0.0 {
                continue;
            }
        }
        out.push(c);
    }
    out
}

fn hold_action() -> OnBallAction {
    action_of(OnKind::Hold, [0.0, 0.0])
}

fn action_of(kind: OnKind, velocity: V2) -> OnBallAction {
    OnBallAction {
        action_type: kind,
        velocity,
        runway_signal_target: None,
        signal_recipient_id: None,
        signal_runners: Vec::new(),
        r#move: None,
        receiver_id: None,
        touch: None,
        touch_p: None,
        vz: 0.0,
        curl: 0.0,
        pass_point: None,
        is_cross: false,
        face: None,
        aim: None,
        commit: false,
    }
}

/// _shield_step(player, state): the carrier's step while holding: away from the pressers, off the lines.
pub fn shield_step(cx: &Cx) -> V2 {
    let player = cx.player();
    let mut push = [0.0f64, 0.0f64];
    for o in cx.opps() {
        let d = sub(player.pos, o.pos);
        let n = np_norm2(d);
        if 1e-6 < n && n <= C::SHIELD_AWARENESS {
            push = [push[0] + d[0] / (n * n), push[1] + d[1] / (n * n)];
        }
    }
    let (x, y) = (player.pos[0], player.pos[1]);
    let edge = C::SHIELD_EDGE_MARGIN;
    if y < edge {
        push[1] += (edge - y) / edge;
    } else if y > C::PITCH_WIDTH - edge {
        push[1] -= (y - (C::PITCH_WIDTH - edge)) / edge;
    }
    if x < edge {
        push[0] += (edge - x) / edge;
    } else if x > C::PITCH_LENGTH - edge {
        push[0] -= (x - (C::PITCH_LENGTH - edge)) / edge;
    }
    let n = np_norm2(push);
    if n < 1e-9 {
        return [0.0, 0.0];
    }
    mulk(mulk(divk(push, n), player.speed), C::SHIELD_SPEED_FRACTION)
}

/// _action_from(best, player, state): the action that plays the chosen candidate.
pub fn action_from(best: &Candidate, cx: &Cx) -> OnBallAction {
    let player = cx.player();
    if best.kind == Kind::Hold {
        let mut a = hold_action();
        a.r#move = Some(shield_step(cx));
        return a;
    }
    let direction = normalize(sub(best.target, player.pos));
    if np_norm2(direction) < 1e-9 {
        return hold_action();
    }
    // (the idle walk needs `not pace.PACE`: PACE is on)
    let velocity = kick_velocity(best, player);
    if best.turn > 0.0 && (best.kind == Kind::Pass || best.kind == Kind::Shot) {
        let mut a = hold_action();
        a.face = Some(normalize(velocity));
        a.aim = Some(aim_of(best));
        return a;
    }
    if best.kind == Kind::Pass && best.is_runway {
        let mut a = action_of(OnKind::Pass, velocity);
        a.runway_signal_target = Some(best.target);
        a.signal_recipient_id = best.recipient_id;
        a.signal_runners = best.signal_runners.clone();
        a.receiver_id = best.recipient_id;
        a.vz = best.vz;
        a.is_cross = best.is_cross;
        return a;
    }
    let kind = match best.kind {
        Kind::Shot => OnKind::Shot,
        Kind::Pass => OnKind::Pass,
        Kind::Dribble => OnKind::Dribble,
        Kind::Hold => OnKind::Hold,
    };
    let mut a = action_of(kind, velocity);
    a.receiver_id = if best.kind == Kind::Pass { best.recipient_id } else { None };
    a.pass_point = if best.kind == Kind::Pass { Some(best.target) } else { None };
    a.touch = if best.kind == Kind::Dribble { Some(distance(best.target, player.pos)) } else { None };
    a.vz = best.vz;
    a.curl = best.curl;
    a.is_cross = best.is_cross;
    a
}

/// _into_own_goal(origin, target, own_goal_x)
pub fn into_own_goal(origin: V2, target: V2, own_goal_x: f64) -> bool {
    if !K::CLEAR_GOAL_GUARD {
        return false;
    }
    let dx = target[0] - origin[0];
    if dx.abs() < 1e-9 {
        return false;
    }
    let t = (own_goal_x - origin[0]) / dx;
    if !(0.0 <= t && t <= 1.0) {
        return false;
    }
    let y = origin[1] + t * (target[1] - origin[1]);
    C::GOAL_TOP_Y - K::CLEAR_GOAL_MARGIN_M <= y && y <= C::GOAL_BOTTOM_Y + K::CLEAR_GOAL_MARGIN_M
}

/// _clearing_headers(player, state, team, options): a defender's header in his own half: head it on, or put it out.
/// Charges every option (an index into `cs`) for where the ball ends up and returns the clearances to add.
pub fn clearing_headers(cx: &Cx, cs: &mut [Candidate], options: &[usize]) -> Vec<Candidate> {
    let player = cx.player();
    let team = cx.team();
    let own_goal_x = if team.direction == 1 { 0.0 } else { C::PITCH_LENGTH };
    let own_up = (player.pos[0] - own_goal_x).abs();
    if own_up > C::PITCH_LENGTH / 2.0 {
        return Vec::new();
    }
    // (the value map is off: the danger is the plain threat)
    let danger = |at: V2| threat(at, own_goal_x);
    let here = C::CLEAR_DANGER * threat(player.pos, own_goal_x) * mv!(cx.m, LOSS_FEAR);
    for &i in options {
        cs[i].utility -= (1.0 - cs[i].p) * here;
    }
    let (x, y) = (player.pos[0], player.pos[1]);
    let side = if y < C::PITCH_WIDTH / 2.0 { -1.0 } else { 1.0 };
    let line_y = if side < 0.0 { 0.0 } else { C::PITCH_WIDTH };
    let upfield = team.direction as f64;
    let mut outs: Vec<(V2, V2)> = vec![([x + 10.0 * upfield, line_y + 2.0 * side], [x + 10.0 * upfield, line_y])];
    if own_up <= C::CLEAR_CORNER_RANGE {
        outs.push(([own_goal_x - 2.0 * upfield, C::PITCH_WIDTH / 2.0 + 18.0 * side], [own_goal_x, line_y]));
    }
    let fear = mv!(cx.m, RESTART_FEAR);
    let restart_cost = |at: V2| fear * C::CLEAR_RESTART_SHARE * C::CLEAR_DANGER * danger(at);
    let opponents = cx.opps();
    let mut out: Vec<Candidate> = Vec::new();
    // Under the aerial physics (GameState.aerial) the most his head gives it, and only as far as that sends it.
    let aerial = control::heads_it(player, cx.st.aerial);
    let head_speed = |target: V2| -> f64 {
        if aerial { py_min(C::PASS_SPEED_MAX, control::header_pace(player, sub(target, player.pos))) } else { C::PASS_SPEED_MAX }
    };
    let head_reach = |speed: f64| -> f64 { control::head_reach(speed, player.first_touch_height, C::BALL_FRICTION_COEFF) };
    if K::HEAD_AWAY && KK::FACING && player.facing.is_some() {
        let facing = player.facing.unwrap();
        let mut target = add(player.pos, mulk(facing, C::HEAD_AWAY_M));
        let speed = head_speed(target);
        if aerial {
            target = add(player.pos, mulk(facing, py_min(C::HEAD_AWAY_M, head_reach(speed))));
        }
        let inside = 0.0 <= target[0] && target[0] <= C::PITCH_LENGTH && 0.0 <= target[1] && target[1] <= C::PITCH_WIDTH;
        let mut c = Candidate::new(Kind::Pass, target, speed, C::BALL_FRICTION_COEFF);
        c.is_clearance = true;
        c.p = route_survival(player.pos, target, c.speed, c.friction, &opponents, &SurvOpts::default());
        let landing = if inside {
            C::CLEAR_DANGER * C::HEAD_AWAY_LOSS_SHARE * danger(target)
        } else {
            let mut out_at = [np_clip(target[0], 0.0, C::PITCH_LENGTH), np_clip(target[1], 0.0, C::PITCH_WIDTH)];
            if (own_goal_x == 0.0 && target[0] < 0.0) || (own_goal_x == C::PITCH_LENGTH && target[0] > C::PITCH_LENGTH) {
                out_at = [own_goal_x, out_at[1]];
            }
            restart_cost(out_at)
        };
        c.utility = -(c.p * landing + (1.0 - c.p) * here);
        if !into_own_goal(player.pos, target, own_goal_x) {
            out.push(c);
        }
    }
    for (target, restart) in outs {
        if into_own_goal(player.pos, target, own_goal_x) {
            continue;
        }
        let speed = head_speed(target);
        if aerial && head_reach(speed) < distance(player.pos, target) {
            continue; // his head cannot put it out from here
        }
        let mut c = Candidate::new(Kind::Pass, target, speed, C::BALL_FRICTION_COEFF);
        c.is_clearance = true;
        c.p = route_survival(player.pos, target, c.speed, c.friction, &opponents, &SurvOpts::default());
        c.utility = -(c.p * restart_cost(restart) + (1.0 - c.p) * here);
        out.push(c);
    }
    out
}

/// _first_touch_decision(player, state, scored): a fast ball has arrived: play it first time, or control it.
/// `cs` is the decision's candidate list (every one scored); `n_orig` marks the end of the original ones: clearances
/// are appended behind them.
/// _headed: a header's options under the aerial physics (GameState.aerial; constants HEAD_*): a shot goes at the
/// pace his head gives it along its line (control::header_pace); a pass meant harder goes at that pace. Either is not
/// on if it does not get there.
fn headed(cs: &mut Vec<Candidate>, player: &Player) {
    cs.retain_mut(|c| {
        let top = control::header_pace(player, sub(c.target, player.pos));
        if c.kind == Kind::Shot || c.speed > top + 1e-9 {
            if control::head_reach(top, player.first_touch_height, c.friction) < distance(player.pos, c.target) {
                return false;
            }
            c.speed = top;
        }
        true
    });
}

pub fn first_touch_decision(cx: &Cx, cs: &mut Vec<Candidate>) -> OnBallAction {
    let player = cx.player();
    let m = cx.m;
    let header = player.first_touch_height > C::CONTROL_HEIGHT;
    let came = control::came_from(player);
    let mut options: Vec<usize> = (0..cs.len()).filter(|&i| matches!(cs[i].kind, Kind::Pass | Kind::Shot)).collect();
    if control::chest_high(player, cx.st.aerial) {
        // Above his waist, below a header (GameState.aerial): he can only bring it down.
        options.clear();
    }
    let rebound = if control::heads_it(player, cx.st.aerial) { C::HEAD_REBOUND } else { C::STRIKE_REBOUND };
    if control::physics_for(player.team_id) {
        let u_in = control::incoming_relative(player);
        for &i in &options {
            let c = &cs[i];
            if c.kind == Kind::Pass && c.vz == 0.0 && c.speed > 0.0 && c.recipient_id.is_some() {
                let floor = control::redirect_floor_with(u_in, sub(c.target, player.pos), rebound);
                if floor > c.speed {
                    let before = receivable_pace(&cs[i], cx);
                    cs[i].speed = floor;
                    let after = receivable_pace(&cs[i], cx);
                    cs[i].p *= after / py_max(before, 1e-9);
                }
            }
        }
    }
    for &i in &options {
        let way = sub(cs[i].target, player.pos);
        let in_air = player.first_touch_height > 0.0;
        let q = control::first_time_quality(player.first_touch_speed, player, control::strike_weight(came, Some(way), in_air),
                                            mv!(m, JUDGE_PACE_DOUBT));
        cs[i].p *= q;
        cs[i].p *= 1.0 - control::blind_share(came, Some(way), in_air, Some(mv!(m, JUDGE_BLIND_AIR)), Some(mv!(m, JUDGE_BLIND_GROUND)));
        cs[i].context *= mv!(m, FIRST_TIME_BIAS);
        let mut c = cs[i].clone();
        set_utility(&mut c, cx, true);
        cs[i] = c;
    }
    if header {
        let extra = clearing_headers(cx, cs, &options);
        let extra = face_options(extra, player, true);
        for c in extra {
            cs.push(c);
            options.push(cs.len() - 1);
        }
        let mut best: Option<usize> = None;
        for &i in &options {
            if best.map_or(true, |b| cs[i].utility > cs[b].utility) {
                best = Some(i);
            }
        }
        return match best {
            None => action_of(OnKind::Control, [0.0, 0.0]),
            Some(b) => { crate::reclog::pick(b); action_from(&cs[b].clone(), cx) },
        };
    }
    let (best, best_u): (Option<usize>, f64) = if K::PASS_STAGES && !options.is_empty() {
        let (b, u) = two_stage(cs, &options);
        (Some(b), u)
    } else {
        let mut best: Option<usize> = None;
        for &i in &options {
            if best.map_or(true, |b| cs[i].utility > cs[b].utility) {
                best = Some(i);
            }
        }
        (best, best.map_or(f64::NEG_INFINITY, |b| cs[b].utility))
    };
    let attacking_goal_x = cx.goal_x();
    // physics_for is on: the first touch under its physics (the legacy trap is left out)
    tame_or_touch(cx, cs, best, best_u, attacking_goal_x)
}

/// _tame_or_touch(player, state, team, scored, best, best_u, attacking_goal_x)
/// _graded_tame(player, state, team, place, read, opponents): the best of the 16 directions under the graded touch
fn graded_tame(cx: &Cx, place: &dyn Fn(V2, f64) -> Candidate, read: f64, opponents: &[&Player]) -> (Candidate, V2) {
    let player = cx.player();
    let dirs: Vec<V2> = KC::P_DRIBBLE_ANGLES_16.iter().map(|&a| [crt::cos(a), crt::sin(a)]).collect();
    let jumps: Vec<f64> = dirs.iter().map(|&d| control::pending_jump_g(player, read, true, Some(d))).collect();
    let l: Vec<f64> = jumps.iter().map(|&j| control::roll_distance(j)).collect();
    let spots: Vec<V2> = (0..dirs.len()).map(|k| add(player.pos, mulk(dirs[k], l[k]))).collect();
    let mut lengths = vec![1e-3];
    lengths.extend(l.iter().map(|&x| py_max(x, 1e-3)));
    let mut all_spots = vec![player.pos];
    all_spots.extend(spots.iter().copied());
    let race = candidates::touch_race(player, &lengths, &all_spots, opponents);
    let here = py_max(race[0], 1e-9);
    let mut best: Option<Candidate> = None;
    let mut best_dir = [0.0, 0.0];
    for k in 0..dirs.len() {
        let d = dirs[k];
        let c = if l[k] <= C::CAPTURE_RADIUS {
            place(player.pos, 1.0)
        } else {
            let f = exit_fraction(player.pos, d, l[k]);
            if f < 1.0 {
                let out_at = add(player.pos, mulk(d, l[k] * f));
                if through_goal(out_at, d) {
                    continue;
                }
                place([np_clip(out_at[0], 0.0, C::PITCH_LENGTH), np_clip(out_at[1], 0.0, C::PITCH_WIDTH)], 0.0)
            } else {
                let mine = py_min(1.0, race[k + 1] / here);
                let ours = second_ball(cx, spots[k], jumps[k] / C::DRIBBLE_FRICTION_COEFF, player.player_id);
                place(spots[k], py_max(mine, ours))
            }
        };
        if best.as_ref().map_or(true, |b| c.utility > b.utility) {
            best = Some(c);
            best_dir = d;
        }
    }
    match best {
        Some(c) => (c, best_dir),
        None => (place(player.pos, 0.0), [0.0, 0.0]),
    }
}

/// _exit_fraction(origin, d, L)
fn exit_fraction(origin: V2, d: V2, l: f64) -> f64 {
    let end = add(origin, mulk(d, l));
    let mut f = 1.0;
    for (k, hi) in [(0usize, C::PITCH_LENGTH), (1usize, C::PITCH_WIDTH)] {
        if d[k] > 1e-12 && end[k] > hi {
            f = py_min(f, (hi - origin[k]) / (d[k] * l));
        } else if d[k] < -1e-12 && end[k] < 0.0 {
            f = py_min(f, -origin[k] / (d[k] * l));
        }
    }
    py_max(0.0, f)
}

/// _through_goal(out_at, d)
fn through_goal(out_at: V2, d: V2) -> bool {
    d[0].abs() > 1e-12
        && py_min(out_at[0].abs(), (out_at[0] - C::PITCH_LENGTH).abs()) < 1e-6
        && C::GOAL_BOTTOM_Y <= out_at[1]
        && out_at[1] <= C::GOAL_TOP_Y
}

/// _second_ball(state, team, landing, flight, kicker_id): his estimate that his side wins the ball where it lands
fn second_ball(cx: &Cx, landing: V2, flight: f64, kicker_id: i64) -> f64 {
    let team = cx.team();
    let ours: Vec<&Player> = team
        .players
        .iter()
        .map(|&i| &cx.st.players[i])
        .filter(|p| p.player_id != kicker_id && p.position != Position::GK)
        .collect();
    let theirs: Vec<&Player> =
        crate::offside::opponents_of(cx.st, team.team_id).iter().map(|&i| &cx.st.players[i]).collect();
    let first = |ps: &[&Player]| -> f64 {
        if ps.is_empty() {
            f64::INFINITY
        } else {
            py_max(flight, kinematics::reach_min(ps, None, landing, 0.0))
        }
    };
    let s = 1.0 / (1.0 + crt::exp((first(&ours) - first(&theirs)) / C::SECOND_BALL_TAU));
    let read = mv!(cx.m, SECOND_BALL_READ);
    read * s / (read * s + 1.0 - s)
}

pub fn tame_or_touch(cx: &Cx, cs: &mut Vec<Candidate>, best: Option<usize>, best_u: f64, attacking_goal_x: f64) -> OnBallAction {
    let player = cx.player();
    let m = cx.m;
    let jump = control::pending_jump(player, mv!(m, JUDGE_TOUCH_JUMP));
    let j = control::roll_distance(jump);
    let opponents = cx.opps();

    let place = |spot: V2, p: f64| -> Candidate {
        let mut c = Candidate::new(Kind::Pass, spot, 0.0, C::BALL_FRICTION_COEFF);
        c.p = p;
        c.v = position_value(spot, attacking_goal_x) * mv!(m, PASS_CONTINUATION_DISCOUNT);
        c.context = 1.0;
        set_utility(&mut c, cx, false);
        c
    };

    let graded = cx.st.aerial;
    let (tame, tame_dir): (Candidate, V2);
    if graded {
        // The graded touch (constants TOUCH_NO_CONTROL_SPEED): how far it runs depends on the way he sends it.
        let (c, d) = graded_tame(cx, &place, mv!(m, JUDGE_TOUCH_JUMP), &opponents);
        tame = c;
        tame_dir = d;
    } else if j <= C::CAPTURE_RADIUS {
        tame = place(player.pos, 1.0);
        tame_dir = [0.0, 0.0];
    } else {
        let dirs: Vec<V2> = KC::P_DRIBBLE_ANGLES_16.iter().map(|&a| [crt::cos(a), crt::sin(a)]).collect();
        let spots: Vec<V2> = dirs.iter().map(|d| add(player.pos, mulk(*d, j))).collect();
        let inside: Vec<bool> = spots.iter().map(|&s| on_pitch_mask_one(s)).collect();
        let mut lengths = vec![1e-3];
        lengths.extend(std::iter::repeat(j).take(dirs.len()));
        let mut all_spots = vec![player.pos];
        all_spots.extend(spots.iter().copied());
        let race = candidates::touch_race(player, &lengths, &all_spots, &opponents);
        let here = py_max(race[0], 1e-9);
        let mut t: Option<Candidate> = None;
        let mut t_dir = [0.0, 0.0];
        for k in 0..dirs.len() {
            if !inside[k] {
                continue;
            }
            let c = place(spots[k], py_min(1.0, race[k + 1] / here));
            if t.is_none() || c.utility > t.as_ref().unwrap().utility {
                t = Some(c);
                t_dir = dirs[k];
            }
        }
        match t {
            Some(c) => {
                tame = c;
                tame_dir = t_dir;
            }
            None => {
                tame = place(player.pos, 0.0);
                tame_dir = [0.0, 0.0];
            }
        }
    }
    if KT::FIRST_TOUCH && control::touch_side(player.team_id) {
        let touches: Vec<usize> = (0..cs.len()).filter(|&i| cs[i].kind == Kind::Dribble && cs[i].speed > 0.0).collect();
        if !touches.is_empty() && jump > 0.0 {
            let l: Vec<f64> = touches.iter().map(|&i| py_max(1e-3, distance(cs[i].target, player.pos))).collect();
            let way: Vec<V2> = touches
                .iter()
                .map(|&i| divk(sub(cs[i].target, player.pos), py_max(1e-9, distance(cs[i].target, player.pos))))
                .collect();
            // Under the graded touch the jump depends on the way he takes it (control.turn_back_cap).
            let jumps: Vec<f64> = (0..touches.len())
                .map(|k| if graded { control::pending_jump_g(player, mv!(m, JUDGE_TOUCH_JUMP), true, Some(way[k])) } else { jump })
                .collect();
            let extra: Vec<f64> = touches
                .iter()
                .enumerate()
                .map(|(k, &i)| control::touch_jump_extra(player, l[k], cs[i].speed, jumps[k]))
                .collect();
            let targets: Vec<V2> = touches.iter().map(|&i| cs[i].target).collect();
            let spots: Vec<V2> = (0..touches.len()).map(|k| add(targets[k], mulk(way[k], extra[k]))).collect();
            let before = candidates::touch_race(player, &l, &targets, &opponents);
            let l2: Vec<f64> = (0..touches.len()).map(|k| l[k] + extra[k]).collect();
            let after = candidates::touch_race(player, &l2, &spots, &opponents);
            for (k, &i) in touches.iter().enumerate() {
                let ok = on_pitch_mask_one(spots[k]);
                cs[i].p *= if ok { py_min(1.0, after[k] / py_max(before[k], 1e-9)) } else { 0.0 };
            }
        }
        for &i in &touches {
            cs[i].touch_p = None;
            // FIRST_TOUCH_BIAS (Python on_ball.py 1658); the port had FIRST_TIME_BIAS, unseen while both were 1
            // (the engine's mind): found by the arena's wide minds, 2026-11-30
            cs[i].context *= mv!(m, FIRST_TOUCH_BIAS);
            let mut c = cs[i].clone();
            set_utility(&mut c, cx, true);
            cs[i] = c;
        }
        let mut touch: Option<usize> = None;
        for &i in &touches {
            if touch.map_or(true, |b| cs[i].utility > cs[b].utility) {
                touch = Some(i);
            }
        }
        if let Some(t) = touch {
            if cs[t].utility > py_max(best_u, tame.utility) {
                let action = { crate::reclog::pick(t); action_from(&cs[t].clone(), cx) };
                if action.action_type == OnKind::Dribble {
                    return action;
                }
            }
        }
    }
    match best {
        Some(b) if !(tame.utility >= best_u) => { crate::reclog::pick(b); action_from(&cs[b].clone(), cx) },
        _ => action_of(OnKind::Control, tame_dir),
    }
}

/// _decide(candidates, player, state), with the recorder's hook around it (recorder.install: the candidates as they
/// stand after the decision and the one `_action_from` played), when a match records (reclog).
pub fn decide(cs: &mut Vec<Candidate>, cx: &Cx) -> OnBallAction {
    if !crate::reclog::on() {
        return decide_inner(cs, cx);
    }
    crate::reclog::clear_picked();
    // Python's hook sees the list it passed in: options the decision adds (a first touch's clearing headers, which
    // Rust appends to `cs` and Python keeps apart) are not in it, and playing one is "not among the candidates".
    let n0 = cs.len();
    let action = decide_inner(cs, cx);
    if n0 > 0 {
        let rows = cs[..n0]
            .iter()
            .map(|c| (c.kind.name().to_string(), c.target[0], c.target[1], c.speed, c.vz, c.curl, c.utility))
            .collect();
        let picked = crate::reclog::picked().filter(|&i| i < n0);
        crate::reclog::push_decision((cx.st.tick, cx.player().player_id, rows, picked));
    }
    action
}

/// _decide(candidates, player, state)
fn decide_inner(cs: &mut Vec<Candidate>, cx: &Cx) -> OnBallAction {
    let player = cx.player();
    // (FEET_CLEAR is off)
    if K::PRUNE_RECEPTION && !K::LOOKAHEAD && player.position != Position::GK && player.first_touch_speed <= 0.0 {
        if K::PASS_STAGES {
            #[cfg(feature = "prof")]
            let check = std::env::var("FB_PRUNE_CHECK").map_or(false, |v| v == "1");
            #[cfg(feature = "prof")]
            let before: Vec<Candidate> = if check { cs.clone() } else { Vec::new() };
            let b = best_two_stage(cs, cx);
            #[cfg(feature = "prof")]
            if check {
                // every bounded race pass: its exact score must not pass its bound (debug, the profiling build)
                for i in 0..cs.len() {
                    if !cs[i].race_bounded {
                        continue;
                    }
                    let mut e = before[i].clone();
                    score_candidate(&mut e, cx);
                    if e.utility > cs[i].utility || (e.p * e.v > cs[i].p * cs[i].v && e.p > 0.0 && e.v > 0.0) {
                        eprintln!("PRUNE VIOLATION tick {} player {} cand {}: exact u {} p {} v {} ctx {} > bound u {} p {} v {} ctx {}",
                                  cx.st.tick, cx.player().player_id, i, e.utility, e.p, e.v, e.context, cs[i].utility, cs[i].p, cs[i].v, cs[i].context);
                    }
                }
            }
            view_exact(cs, cx);
            return { crate::reclog::pick(b); action_from(&cs[b].clone(), cx) };
        }
        unreachable!("PASS_STAGES is on");
    }
    for c in cs.iter_mut() {
        score_candidate(c, cx);
    }
    // (LOOKAHEAD is off)
    if player.first_touch_speed > 0.0 && player.position != Position::GK {
        return first_touch_decision(cx, cs);
    }
    if player.position == Position::GK {
        let mut best: Option<usize> = None;
        let mut best_k = f64::NEG_INFINITY;
        for i in 0..cs.len() {
            let c = &cs[i];
            if c.kind == Kind::Pass && c.p >= mv!(cx.m, GK_SAFE_PASS_FLOOR) {
                let k = c.p * py_pow(c.v, C::GK_SAFETY_EXPONENT);
                if best.is_none() || k > best_k {
                    best = Some(i);
                    best_k = k;
                }
            }
        }
        if let Some(b) = best {
            let best = &cs[b];
            let direction = normalize(sub(best.target, player.pos));
            if best.turn > 0.0 && np_norm2(direction) >= 1e-9 {
                let mut a = hold_action();
                a.face = Some(direction);
                return a;
            }
            if np_norm2(direction) >= 1e-9 {
                if best.is_runway {
                    let mut a = action_of(OnKind::Pass, mulk(direction, best.speed));
                    a.runway_signal_target = Some(best.target);
                    a.signal_recipient_id = best.recipient_id;
                    a.signal_runners = best.signal_runners.clone();
                    a.vz = best.vz;
                    return a;
                }
                let mut a = action_of(OnKind::Pass, mulk(direction, best.speed));
                a.receiver_id = best.recipient_id;
                a.vz = best.vz;
                return a;
            }
        }
    }
    let opts: Vec<usize> = (0..cs.len()).collect();
    let b = two_stage(cs, &opts).0;
    { crate::reclog::pick(b); action_from(&cs[b].clone(), cx) }
}

/// decisions/commit.py's `_clearly_on` and `should_commit` live in commit.rs; they score through this module.
pub fn view_cands(cs: &[Candidate]) -> Vec<ViewCand> {
    cs.iter()
        .map(|c| ViewCand {
            kind: c.kind.name().to_string(),
            target: c.target,
            p: Some(c.p),
            v: Some(c.v),
            recipient_id: c.recipient_id,
            vz: c.vz,
            speed: c.speed,
        })
        .collect()
}

/// on_ball_decision(player, state): the carrier's decision.  `views` is carrier_view's `_VIEWS` (kept after the
/// decision, for the defenders); `state_id` is Python's `id(state)`.  `st.mind_ball` must be set (mind.BALL).
pub fn on_ball_decision(st: &mut GameState, pi: usize, views: &mut CarrierViews, state_id: u64) -> OnBallAction {
    let _prof = crate::prof::scope("on_ball::on_ball_decision");
    // judgement.NOW and kinematics.DECIDER are arguments (st.tick, the team id)
    let team_id = st.players[pi].team_id;
    let m = mind::of(st, team_id, Some(pi), None, true);
    if st.gk_hold_ticks > 0 && st.players[pi].position == Position::GK {
        return hold_action();
    }
    let mut cs = build_candidates(st, pi, &m);
    let st: &GameState = &*st;
    let player = &st.players[pi];
    if st.ball.restart_taker_id == Some(player.player_id) && crate::consts::physics::RESTART_LAW {
        let kind = st.ball.restart_kind.as_deref();
        let no_shot = matches!(kind, Some("throw_in") | Some("offside"));
        let mut kept: Vec<Candidate> = cs
            .iter()
            .filter(|c| c.kind != Kind::Dribble && !(no_shot && c.kind == Kind::Shot))
            .cloned()
            .collect();
        if kind == Some("throw_in") && crate::consts::restart_runs::THROW_OFFER {
            let thrown: Vec<Candidate> = kept
                .iter()
                .filter(|c| c.kind != Kind::Pass || hyp(sub(c.target, player.pos)) <= crate::consts::restart_runs::THROW_MAX_M)
                .cloned()
                .collect();
            if thrown.iter().any(|c| c.kind == Kind::Pass) {
                kept = thrown;
            }
        }
        if !kept.iter().any(|c| c.kind == Kind::Pass || c.kind == Kind::Hold) {
            return hold_action();
        }
        cs = kept;
    }
    if player.first_touch_height > C::CONTROL_HEIGHT && player.position != Position::GK {
        cs.retain(|c| (c.kind == Kind::Pass || c.kind == Kind::Shot) && c.vz == 0.0);
        if control::heads_it(player, st.aerial) {
            headed(&mut cs, player);
        }
    }
    let mut cs = face_options(cs, player, player.first_touch_speed > 0.0 && player.position != Position::GK);
    let n_orig = cs.len();
    let cx = Cx::new(st, pi, &m, None);
    batch_lanes(&mut cs, &cx);
    batch_ground_lanes(&mut cs, &cx);
    if crate::commit::should_commit(&cx, &mut cs) {
        let cx2 = Cx::new(st, pi, &m, Some(team_id));
        let mut action = decide(&mut cs, &cx2);
        action.commit = true;
        views.keep(player, st.tick, state_id, &view_cands(&cs[..n_orig]));
        return action;
    }
    let action = decide(&mut cs, &cx);
    views.keep(player, st.tick, state_id, &view_cands(&cs[..n_orig]));
    action
}

// ── Python-callable twins ────────────────────────────────────────────────────

use crate::wstate::WState;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

fn aim_dict<'py>(py: Python<'py>, a: &Aim) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("kind", &a.kind)?;
    d.set_item("recipient", a.recipient)?;
    d.set_item("target", a.target.map(|t| (t[0], t[1])))?;
    d.set_item("lofted", a.lofted)?;
    d.set_item("cross", a.cross)?;
    Ok(d)
}

pub fn action_dict<'py>(py: Python<'py>, a: &OnBallAction) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let v = |x: V2| (x[0], x[1]);
    d.set_item("on", true)?;
    d.set_item("action_type", a.action_type.name())?;
    d.set_item("velocity", v(a.velocity))?;
    d.set_item("runway_signal_target", a.runway_signal_target.map(v))?;
    d.set_item("signal_recipient_id", a.signal_recipient_id)?;
    d.set_item("signal_runners", a.signal_runners.clone())?;
    d.set_item("move", a.r#move.map(v))?;
    d.set_item("receiver_id", a.receiver_id)?;
    d.set_item("touch", a.touch)?;
    d.set_item("touch_p", a.touch_p)?;
    d.set_item("vz", a.vz)?;
    d.set_item("curl", a.curl)?;
    d.set_item("pass_point", a.pass_point.map(v))?;
    d.set_item("is_cross", a.is_cross)?;
    d.set_item("face", a.face.map(v))?;
    d.set_item("aim", match &a.aim { Some(x) => Some(aim_dict(py, x)?), None => None })?;
    d.set_item("commit", a.commit)?;
    Ok(d)
}

/// The decider's mind as `_mind.enter(team, player)` has it, and mind.BALL set.
fn enter(st: &mut GameState, pi: usize, mind_ball: Option<V2>) -> std::sync::Arc<Mind> {
    st.mind_ball = Some(mind_ball.unwrap_or(st.ball.pos));
    let t = st.players[pi].team_id;
    mind::of(st, t, Some(pi), None, true)
}

/// on_ball_decision for player `pi`: the action, and the carrier view kept for his team after the decision.
#[pyfunction]
#[pyo3(signature = (w, pi, mind_ball=None))]
fn ob_on_ball_decision<'py>(py: Python<'py>, mut w: PyRefMut<'py, WState>, pi: usize, mind_ball: Option<V2>) -> PyResult<Bound<'py, PyDict>> {
    w.st.mind_ball = Some(mind_ball.unwrap_or(w.st.ball.pos));
    let mut views = CarrierViews::new();
    let a = on_ball_decision(&mut w.st, pi, &mut views, 1);
    let d = action_dict(py, &a)?;
    let tid = w.st.players[pi].team_id;
    let view = views.views.iter().find(|(t, _)| *t == tid).map(|(_, vw)| {
        vw.options
            .iter()
            .map(|o| (o.kind.clone(), (o.target[0], o.target[1]), o.p, o.v, o.w, o.recipient_id, o.in_air, o.speed))
            .collect::<Vec<_>>()
    });
    d.set_item("view", view)?;
    Ok(d)
}

/// build_candidates, the face options, the batch lanes, then score_candidate on every candidate in order.
#[pyfunction]
#[pyo3(signature = (w, pi, mind_ball=None))]
fn ob_score_all<'py>(py: Python<'py>, mut w: PyRefMut<'py, WState>, pi: usize, mind_ball: Option<V2>) -> PyResult<Bound<'py, PyList>> {
    let m = enter(&mut w.st, pi, mind_ball);
    let cs0 = build_candidates(&mut w.st, pi, &m);
    let st: &GameState = &w.st;
    let mut cs = face_options(cs0, &st.players[pi], false);
    let cx = Cx::new(st, pi, &m, None);
    batch_lanes(&mut cs, &cx);
    batch_ground_lanes(&mut cs, &cx);
    for c in cs.iter_mut() {
        score_candidate(c, &cx);
    }
    let l = PyList::empty(py);
    for c in &cs {
        l.append(candidates::cand_dict(py, c)?)?;
    }
    Ok(l)
}

#[pyfunction]
fn ob_pass_range_factor(dist: f64, bias: f64) -> f64 {
    pass_range_factor(dist, bias)
}
#[pyfunction]
fn ob_direct_factor(run: f64, direct: f64) -> f64 {
    direct_factor(run, direct)
}
#[pyfunction]
fn ob_wing_tilt(target: V2, wing: f64) -> f64 {
    wing_tilt(target, wing)
}
#[pyfunction]
fn ob_normal_cdf(z: f64) -> f64 {
    normal_cdf(z)
}
#[pyfunction]
fn ob_inside_posts(origin: V2, target: V2, sigma: f64) -> f64 {
    inside_posts(origin, target, sigma)
}
#[pyfunction]
fn ob_into_own_goal(origin: V2, target: V2, own_goal_x: f64) -> bool {
    into_own_goal(origin, target, own_goal_x)
}

fn getf<'py, T: for<'a> pyo3::FromPyObject<'a, 'py>>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<T>
where
    for<'a> <T as pyo3::FromPyObject<'a, 'py>>::Error: Into<PyErr>,
{
    let item = d.get_item(k)?.ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(k.to_string()))?;
    item.extract::<T>().map_err(Into::into)
}

/// A candidate from a dict of its fields (the fields `cand_dict` gives).
fn cand_from(d: &Bound<'_, PyDict>) -> PyResult<Candidate> {
    let kind = match getf::<String>(d, "kind")?.as_str() {
        "shot" => Kind::Shot,
        "pass" => Kind::Pass,
        "dribble" => Kind::Dribble,
        _ => Kind::Hold,
    };
    let target: V2 = getf(d, "target")?;
    let mut c = Candidate::new(kind, target, getf(d, "speed")?, getf(d, "friction")?);
    c.recipient_id = getf(d, "recipient_id")?;
    c.is_runway = getf(d, "is_runway")?;
    c.signal_runners = getf(d, "signal_runners")?;
    c.vz = getf(d, "vz")?;
    c.curl = getf(d, "curl")?;
    c.is_cross = getf(d, "is_cross")?;
    c.is_clearance = getf(d, "is_clearance")?;
    c.lane = getf(d, "lane")?;
    c.ground_lane = getf(d, "ground_lane")?;
    c.reception = getf(d, "reception")?;
    c.pace_share = getf(d, "pace_share")?;
    c.race = getf(d, "race")?;
    c.late = getf(d, "late")?;
    c.turn = getf(d, "turn")?;
    c.clip = getf(d, "clip")?;
    c.p = getf(d, "p")?;
    c.v = getf(d, "v")?;
    c.context = getf(d, "context")?;
    c.flavour = getf(d, "flavour")?;
    Ok(c)
}

/// One piece (`what`) of a candidate as player pi decides.
#[pyfunction]
#[pyo3(signature = (w, pi, cand, what, mind_ball=None))]
fn ob_piece(mut w: PyRefMut<'_, WState>, pi: usize, cand: &Bound<'_, PyDict>, what: &str, mind_ball: Option<V2>) -> PyResult<f64> {
    let m = enter(&mut w.st, pi, mind_ball);
    let mut c = cand_from(cand)?;
    let cx = Cx::new(&w.st, pi, &m, None);
    let player = cx.player();
    let opps = cx.opps();
    Ok(match what {
        "reception_probability" => reception_probability(&c, &cx),
        "receivable_pace" => receivable_pace(&c, &cx),
        "in_play_probability" => in_play_probability(&c, player),
        "dribble_room" => dribble_room(&c, player, &opps),
        "dribble_contest" => dribble_contest(&c, &cx, &opps),
        "angle_gain" => angle_gain(&c, &cx, &opps),
        "clear_path" => clear_path(&cx, &opps),
        "through_chance" => through_chance(&c, &cx, &opps, cx.goal_x(), false),
        "through_chance_xg" => through_chance(&c, &cx, &opps, cx.goal_x(), true),
        "cross_setup" => cross_setup(&c, &cx, &opps, cx.goal_x()),
        "cross_strike" => cross_strike(&c, &cx, [cx.goal_x(), C::PITCH_WIDTH / 2.0]),
        "finisher_freedom" => finisher_freedom(&c, &cx, &opps),
        "cross_taste" => cross_taste(&c, &cx),
        "on_frame" => on_frame(&c, player),
        "on_target" => on_target(&c, player),
        "receiver_run" => receiver_run(&c, &cx),
        "last_line" => last_line(&cx),
        "through_ball" => through_ball(&c, &cx, None) as i64 as f64,
        "ground_lane" => ground_lane(&mut c, &cx),
        "turnover_cost" => turnover_cost(&c, &cx, c.p),
        "doubles_back" => doubles_back(&c, player, cx.st.tick) as i64 as f64,
        "strike_sigma" => strike_sigma(player, None),
        _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown piece {what}"))),
    })
}

/// _shield_step for player pi
#[pyfunction]
#[pyo3(signature = (w, pi, mind_ball=None))]
fn ob_shield_step(mut w: PyRefMut<'_, WState>, pi: usize, mind_ball: Option<V2>) -> V2 {
    let m = enter(&mut w.st, pi, mind_ball);
    let cx = Cx::new(&w.st, pi, &m, None);
    shield_step(&cx)
}

/// _keep_after_jump(pace, receiver, state, aerial) as player pi decides
#[pyfunction]
#[pyo3(signature = (w, pi, ri, pace, aerial, mind_ball=None))]
fn ob_keep_after_jump(mut w: PyRefMut<'_, WState>, pi: usize, ri: usize, pace: f64, aerial: bool, mind_ball: Option<V2>) -> f64 {
    let m = enter(&mut w.st, pi, mind_ball);
    let cx = Cx::new(&w.st, pi, &m, None);
    keep_after_jump(&cx, pace, &w.st.players[ri], aerial)
}

/// should_commit for player pi (candidates built, turned and batched as on_ball_decision does)
#[pyfunction]
#[pyo3(signature = (w, pi, mind_ball=None))]
fn ob_should_commit(mut w: PyRefMut<'_, WState>, pi: usize, mind_ball: Option<V2>) -> bool {
    let m = enter(&mut w.st, pi, mind_ball);
    let cs0 = build_candidates(&mut w.st, pi, &m);
    let st: &GameState = &w.st;
    let p = &st.players[pi];
    let mut cs = face_options(cs0, p, p.first_touch_speed > 0.0 && p.position != Position::GK);
    let cx = Cx::new(st, pi, &m, None);
    batch_lanes(&mut cs, &cx);
    batch_ground_lanes(&mut cs, &cx);
    crate::commit::should_commit(&cx, &mut cs)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ob_on_ball_decision, m)?)?;
    m.add_function(wrap_pyfunction!(ob_score_all, m)?)?;
    m.add_function(wrap_pyfunction!(ob_pass_range_factor, m)?)?;
    m.add_function(wrap_pyfunction!(ob_direct_factor, m)?)?;
    m.add_function(wrap_pyfunction!(ob_wing_tilt, m)?)?;
    m.add_function(wrap_pyfunction!(ob_normal_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(ob_inside_posts, m)?)?;
    m.add_function(wrap_pyfunction!(ob_into_own_goal, m)?)?;
    m.add_function(wrap_pyfunction!(ob_piece, m)?)?;
    m.add_function(wrap_pyfunction!(ob_shield_step, m)?)?;
    m.add_function(wrap_pyfunction!(ob_keep_after_jump, m)?)?;
    m.add_function(wrap_pyfunction!(ob_should_commit, m)?)?;
    Ok(())
}
