//! decisions/off_ball.py, the entry point and the attacking half, bit for bit (FB_INERTIA=1, FB_GRIP=1, FB_RUST=1;
//! both configurations; SMOOTH_PACE from `ctx.cfg.smooth_pace`).
//!
//! Ported here: `_ramp`, `_paced`, `off_ball_decision`, and everything from `box_slots` to `_hold_shape`: the box
//! roles, `_danger_level`, collecting one's own pass, coming to the ball, timed runs, `_in_possession` with its
//! spot search (fb_core's `support_spot` / `best_spot`, which the engine runs under FB_RUST=1, is ported here as
//! `support_spot`), the press-lane helpers, the box retreat, `_shape_anchor`, `_shape_factor`.
//! The defending half (`_out_of_possession`, `_gk_decision`, `_zone_centre`) is `crate::off_ball_def`.
//!
//! Conventions: a player is his index `pi` into `GameState.players`; `m` is the decider's mind (`_mind.cur`, from
//! `mind::of(.., fresh = true)` at the top of `off_ball_decision`); `committed` is [(player id, target)] of the
//! teammates who decided before him.  The tick_cache / module-level caches (`_BOX_ROLES`, `_DANGER_LEVEL`,
//! `_BEST_OUTLET`, `_OPP_ARRAYS`, `_BALL_ETA`, `_RING_UNITS`, `_MOVE_CONTEXT`, `_ball_pressure`'s) are only caches:
//! the values are computed directly.
//!
//! Left out (dead in both configurations): `_hold.ON` (FB_DECIDE_EVERY, hold-spot between decisions), `_soft.SOFT_SPOT`
//! (FB_SOFT_*), the non-Rust scoring loop of `_in_possession` (numpy lanes + `best_spot`, and the per-point Python
//! scoring with `_teammate_spacing` / `_onside_factor`), the INERTIA=False branches.
//!
//! Temporary copies of the other half's small helpers are in `mod tmp` (marked `temporary copy of off_ball.<name>:
//! replace at merge`).

use crate::actions::OffBallAction;
use crate::ball_flight::airborne;
use crate::ball_physics::{carry_distance_default, nominal_pass_speeds, travel_ticks};
use crate::config::Ctx;
use crate::consts::constants::*;
use crate::consts::decisions_off_ball::PACE_BAND_M;
use crate::consts::decisions_pursuit::COME_TO_BALL;
use crate::def_pool::clamp_to_pitch;
use crate::geometry::{distance, normalize};
use crate::interception::{control_radius, lane_one, route_survival_many, LaneOpps};
use crate::kinematics;
use crate::mind::{self, Mind};
use crate::models::{Ball, BallState, GameState, Player, Position};
use crate::num::*;
use crate::offside::{offside_line, onside_limit};
use crate::pursuit::{
    ball_intercept_point, best_meeting_point, best_pass_safety, closing_on_path, comfortably_ours, opponents_of_team,
    support_need, teammates_of,
};
use crate::tunables::*;
use crate::value::{position_value, threat};
use crate::wstate::WState;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

// mind constants (indices into the mind's values)
const I_BOX_ATTACK_FROM: usize = ci("BOX_ATTACK_FROM");
const I_BOX_NEAR_POST: usize = ci("BOX_NEAR_POST");
const I_BOX_FAR_POST: usize = ci("BOX_FAR_POST");
const I_BOX_CUT_BACK: usize = ci("BOX_CUT_BACK");
const I_BOX_DEPTH_SCALE: usize = ci("BOX_DEPTH_SCALE");
const I_BOX_SPREAD_SCALE: usize = ci("BOX_SPREAD_SCALE");
const I_BOX_NUMBERS: usize = ci("BOX_NUMBERS");
const I_BOX_HOLD_OFF: usize = ci("BOX_HOLD_OFF");
const I_SHOULDER_SHARE: usize = ci("SHOULDER_SHARE");
const I_SUPPORT_SPRINT_GAP: usize = ci("SUPPORT_SPRINT_GAP");
const I_TIMED_RUN_EARLY_TICKS: usize = ci("TIMED_RUN_EARLY_TICKS");
const I_CLAIM_MARGIN_TICKS: usize = ci("CLAIM_MARGIN_TICKS");
const I_CROSS_FROM: usize = ci("CROSS_FROM");

// Dict constants of constants.py (the generator keeps numbers only).
/// constants.BOX_SLOTS: (role, m from our goal line, m across toward the ball's side).
const BOX_SLOTS: [(&str, f64, f64); 4] =
    [("penalty spot", 94.0, 0.0), ("near post", 99.0, 4.0), ("far post", 99.0, -5.0), ("cut-back", 87.0, 7.0)];
/// constants.BOX_EDGE_SLOT.
const BOX_EDGE_SLOT: (&str, f64, f64) = ("edge of the box", 85.0, -8.0);
/// constants.ROLE_LEASH (default 15.0 for an unknown role).
fn role_leash(p: Position) -> f64 {
    match p {
        Position::GK => 8.0,
        Position::LD => 14.0,
        Position::CD => 12.0,
        Position::RD => 14.0,
        Position::LM => 20.0,
        Position::CM => 18.0,
        Position::RM => 20.0,
        Position::LF => 30.0,
        Position::CF => 32.0,
        Position::RF => 30.0,
    }
}
/// constants.TACTICAL_LEASH (default 1.0).
fn tactical_leash(t: &str) -> f64 {
    match t {
        "defensive" => 0.8,
        "normal" => 1.0,
        "offensive" => 1.3,
        _ => 1.0,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// small helpers

#[inline]
fn ball_owner(st: &GameState) -> Option<usize> {
    st.ball.owner_id.and_then(|id| st.idx(id))
}

#[inline]
fn opps(st: &GameState, team_id: i64) -> Vec<&Player> {
    opponents_of_team(st, team_id)
}

#[inline]
fn claimed_of(committed: &[(i64, V2)], id: i64) -> Option<V2> {
    committed.iter().rev().find(|(p, _)| *p == id).map(|(_, t)| *t)
}

#[inline]
fn is_gk(p: &Player) -> bool {
    p.position == Position::GK
}

/// `player.position[1]`: the second letter of his position (D, M, F; K for the keeper).
#[inline]
fn pos_letter(p: &Player) -> u8 {
    p.position.name().as_bytes()[1]
}

/// `_ramp`: 0 below cut - band/2, 1 above cut + band/2, linear in between.
pub fn ramp(x: f64, cut: f64, band: f64) -> f64 {
    if band <= 0.0 {
        return if x > cut { 1.0 } else { 0.0 };
    }
    py_min(1.0, py_max(0.0, (x - cut) / band + 0.5))
}

/// `_paced(target, share)`: an action whose pace is a share between jog and sprint.
pub fn paced(target: V2, share: f64) -> OffBallAction {
    OffBallAction { sprint_share: Some(share), ..OffBallAction::to(target, share > 0.5) }
}

// ---------------------------------------------------------------------------------------------------------------
// the entry point

/// `off_ball_decision(player, state, committed)`.
pub fn off_ball_decision(st: &mut GameState, ctx: &mut Ctx, pi: usize, committed: &[(i64, V2)]) -> OffBallAction {
    let tid = st.players[pi].team_id;
    // kinematics.DECIDER = player.team_id: only read where FORESIGHT_TEAMS is set (None: both teams)
    let m = mind::of(st, tid, Some(pi), ctx.mind_ball, true);
    let m: &Mind = &m;
    let direction = st.team(tid).direction;
    let own_goal_x = if direction == 1 { LEFT_GOAL_X } else { RIGHT_GOAL_X };

    // Hard override: the keeper
    if is_gk(&st.players[pi]) {
        return crate::off_ball_def::gk_decision(st, ctx, m, pi, own_goal_x);
    }

    // Hard override: while a keeper holds the ball in his hands the others stay out of his area.
    if st.gk_hold_ticks > 0 {
        if let Some(h) = ball_owner(st) {
            if st.players[h].team_id != tid {
                let keeper_goal_x = if st.players[h].assigned_pos[0] < PITCH_LENGTH / 2.0 { LEFT_GOAL_X } else { RIGHT_GOAL_X };
                if let Some(retreat) = retreat_from_box(&st.players[pi], keeper_goal_x) {
                    return OffBallAction::to(retreat, false);
                }
                let target = hold_outside_box(st, ctx, m, pi, keeper_goal_x);
                return OffBallAction::to(target, false);
            }
        }
    }

    // Following his own touch.
    if DRIBBLE_TOUCH_MODEL
        && st.ball.state == BallState::InDribble
        && st.ball.last_dribbler_id == Some(st.players[pi].player_id)
        && st.ball.owner_id.is_none()
    {
        let meet = st.ball.dribble_meet;
        let left = (st.ball.dribble_meet_tick - st.tick) as f64;
        let rolling = np_norm2(st.ball.velocity) > 1e-6;
        let p = &st.players[pi];
        if let Some(meet) = meet {
            if left > 0.0 && rolling && distance(p.pos, meet) > 0.5 {
                let pace = py_min(crate::control::dribble_top_speed(p), distance(p.pos, meet) / left);
                return OffBallAction { pace: Some(pace), ..OffBallAction::to(clamp_to_pitch(meet), false) };
            }
        }
        if crate::consts::decisions_pace::PACE && meet.is_some() && left > 0.0 {
            let pace = py_min(crate::control::dribble_top_speed(p), distance(p.pos, st.ball.pos) / left);
            return OffBallAction { pace: Some(pace), ..OffBallAction::to(clamp_to_pitch(st.ball.pos), false) };
        }
        return OffBallAction { pace: Some(crate::control::dribble_top_speed(p)), ..OffBallAction::to(clamp_to_pitch(st.ball.pos), false) };
    }

    // Hard override: a shot heading at our own goal.
    if st.ball.state == BallState::InShot && tmp::shot_threatens(&st.ball, own_goal_x) {
        if let Some(a) = tmp::intercept_action(&st.players[pi], &st.ball) {
            return a;
        }
    }

    // A pass in flight FOR HIM with an opponent getting too close to it.
    if let Some(a) = comes_to_ball(st, m, pi) {
        return a;
    }

    // A pass in flight FOR HIM, into space or to where his run takes him: he times his run (under grip).
    if kinematics_grip()
        && st.ball.owner_id.is_none()
        && st.ball.state == BallState::InPass
        && st.ball.intended_receiver_id == Some(st.players[pi].player_id)
    {
        if let Some(a) = timed_run(st, m, pi) {
            return a;
        }
    }

    // A teammate has played a ball into space for us.
    if let Some(sig) = st.players[pi].runway_signal.clone() {
        let spot = clamp_to_pitch(sig.target_pos);
        if st.players[pi].meet_target.is_none()
            && (distance(st.players[pi].pos, spot) <= RUNWAY_MEET_RADIUS && np_norm2(st.ball.velocity) > 1e-9)
        {
            st.players[pi].meet_target = Some(st.players[pi].pos); // latch: tracking from now on
        }
        if let Some(latched) = st.players[pi].meet_target {
            let attacking_goal_x = if direction == 1 { RIGHT_GOAL_X } else { LEFT_GOAL_X };
            let b = st.ball.clone();
            let (meet, _) = best_meeting_point(
                b.pos, b.velocity, ball_friction(&b), &st.players[pi], attacking_goal_x, &opps(st, tid), 120, b.height, b.vz,
                b.intended_receiver_id == Some(st.players[pi].player_id), m,
            );
            let mut meet = clamp_to_pitch(meet);
            if np_norm2(b.velocity) <= 1e-9 {
                return OffBallAction::to(clamp_to_pitch(b.pos), true);
            }
            if distance(meet, latched) < MEET_TARGET_HYSTERESIS {
                meet = latched;
            }
            st.players[pi].meet_target = Some(meet);
            return OffBallAction { through: true, ..OffBallAction::to(meet, true) };
        }
        st.players[pi].meet_target = None;
        return OffBallAction::to(spot, true);
    }

    // The pass in flight is FOR HIM: he goes and gets it.
    {
        let b = &st.ball;
        if b.state == BallState::InPass
            && b.owner_id.is_none()
            && b.intended_receiver_id == Some(st.players[pi].player_id)
            && b.last_toucher_team_id == Some(tid)
        {
            return collect_own_pass(st, m, pi);
        }
    }

    // A player who has just released a safe pass should move on to support the move.
    if tmp::just_passed_safely(st, pi) {
        return in_possession(st, ctx, m, pi, committed);
    }

    let owner = ball_owner(st);
    if let Some(o) = owner {
        if st.players[o].team_id == tid {
            return in_possession(st, ctx, m, pi, committed);
        }
    }

    // A ball of ours being driven upfield is still ours to support.
    if owner.is_none() && tmp::breaking_forward(&st.ball, direction) > 0.0 && tmp::our_ball_in_flight(st, pi) {
        return in_possession(st, ctx, m, pi, committed);
    }

    // Called forward and the move is still alive.
    if st.players[pi].attack_call.is_some()
        && owner.is_none()
        && !tmp::is_our_best_collector(st, pi, None)
        && !tmp::can_win_the_ball(st, pi)
    {
        return in_possession(st, ctx, m, pi, committed);
    }

    // The same rule for EVERYONE while the ball is ours and travelling.
    if owner.is_none()
        && st.ball.last_toucher_team_id == Some(tid)
        && Some(st.players[pi].player_id) != st.ball.intended_receiver_id
        && !tmp::is_our_best_collector(st, pi, None)
        && !tmp::can_win_the_ball(st, pi)
    {
        return in_possession(st, ctx, m, pi, committed);
    }

    crate::off_ball_def::out_of_possession(st, ctx, m, pi, owner, committed)
}

#[inline]
fn kinematics_grip() -> bool {
    crate::consts::kinematics::GRIP
}

// ---------------------------------------------------------------------------------------------------------------
// the box

/// `box_slots(m)`: this mind's box spots in the order they are filled: (role, m from our goal line, m across toward
/// the ball's side, belief).
pub fn box_slots(m: &Mind) -> Vec<(&'static str, f64, f64, f64)> {
    let belief = |role: &str| -> f64 {
        match role {
            "near post" => m.vals[I_BOX_NEAR_POST],
            "far post" => m.vals[I_BOX_FAR_POST],
            "cut-back" => m.vals[I_BOX_CUT_BACK],
            _ => 1.0,
        }
    };
    let mut out: Vec<(&'static str, f64, f64, f64)> = Vec::new();
    for &(role, depth0, across0) in BOX_SLOTS.iter() {
        let mut depth = depth0;
        let mut across = across0;
        if m.vals[I_BOX_DEPTH_SCALE] != 1.0 {
            depth = PITCH_LENGTH - py_min(BOX_DEPTH_MAX, (PITCH_LENGTH - depth) * m.vals[I_BOX_DEPTH_SCALE]);
        }
        if m.vals[I_BOX_SPREAD_SCALE] != 1.0 {
            let half = PENALTY_AREA_WIDTH / 2.0 - 1.0;
            across = py_min(half, py_max(-half, across * m.vals[I_BOX_SPREAD_SCALE]));
        }
        out.push((role, depth, across, belief(role)));
    }
    if out.iter().any(|s| s.3 != 1.0) {
        out.sort_by(|a, b| (-a.3).partial_cmp(&(-b.3)).unwrap_or(std::cmp::Ordering::Equal)); // stable
    }
    if m.vals[I_BOX_NUMBERS] > out.len() as f64 {
        out.push((BOX_EDGE_SLOT.0, BOX_EDGE_SLOT.1, BOX_EDGE_SLOT.2, 1.0));
    }
    let keep = py_max(1.0, m.vals[I_BOX_NUMBERS]) as usize;
    out.truncate(keep);
    out
}

/// `box_spot_weight(point, team, ball_y, m)`: the mind's belief in the box spot a cross lands at.
pub fn box_spot_weight(point: V2, direction: i64, ball_y: f64, m: &Mind) -> f64 {
    if m.vals[I_BOX_NEAR_POST] == 1.0 && m.vals[I_BOX_FAR_POST] == 1.0 && m.vals[I_BOX_CUT_BACK] == 1.0 {
        return 1.0;
    }
    let side = if ball_y >= GOAL_CENTER_Y { 1.0 } else { -1.0 };
    let (mut best, mut weight) = (BOX_ROLE_RADIUS, 1.0);
    for (_, depth, across, belief) in box_slots(m) {
        let x = if direction == 1 { depth } else { PITCH_LENGTH - depth };
        let gap = py_hypot(point[0] - x, point[1] - (GOAL_CENTER_Y + side * across));
        if gap <= best {
            best = gap;
            weight = belief;
        }
    }
    weight
}

/// `_cross_is_on(state, team)`: a cross is in the air, or a teammate has the ball where he can cross.
pub fn cross_is_on(st: &mut GameState, ctx: &Ctx, team_id: i64) -> bool {
    if st.ball.is_cross {
        return true;
    }
    let Some(o) = ball_owner(st) else { return false };
    if st.players[o].team_id != team_id {
        return false;
    }
    tmp::in_cross_zone(st, ctx, o, team_id)
}

/// `_box_roles(state, team)`: (attack level, [(player id, box spot)]) for a team with the ball.
pub fn box_roles(st: &mut GameState, ctx: &Ctx, team_id: i64) -> (f64, Vec<(i64, V2)>) {
    let _prof = crate::prof::scope("off_ball::box_roles");
    let direction = st.team(team_id).direction;
    let mt = mind::of(st, team_id, None, ctx.mind_ball, false);
    let ball = st.ball.pos;
    let up = if direction == 1 { ball[0] } else { PITCH_LENGTH - ball[0] };
    let from = mt.vals[I_BOX_ATTACK_FROM];
    let t = py_min(1.0, py_max(0.0, (up - from) / (BOX_ATTACK_FULL - from)));
    let level = t * t * (3.0 - 2.0 * t);
    let mut roles: Vec<(i64, V2)> = Vec::new();
    if level > 0.0 {
        let side = if ball[1] >= GOAL_CENTER_Y { 1.0 } else { -1.0 };
        let carrier = ball_owner(st).map(|c| st.players[c].player_id);
        let mut eligible: Vec<usize> = st
            .team(team_id)
            .players
            .iter()
            .copied()
            .filter(|&p| {
                let q = &st.players[p];
                !matches!(q.position, Position::GK | Position::LD | Position::CD | Position::RD)
                    && (carrier.is_none() || Some(q.player_id) != carrier)
            })
            .collect();
        for (_, depth, across, _belief) in box_slots(&mt) {
            if eligible.is_empty() {
                break;
            }
            let x = if direction == 1 { depth } else { PITCH_LENGTH - depth };
            let spot = [x, GOAL_CENTER_Y + side * across];
            let mut hi = 0usize;
            let mut best = distance(st.players[eligible[0]].pos, spot);
            for (k, &p) in eligible.iter().enumerate().skip(1) {
                let d = distance(st.players[p].pos, spot);
                if d < best {
                    best = d;
                    hi = k;
                }
            }
            let holder = eligible.remove(hi);
            let pid = st.players[holder].player_id;
            match roles.iter_mut().find(|(id, _)| *id == pid) {
                Some(r) => r.1 = spot,
                None => roles.push((pid, spot)),
            }
        }
    }
    (level, roles)
}

/// `_in_their_box(point, team)`: is `point` inside the penalty area this team is attacking?
pub fn in_their_box(point: V2, direction: i64) -> bool {
    let up = if direction == 1 { point[0] } else { PITCH_LENGTH - point[0] };
    up >= PITCH_LENGTH - PENALTY_AREA_DEPTH && (PENALTY_AREA_TOP <= point[1] && point[1] <= PENALTY_AREA_BOTTOM)
}

/// `_danger_level(state, team, own_goal_x)`: how much attacking threat this team faces right now. >= 0.
pub fn danger_level(st: &GameState, team_id: i64, own_goal_x: f64) -> f64 {
    // Python's _DANGER_LEVEL: one entry per team, keyed by (id(state), tick, ball x, ball y). The key does not hold
    // the players' positions, so a call in APPLY (shape calls) with the ball where it was gets the value the
    // decisions worked out before anyone moved: kept exactly so.
    let key = (crate::off_ball_def::state_id(), st.tick, st.ball.pos[0].to_bits(), st.ball.pos[1].to_bits());
    if let Some(v) = DANGER_LEVEL.with(|c| c.borrow().iter().find(|e| e.0 == team_id && e.1 == key).map(|e| e.2)) {
        return v;
    }
    let v = danger_level_compute(st, team_id, own_goal_x);
    DANGER_LEVEL.with(|c| {
        let mut c = c.borrow_mut();
        match c.iter_mut().find(|e| e.0 == team_id) {
            Some(e) => {
                e.1 = key;
                e.2 = v;
            }
            None => c.push((team_id, key, v)),
        }
    });
    v
}

thread_local! {
    /// off_ball._DANGER_LEVEL: (team id, key, level)
    static DANGER_LEVEL: std::cell::RefCell<Vec<(i64, (u64, i64, u64, u64), f64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn danger_level_compute(st: &GameState, team_id: i64, own_goal_x: f64) -> f64 {
    let _prof = crate::prof::scope("off_ball::danger_level");
    let ball = st.ball.pos;
    let mut level = threat(ball, own_goal_x);
    let attackers: Vec<&Player> = opps(st, team_id).into_iter().filter(|o| !is_gk(o)).collect();
    if !attackers.is_empty() {
        let pts: Vec<V2> = attackers.iter().map(|o| o.pos).collect();
        let gaps: Vec<f64> = pts.iter().map(|p| crt::c_hypot(p[0] - ball[0], p[1] - ball[1])).collect();
        let paces = nominal_pass_speeds(BALL_FRICTION_COEFF, &gaps);
        let blockers: Vec<&Player> = st.team(team_id).players.iter().map(|&i| &st.players[i]).collect();
        let lanes = route_survival_many(ball, &pts, &paces, BALL_FRICTION_COEFF, &blockers, None, false);
        for (o, lane) in attackers.iter().zip(lanes.iter()) {
            let reach = FUNNEL_REACH_FLOOR + (1.0 - FUNNEL_REACH_FLOOR) * *lane;
            level += threat(o.pos, own_goal_x) * reach;
        }
    }
    level
}

// ---------------------------------------------------------------------------------------------------------------
// the pass in flight for him

/// `_collect_own_pass(player, state, team)`.
pub fn collect_own_pass(st: &mut GameState, m: &Mind, pi: usize) -> OffBallAction {
    let _prof = crate::prof::scope("off_ball::collect_own_pass");
    let b = st.ball.clone();
    if np_norm2(b.velocity) <= 1e-9 {
        return OffBallAction { through: true, ..OffBallAction::to(clamp_to_pitch(b.pos), true) };
    }
    if kinematics_grip() {
        if let Some(a) = timed_run(st, m, pi) {
            return a;
        }
    }
    let tid = st.players[pi].team_id;
    let attacking_goal_x = if st.team(tid).direction == 1 { RIGHT_GOAL_X } else { LEFT_GOAL_X };
    let (meet, _) = best_meeting_point(
        b.pos, b.velocity, ball_friction(&b), &st.players[pi], attacking_goal_x, &opps(st, tid), 120, b.height, b.vz, true, m,
    );
    OffBallAction { through: true, ..OffBallAction::to(clamp_to_pitch(meet), true) }
}

/// `_comes_to_ball(player, state, team)`: the pass is for him and an opponent is getting too close to it.
pub fn comes_to_ball(st: &mut GameState, m: &Mind, pi: usize) -> Option<OffBallAction> {
    let _prof = crate::prof::scope("off_ball::comes_to_ball");
    let tid = st.players[pi].team_id;
    let pid = st.players[pi].player_id;
    {
        let b = &st.ball;
        if !(COME_TO_BALL
            && b.state == BallState::InPass
            && b.owner_id.is_none()
            && b.intended_receiver_id == Some(pid)
            && b.last_toucher_team_id == Some(tid))
        {
            return None;
        }
    }
    let b = st.ball.clone();
    let friction = ball_friction(&b);
    if st.players[pi].coming_to_strike != b.struck_tick {
        let arrival = pass_arrival(&b, friction);
        let since = st.tick - b.struck_tick;
        let until = match &arrival {
            Some(a) => a.1,
            None => COME_TO_BALL_HORIZON as f64,
        };
        if !closing_on_path(b.pos, b.velocity, friction, &opps(st, tid), std::cmp::max(1, COME_TO_BALL_FROM_TICKS - since), until,
                            b.height, b.vz, m)
        {
            return None;
        }
        st.players[pi].coming_to_strike = b.struck_tick;
    }
    let p = &st.players[pi];
    let (point, _) = ball_intercept_point(b.pos, b.velocity, friction, p, 120, b.height, b.vz, control_radius(p), false);
    Some(OffBallAction { through: true, ..OffBallAction::to(clamp_to_pitch(point), true) })
}

/// `_pass_arrival(ball, friction)`: the pass point moved onto where the ball is ACTUALLY going, and in how many ticks
/// the ball gets there.  None if it has no point, has stopped or has gone past it.
pub fn pass_arrival(ball: &Ball, friction: f64) -> Option<(V2, f64)> {
    let target = ball.pass_target?;
    let speed = np_norm2(ball.velocity);
    if speed < 1e-9 {
        return None;
    }
    let direction = div(ball.velocity, speed);
    let mut along = dot2(sub(target, ball.pos), direction);
    if along <= 0.0 {
        return None;
    }
    let t_ball;
    if airborne(ball.height, ball.vz) {
        t_ball = along / speed;
    } else {
        along = py_min(along, carry_distance_default(speed, friction) * 0.98);
        t_ball = travel_ticks(speed, friction, along);
    }
    if !t_ball.is_finite() {
        return None;
    }
    Some((clamp_to_pitch(add(ball.pos, mul(direction, along))), t_ball))
}

/// `_timed_run(player, state)`: go to the pass point at the pace that arrives just before the ball.
pub fn timed_run(st: &GameState, m: &Mind, pi: usize) -> Option<OffBallAction> {
    let _prof = crate::prof::scope("off_ball::timed_run");
    let p = &st.players[pi];
    let (point, t_ball) = pass_arrival(&st.ball, ball_friction(&st.ball))?;
    let reach = control_radius(p);
    if distance(p.pos, point) <= reach {
        return Some(OffBallAction::to(point, false));
    }
    let budget = t_ball - m.vals[I_TIMED_RUN_EARLY_TICKS];
    let top = p.speed;
    let flat_out = kinematics::reach_ticks(p.pos, p.velocity, top, point, reach, None);
    if flat_out > t_ball {
        return None;
    }
    if flat_out > budget || !comfortably_ours(point, t_ball, p, &opps(st, p.team_id), m) {
        return Some(OffBallAction { through: true, ..OffBallAction::to(point, true) });
    }
    let (mut lo, mut hi) = (TIMED_RUN_MIN_SHARE * top, top);
    let pace;
    if kinematics::reach_ticks(p.pos, p.velocity, lo, point, reach, None) <= budget {
        pace = lo;
    } else {
        for _ in 0..6 {
            let mid = 0.5 * (lo + hi);
            if kinematics::reach_ticks(p.pos, p.velocity, mid, point, reach, None) <= budget {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        pace = hi;
    }
    Some(OffBallAction { pace: Some(pace), through: true, ..OffBallAction::to(point, false) })
}

// ---------------------------------------------------------------------------------------------------------------
// defending helpers that live in this half

/// `_dribbler(state, team)`: the opponent currently dribbling the ball, if any (his index).
pub fn dribbler(st: &GameState, team_id: i64) -> Option<usize> {
    let b = &st.ball;
    if b.state != BallState::InDribble || b.last_dribbler_id.is_none() {
        return None;
    }
    let i = st.idx(b.last_dribbler_id.unwrap())?;
    if st.players[i].team_id != team_id { Some(i) } else { None }
}

/// `_danger(pos, own_goal_x)`: 0 far from our goal, rising to 1 at the edge of the six-yard box.
pub fn danger(pos: V2, own_goal_x: f64) -> f64 {
    let d = crt::c_hypot(pos[0] - own_goal_x, pos[1] - GOAL_CENTER_Y);
    py_min(1.0, py_max(0.0, (DANGER_FAR - d) / (DANGER_FAR - DANGER_NEAR)))
}

/// `_shot_line_weight(pos, own_goal_x)`.
pub fn shot_line_weight(pos: V2, own_goal_x: f64) -> f64 {
    if !crate::consts::decisions_off_ball::SHOT_LINE {
        return 0.0;
    }
    let d = crt::c_hypot(pos[0] - own_goal_x, pos[1] - GOAL_CENTER_Y);
    py_min(1.0, py_max(0.0, (SHOT_LINE_FAR - d) / (SHOT_LINE_FAR - SHOT_LINE_NEAR)))
}

/// `_in_the_shot(player, state, carrier, own_goal_x, engaged)`.
pub fn in_the_shot(st: &GameState, pi: usize, carrier: usize, own_goal_x: f64, engaged: &[i64]) -> bool {
    if shot_line_weight(st.players[carrier].pos, own_goal_x) <= 0.0 {
        return false;
    }
    if !goal_side_of(&st.players[pi], &st.players[carrier], own_goal_x) {
        return false;
    }
    let me = st.players[pi].player_id;
    !engaged
        .iter()
        .filter(|&&pid| pid != me)
        .any(|&pid| goal_side_of(st.get_player(pid).expect("engaged player"), &st.players[carrier], own_goal_x))
}

/// `_should_engage(player, target, t_arrive, committed, state, pressing, carrier, own_goal_x, danger)`: go if nobody
/// already committed beats us to the contest point.
#[allow(clippy::too_many_arguments)]
pub fn should_engage(st: &GameState, m: &Mind, _pi: usize, target: V2, t_arrive: f64, committed: &[(i64, V2)], pressing: f64,
                     carrier: Option<usize>, own_goal_x: Option<f64>, danger: f64) -> bool {
    let _prof = crate::prof::scope("off_ball::should_engage");
    if t_arrive == f64::INFINITY {
        return false;
    }
    let claim_margin = m.vals[I_CLAIM_MARGIN_TICKS] * py_max(pressing, 1e-6);
    for &(pid, mate_target) in committed {
        let Some(mi) = st.idx(pid) else { continue };
        let mate = &st.players[mi];
        if mate.speed <= 1e-9 {
            continue;
        }
        if distance(mate_target, target) > CONTEST_SAME_POINT_RADIUS {
            continue;
        }
        if let (Some(c), Some(g)) = (carrier, own_goal_x) {
            let carrier = &st.players[c];
            if (danger > 0.0 || running_at_goal(carrier, g)) && !goal_side_of(mate, carrier, g) {
                continue;
            }
        }
        if tmp::eta(st, mi, target) + claim_margin < t_arrive {
            return false;
        }
    }
    true
}

/// `_running_at_goal(carrier, own_goal_x)`: is the carrier moving toward our goal at FRONT_MAN_RUN or more?
pub fn running_at_goal(carrier: &Player, own_goal_x: f64) -> bool {
    let to_goal = normalize(sub([own_goal_x, GOAL_CENTER_Y], carrier.pos));
    crate::consts::decisions_off_ball::FRONT_MAN && dot2(carrier.velocity, to_goal) * TICK_RATE as f64 >= FRONT_MAN_RUN
}

/// `_goal_side_of(defender, carrier, own_goal_x)`: is `defender` between `carrier` and our goal?
pub fn goal_side_of(defender: &Player, carrier: &Player, own_goal_x: f64) -> bool {
    let to_goal = sub([own_goal_x, GOAL_CENTER_Y], carrier.pos);
    let length = np_norm2(to_goal);
    if length < 1e-9 {
        return true;
    }
    let ahead = dot2(sub(defender.pos, carrier.pos), to_goal) / length;
    ahead > GOAL_SIDE_MIN_AHEAD
}

/// `_ball_friction(ball)`.
pub fn ball_friction(ball: &Ball) -> f64 {
    match ball.state {
        BallState::InShot => SHOT_FRICTION_COEFF,
        BallState::InDribble => DRIBBLE_FRICTION_COEFF,
        _ => BALL_FRICTION_COEFF,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// in possession: find space worth receiving in

/// `_in_possession(player, state, team, committed)`.
pub fn in_possession(st: &mut GameState, ctx: &mut Ctx, m: &Mind, pi: usize, committed: &[(i64, V2)]) -> OffBallAction {
    let _prof = crate::prof::scope("off_ball::in_possession");
    let tid = st.players[pi].team_id;
    let pid = st.players[pi].player_id;
    let direction = st.team(tid).direction;
    let attacking_goal_x = if direction == 1 { RIGHT_GOAL_X } else { LEFT_GOAL_X };
    let ball_pos = st.ball.pos;

    let carrier = ball_owner(st);
    let support = match carrier {
        Some(c) => support_need(best_pass_safety(st, &st.players[c])),
        None => 1.0,
    };
    let roaming = roaming_bias(&st.players[pi], st.team(tid));
    let just_passed = tmp::just_passed_safely(st, pi);

    let mut anchor = shape_anchor(st, pi, ball_pos, true);
    // On the shoulder of the last defender (SHOULDER_SHARE, 0 in the engine).
    let shoulder = m.vals[I_SHOULDER_SHARE];
    if shoulder > 0.0 && pos_letter(&st.players[pi]) == b'F' && tmp::we_have_the_ball(st, tid) {
        let ahead = (onside_limit(st, st.team(tid), None) - anchor[0]) * direction as f64 - SHOULDER_GAP_M;
        if ahead > 0.0 {
            anchor = clamp_to_pitch(add(anchor, [direction as f64 * ahead * shoulder, 0.0]));
        }
    }
    // Called forward by the carrier: move the ANCHOR upfield.
    if st.players[pi].attack_call.as_ref().is_some_and(|c| c.spot.is_some()) {
        let mut call = st.players[pi].attack_call.take().unwrap();
        let t = crate::signals::run_target_now(st, pi, &mut call);
        st.players[pi].attack_call = Some(call);
        anchor = clamp_to_pitch(t);
    } else if st.players[pi].attack_call.is_some() {
        anchor = clamp_to_pitch(add(anchor, [direction as f64 * ATTACK_RUN_RANGE, 0.0]));
    }
    // Tempo: midfielders and forwards run ahead of the ball (high) or come short (low).
    let tempo = if crate::consts::decisions_off_ball::TEMPO_RUNS { tempo_bias(&st.players[pi], st.team(tid)) } else { 1.0 };
    if tempo != 1.0 && matches!(pos_letter(&st.players[pi]), b'M' | b'F') {
        anchor = clamp_to_pitch(add(anchor, [direction as f64 * TEMPO_RUN_M * crt::log2(tempo), 0.0]));
    }
    // Come in to SUPPORT the carrier.
    let carrier_is_me = carrier.is_some_and(|c| st.players[c].player_id == pid);
    if !carrier_is_me {
        anchor = support_anchor(anchor, ball_pos, ball_pressure(st, tid));
    }
    // Attack the box.
    let (box_level, box_roles_v) = box_roles(st, ctx, tid);
    let box_spot = claimed_of(&box_roles_v, pid);
    if let Some(mut spot) = box_spot {
        let hold = m.vals[I_BOX_HOLD_OFF];
        if hold > 0.0 && !cross_is_on(st, ctx, tid) {
            spot = sub(spot, [direction as f64 * hold, 0.0]);
        }
        anchor = clamp_to_pitch(add(anchor, mul(sub(spot, anchor), box_level)));
    }
    let mut carrier_pressure = 0.0;
    if !carrier_is_me {
        carrier_pressure = ball_pressure(st, tid);
    }
    let one_two = if just_passed { one_two_bias(&st.players[pi], st.team(tid)) } else { 0.0 };
    let compactness = compactness_bias(&st.players[pi], st.team(tid));

    // A player looking for a pass checks himself against the last defender (only while our side has the ball).
    let onside_x = if tmp::we_have_the_ball(st, tid) { Some(onside_limit(st, st.team(tid), None)) } else { None };

    let mut points = candidate_points(st.players[pi].pos, anchor, roaming);
    if let Some(ox) = onside_x {
        points = points.into_iter().map(|pt| tmp::hold_onside(pt, ox, direction)).collect();
    }

    // The whole scoring in one go (fb_core support_spot): his times, the passes, the lanes, the choice.
    let p = &st.players[pi];
    let opponents = opps(st, tid);
    let movers: Vec<&Player> = opponents.iter().copied().filter(|o| o.speed >= 1e-9).collect();
    let everyone: Vec<V2> = opponents.iter().map(|o| o.pos).collect();
    let mates: Vec<V2> =
        teammates_of(st, p).iter().map(|q| claimed_of(committed, q.player_id).unwrap_or(q.pos)).collect();
    let face = kinematics::face_of(p);
    let me = [p.pos[0], p.pos[1], p.velocity[0], p.velocity[1], py_max(p.speed, 1e-9)];
    let sigma = leash_sigma(p, 1.0, roaming, compactness);
    let spacing_radius = tmp::spacing_radius(st, pi);
    let onside_all = onside_limit(st, st.team(tid), None);
    let best = support_spot(
        &points, me, face, &movers, BALL_FRICTION_COEFF, &everyone, &mates, move_context(p), ball_pos, anchor,
        attacking_goal_x, direction as f64, sigma, spacing_radius, carrier_pressure, box_level, support, one_two,
        onside_all, p.last_off_ball_target,
    );
    let best_target = if best < 0 { anchor } else { points[best as usize] };
    chosen_spot(st, ctx, m, pi, best_target)
}

/// `_chosen_spot(player, state, team, target, fresh)`.
pub fn chosen_spot(st: &mut GameState, ctx: &Ctx, m: &Mind, pi: usize, target: V2) -> OffBallAction {
    let _prof = crate::prof::scope("off_ball::chosen_spot");
    st.players[pi].last_off_ball_target = Some(target);
    // kinematics.GRIP is on in both configurations
    if ctx.cfg.smooth_pace {
        return paced(target, support_share(st, m, pi, target));
    }
    OffBallAction::to(target, support_sprint(st, m, pi, target))
}

/// `_move_context(player)`: context_multiplier for a run into each zone, in fb_core's order.
pub fn move_context(p: &Player) -> [f64; 6] {
    use crate::zones::Zone::*;
    let mut out = [0.0; 6];
    for (k, z) in [AttackingCentral, AttackingWing, MidfieldCentral, MidfieldWing, DefensiveCentral, DefensiveWing]
        .iter()
        .enumerate()
    {
        out[k] = context_multiplier(z.value(), p.position.name(), &p.tactical, "move");
    }
    out
}

/// `_support_share(player, state, team, target)`: `_support_sprint` made smooth (FB_SMOOTH_PACE).
pub fn support_share(st: &GameState, m: &Mind, pi: usize, target: V2) -> f64 {
    let p = &st.players[pi];
    let team = st.team(p.team_id);
    let tempo = if crate::consts::decisions_off_ball::TEMPO_RUNS { tempo_bias(p, team) } else { 1.0 };
    let d = distance(p.pos, target);
    let far = ramp(d, m.vals[I_SUPPORT_SPRINT_GAP] / tempo, PACE_BAND_M);
    let line = offside_line(st, team);
    let beyond = (target[0] - line) * team.direction as f64;
    let behind = ramp(beyond, -SUPPORT_BEHIND_MARGIN, PACE_BAND_M) * ramp(d, 4.0, PACE_BAND_M);
    py_max(far, behind)
}

/// `_support_sprint(player, state, team, target)`.
pub fn support_sprint(st: &GameState, m: &Mind, pi: usize, target: V2) -> bool {
    let p = &st.players[pi];
    let team = st.team(p.team_id);
    let tempo = if crate::consts::decisions_off_ball::TEMPO_RUNS { tempo_bias(p, team) } else { 1.0 };
    if distance(p.pos, target) > m.vals[I_SUPPORT_SPRINT_GAP] / tempo {
        return true;
    }
    let line = offside_line(st, team);
    let beyond = (target[0] - line) * team.direction as f64;
    beyond > -SUPPORT_BEHIND_MARGIN && distance(p.pos, target) > 4.0
}

/// `_candidate_points(player, anchor, roaming)`: the anchor, then ring samples around the player.
pub fn candidate_points(pos: V2, anchor: V2, roaming: f64) -> Vec<V2> {
    let units = ring_units();
    let pitch_max = [PITCH_LENGTH, PITCH_WIDTH];
    let mut out = vec![anchor];
    for radius in OFFBALL_RING_RADII {
        let k = radius * roaming;
        for u in units.iter() {
            let r = [pos[0] + u[0] * k, pos[1] + u[1] * k];
            out.push([np_minimum(np_maximum(r[0], 0.0), pitch_max[0]), np_minimum(np_maximum(r[1], 0.0), pitch_max[1])]);
        }
    }
    out
}

/// `_ring_units()`.
pub fn ring_units() -> Vec<V2> {
    static U: std::sync::OnceLock<Vec<V2>> = std::sync::OnceLock::new();
    U.get_or_init(|| {
        (0..OFFBALL_RING_POINTS)
            .map(|i| {
                let a = 2.0 * std::f64::consts::PI * i as f64 / OFFBALL_RING_POINTS as f64;
                [crt::cos(a), crt::sin(a)]
            })
            .collect()
    })
    .clone()
}

// ---- fb_core's support_spot (the scoring `_in_possession` hands to the kernel under FB_RUST=1) ------------------

/// fb_core `Tuning::position_value`: NOTE its grouping `VALUE_W_SHOT * base * visibility` (not value.py's).
#[inline]
fn fc_goal_angle(x: f64, y: f64, goal_x: f64) -> f64 {
    let (tx, ty) = (goal_x - x, GOAL_TOP_Y - y);
    let (bx, by) = (goal_x - x, GOAL_BOTTOM_Y - y);
    let n_top = (tx * tx + ty * ty).sqrt();
    let n_bottom = (bx * bx + by * by).sqrt();
    if n_top < 1e-9 || n_bottom < 1e-9 {
        return std::f64::consts::PI;
    }
    crt::acos(((tx * bx + ty * by) / (n_top * n_bottom)).clamp(-1.0, 1.0))
}

#[inline]
fn fc_position_value(x: f64, y: f64, goal_x: f64) -> f64 {
    let (dx, dy) = (goal_x - x, GOAL_CENTER_Y - y);
    let dist = (dx * dx + dy * dy).sqrt();
    let z = (dist - SHOT_VALUE_D0) / SHOT_VALUE_K;
    let base = if z > 700.0 { 0.0 } else { 1.0 / (1.0 + crt::exp(z)) };
    let visibility = crt::pow((fc_goal_angle(x, y, goal_x) / crate::consts::decisions_value::P_REFERENCE_ANGLE).min(1.0),
                              SHOT_VALUE_ANGLE_POWER);
    let own_goal_x = PITCH_LENGTH - goal_x;
    let progress = ((x - own_goal_x).abs() / PITCH_LENGTH).clamp(0.0, 1.0);
    VALUE_W_SHOT * base * visibility + (1.0 - VALUE_W_SHOT) * crt::pow(progress, VALUE_PROGRESSION_POWER)
}

/// fb_core `Tuning::nominal_pass_speed`.
#[inline]
fn fc_nominal_pass_speed(friction: f64, dist: f64) -> f64 {
    if dist <= 0.0 {
        return PASS_SPEED_MIN;
    }
    let ticks = PASS_TICKS_BASE + PASS_TICKS_PER_M * dist;
    let arrival = if ticks <= 0.0 { 0.0 } else { dist / ticks + friction * (ticks + 1.0) / 2.0 };
    arrival.max(PASS_SPEED_MIN)
}

/// fb_core `Tuning::zone`: an index into the context table.
#[inline]
fn fc_zone(x: f64, y: f64, goal_x: f64) -> usize {
    let third = PITCH_LENGTH / 3.0;
    let progress = (x - (PITCH_LENGTH - goal_x)).abs();
    let wing = usize::from((y - GOAL_CENTER_Y).abs() > ZONE_CENTRAL_HALF_WIDTH);
    if progress >= 2.0 * third {
        wing
    } else if progress >= third {
        2 + wing
    } else {
        4 + wing
    }
}

/// fb_core `Tuning::in_their_box`.
#[inline]
fn fc_in_their_box(x: f64, y: f64, direction: f64) -> bool {
    let up = if direction == 1.0 { x } else { PITCH_LENGTH - x };
    up >= PITCH_LENGTH - PENALTY_AREA_DEPTH && PENALTY_AREA_TOP <= y && y <= PENALTY_AREA_BOTTOM
}

/// fb_core `Reach.support_spot`: the index of the best candidate spot (the first of equal bests), or -1.
/// `me` = [x, y, vx, vy, top speed]; `movers`: the opponents who can move (`_opponent_arrays`); `everyone`: every
/// opponent's position (the space term).
#[allow(clippy::too_many_arguments)]
pub fn support_spot(points: &[V2], me: [f64; 5], me_facing: Option<V2>, movers: &[&Player], friction: f64, everyone: &[V2],
                    mates: &[V2], context: [f64; 6], ball: V2, anchor: V2, goal_x: f64, direction: f64, sigma: f64,
                    spacing_radius: f64, carrier_pressure: f64, box_level: f64, support: f64, one_two: f64, onside: f64,
                    last: Option<V2>) -> i64 {
    let _prof = crate::prof::scope("off_ball::support_spot");
    let table = kinematics::grip_table().expect("grip table not set");
    let lo = LaneOpps::new(movers);
    let [px, py_, vx, vy, speed] = me;
    // The lane (the race for the pass to this spot) is the expensive part. It enters the score as one factor
    // `receivable` in [RECEIVABILITY_FLOOR, 1]; every other factor is >= 0. So the score with receivable = 1 is an
    // exact upper bound (rounding is monotone), and a spot whose bound cannot beat the best so far (strictly) is
    // skipped without its lane: the same choice, bit for bit, as scoring every spot (speed, 2026-11-30).
    // the lane to a spot, or None when `cut` gave up on it (see interception::lane_one_cut)
    let lane_at = |x: f64, y: f64, cut: Option<&dyn Fn(f64) -> bool>| -> Option<f64> {
        let _prof = crate::prof::scope("off_ball::support_spot.lane");
        let (ox, oy) = (x - px, y - py_);
        let arrive = match me_facing {
            Some([fx, fy]) => kinematics::solve_faced(table, ox, oy, vx, vy, speed, 0.0, fx, fy),
            None => kinematics::solve_grip(table, ox, oy, vx, vy, speed, 0.0),
        };
        let gap = crt::c_hypot(x - ball[0], y - ball[1]);
        let pace = fc_nominal_pass_speed(friction, gap);
        if movers.is_empty() {
            Some(1.0)
        } else {
            crate::interception::lane_one_cut(table, &lo, ball[0], ball[1], x, y, pace, arrive, friction, false, true, cut)
        }
    };
    // The answer is the FIRST spot of the highest score (the kernel scans in order and keeps a strictly better one).
    // So the spots may be tried in any order, as long as a spot of equal score and lower index still wins: they are
    // tried best cheap bound first, which finds a strong spot early and lets the bounds skip most lanes (speed,
    // 2026-11-30: the same choice bit for bit).
    struct Cheap {
        value: f64,
        to_ball: f64,
        support_term: f64,
        ctxf: f64,
        gauss: f64,
        one_two_f: Option<f64>,
        sticky: bool,
        bound: f64, // +inf when no cheap bound holds
    }
    // A cheap upper bound: receivable, space, spacing and the offside fade are each <= 1 (space and spacing only
    // while their exponents are >= 0, checked here), the rest is known now. The bound is a product in another order
    // than the score, so it is used with a margin far wider than any rounding difference.
    let exps_ok = carrier_pressure * 1.0 <= 1.0 && box_level <= 1.0 && SPACING_SOFTNESS >= 0.0
        && TEAMMATE_SPACING_FLOOR <= 1.0 && OFFSIDE_MIN_FACTOR <= 1.0;
    let cheap: Vec<Cheap> = points
        .iter()
        .map(|&[x, y]| {
            let value = fc_position_value(x, y, goal_x);
            let to_ball = crt::c_hypot(x - ball[0], y - ball[1]);
            let proximity = 1.0 - (to_ball / SUPPORT_RANGE).min(1.0);
            let support_term = 1.0 + SUPPORT_MAX_BONUS * support * proximity;
            let leash = crt::c_hypot(x - anchor[0], y - anchor[1]) / sigma;
            let ctxf = context[fc_zone(x, y, goal_x)];
            let gauss = crt::exp(-(leash * leash));
            let one_two_f = if one_two != 0.0 {
                if to_ball < ONE_TWO_STANDOFF {
                    Some(ONE_TWO_CROWD_PENALTY)
                } else {
                    let near = 1.0 - (to_ball / ONE_TWO_SUPPORT_RANGE).min(1.0);
                    Some(1.0 + (one_two - 1.0 + ONE_TWO_PULL_BASE) * near)
                }
            } else {
                None
            };
            let sticky = match last {
                Some([lx, ly]) => crt::c_hypot(x - lx, y - ly) < 2.0,
                None => false,
            };
            let cheap_ok = exps_ok && value >= 0.0 && ctxf >= 0.0 && gauss >= 0.0 && support_term >= 0.0
                && one_two_f.map_or(true, |f| f >= 0.0);
            let mut bound = f64::INFINITY;
            if cheap_ok {
                let mut c = value * ctxf * gauss * support_term;
                if let Some(f) = one_two_f {
                    c *= f;
                }
                if sticky {
                    c *= 1.0 + STICKY_BONUS;
                }
                if !c.is_nan() {
                    bound = c * (1.0 + 1e-9);
                }
            }
            Cheap { value, to_ball, support_term, ctxf, gauss, one_two_f, sticky, bound }
        })
        .collect();
    let mut order: Vec<usize> = (0..points.len()).collect();
    order.sort_by(|&a, &b| cheap[b].bound.partial_cmp(&cheap[a].bound).unwrap().then(a.cmp(&b)));
    // would a spot with index i and score s replace the best so far?
    let wins = |s: f64, i: usize, best: i64, best_score: f64| s > best_score || (s == best_score && (i as i64) < best);
    let (mut best, mut best_score) = (-1i64, -1.0f64);
    for i in order {
        let (x, y) = (points[i][0], points[i][1]);
        let Cheap { value, to_ball, support_term, ctxf, gauss, one_two_f, sticky, bound } = cheap[i];
        if best_score > 0.0 && bound < best_score {
            break; // sorted: no later spot can reach the best either
        }
        let nearest = everyone.iter().map(|o| crt::c_hypot(x - o[0], y - o[1])).fold(f64::INFINITY, f64::min);
        let mut space = if everyone.is_empty() { 1.0 } else { (nearest / SPACE_RADIUS).min(1.0) };
        if carrier_pressure > 0.0 {
            let near_ball = 1.0 - (to_ball / COMPACT_REACH).min(1.0);
            space = crt::pow(space, 1.0 - carrier_pressure * near_ball);
        }
        if box_level > 0.0 && fc_in_their_box(x, y, direction) {
            space = crt::pow(space, 1.0 - box_level);
        }
        let mut crowded = 1.0f64;
        for mate in mates {
            let gap = crt::c_hypot(x - mate[0], y - mate[1]);
            if gap < spacing_radius {
                crowded = crowded.min(gap / spacing_radius);
            }
        }
        let spacing = crt::pow(crowded.max(TEAMMATE_SPACING_FLOOR), SPACING_SOFTNESS);
        let over = (x - onside) * direction;
        let offside_f = if over > 0.0 {
            let fade = (1.0 - over / OFFSIDE_FADE_DISTANCE).max(0.0);
            Some(OFFSIDE_MIN_FACTOR + (1.0 - OFFSIDE_MIN_FACTOR) * fade)
        } else {
            None
        };
        // the score, in the kernel's order of multiplication, for a given receivability
        let score_with = |receivable: f64| -> f64 {
            let mut score = value * receivable * ctxf * gauss;
            score *= spacing;
            if let Some(f) = one_two_f {
                score *= f;
            }
            score *= space * support_term;
            if let Some(f) = offside_f {
                score *= f;
            }
            if sticky {
                score *= 1.0 + STICKY_BONUS;
            }
            score
        };
        let factors_nonneg = value >= 0.0 && ctxf >= 0.0 && gauss >= 0.0 && spacing >= 0.0
            && one_two_f.map_or(true, |f| f >= 0.0) && space * support_term >= 0.0 && offside_f.map_or(true, |f| f >= 0.0);
        if factors_nonneg {
            // exact: the score with receivable = 1 bounds it (all factors >= 0, rounding monotone); a NaN bound
            // means a NaN score, which never wins
            if !wins(score_with(1.0), i, best, best_score) {
                continue;
            }
        }
        // With every factor >= 0 the score falls as the worst risk grows: once the worst so far already loses, the
        // spot loses (the lane is not finished; speed, 2026-11-30).
        let loses = |w: f64| -> bool {
            let r = if w >= 1.0 { 0.0 } else { 1.0 - w };
            !wins(score_with(r.max(RECEIVABILITY_FLOOR)), i, best, best_score)
        };
        let Some(lane) = lane_at(x, y, if factors_nonneg { Some(&loses) } else { None }) else {
            continue;
        };
        let receivable = lane.max(RECEIVABILITY_FLOOR);
        let score = score_with(receivable);
        if wins(score, i, best, best_score) {
            best_score = score;
            best = i as i64;
        }
    }
    best
}

// ---------------------------------------------------------------------------------------------------------------
// shape

/// `press_lane_share(aggression)`: (1 - log2(aggression)) / 2.
pub fn press_lane_share(aggression: f64) -> f64 {
    0.5 * (1.0 - crt::log2(aggression))
}

/// `_best_outlet(carrier, state, attacking_goal_x)`: where the carrier's likeliest pass goes.
pub fn best_outlet(st: &GameState, carrier: usize, attacking_goal_x: f64) -> Option<V2> {
    let key = (crate::off_ball_def::state_id(), st.tick, st.players[carrier].player_id);
    if let Some(v) = BEST_OUTLET.with(|c| c.borrow().filter(|e| e.0 == key).map(|e| e.1)) {
        return v;
    }
    let v = best_outlet_compute(st, carrier, attacking_goal_x);
    BEST_OUTLET.with(|c| *c.borrow_mut() = Some((key, v)));
    v
}

thread_local! {
    /// off_ball._BEST_OUTLET: one entry keyed by (id(state), tick, carrier id)
    static BEST_OUTLET: std::cell::RefCell<Option<((u64, i64, i64), Option<V2>)>> = const { std::cell::RefCell::new(None) };
}

fn best_outlet_compute(st: &GameState, carrier: usize, attacking_goal_x: f64) -> Option<V2> {
    let _prof = crate::prof::scope("off_ball::best_outlet");
    let c = &st.players[carrier];
    let mates: Vec<&Player> =
        teammates_of(st, c).into_iter().filter(|m| !is_gk(m) && distance(m.pos, c.pos) >= MIN_PASS_DIST).collect();
    if mates.is_empty() {
        return None;
    }
    let pts: Vec<V2> = mates.iter().map(|m| m.pos).collect();
    let gaps: Vec<f64> = pts.iter().map(|p| crt::c_hypot(p[0] - c.pos[0], p[1] - c.pos[1])).collect();
    let paces = nominal_pass_speeds(BALL_FRICTION_COEFF, &gaps);
    let lanes = route_survival_many(c.pos, &pts, &paces, BALL_FRICTION_COEFF, &opps(st, c.team_id), None, false);
    let mut best = 0usize;
    let mut best_w = lanes[0] * position_value(pts[0], attacking_goal_x);
    for k in 1..pts.len() {
        let w = lanes[k] * position_value(pts[k], attacking_goal_x);
        if w > best_w {
            best_w = w;
            best = k;
        }
    }
    Some(pts[best])
}

/// `_press_lane_spot(player, carrier, state, attacking_goal_x)`: the nearest point to him on the lane from the
/// carrier to his best outlet, at least PRESS_LANE_MIN_M out from the carrier.  None if he has no outlet.
pub fn press_lane_spot(st: &GameState, pi: usize, carrier: usize, attacking_goal_x: f64) -> Option<V2> {
    let _prof = crate::prof::scope("off_ball::press_lane_spot");
    let outlet = best_outlet(st, carrier, attacking_goal_x)?;
    let (p, c) = (&st.players[pi], &st.players[carrier]);
    let lane = sub(outlet, c.pos);
    let length = np_norm2(lane);
    let unit = div(lane, py_max(length, 1e-9));
    let along = dot2(sub(p.pos, c.pos), unit);
    Some(add(c.pos, mul(unit, py_min(length, py_max(PRESS_LANE_MIN_M, along)))))
}

/// `_hold_outside_box(player, state, team, goal_x)`: where to wait while the keeper has it.
pub fn hold_outside_box(st: &mut GameState, ctx: &mut Ctx, m: &Mind, pi: usize, goal_x: f64) -> V2 {
    let _prof = crate::prof::scope("off_ball::hold_outside_box");
    let target = hold_shape(st, ctx, m, pi, 1.0, None).target_pos;
    if !crate::physics::in_penalty_area(target, goal_x) {
        return target;
    }
    retreat_from_box_point(target, goal_x)
}

/// `_retreat_from_box_point(pos, goal_x)`: the nearest point outside the area to `pos`.
pub fn retreat_from_box_point(pos: V2, goal_x: f64) -> V2 {
    let edge_x = if goal_x < PITCH_LENGTH / 2.0 {
        goal_x + PENALTY_AREA_DEPTH + BOX_CLEARANCE
    } else {
        goal_x - PENALTY_AREA_DEPTH - BOX_CLEARANCE
    };
    let out_x = (pos[0] - edge_x).abs();
    let top_gap = (pos[1] - (PENALTY_AREA_TOP - BOX_CLEARANCE)).abs();
    let bottom_gap = (pos[1] - (PENALTY_AREA_BOTTOM + BOX_CLEARANCE)).abs();
    if out_x <= py_min(top_gap, bottom_gap) {
        return clamp_to_pitch([edge_x, pos[1]]);
    }
    if top_gap <= bottom_gap {
        return clamp_to_pitch([pos[0], PENALTY_AREA_TOP - BOX_CLEARANCE]);
    }
    clamp_to_pitch([pos[0], PENALTY_AREA_BOTTOM + BOX_CLEARANCE])
}

/// `_retreat_from_box(player, goal_x)`: where to stand when the keeper has the ball, or None if already clear.
pub fn retreat_from_box(player: &Player, goal_x: f64) -> Option<V2> {
    if !crate::physics::in_penalty_area(player.pos, goal_x) {
        return None;
    }
    Some(retreat_from_box_point(player.pos, goal_x))
}

/// `_ball_pressure(state, team)` (`_ball_pressure_compute`): how pressed our ball is: 0 free, 1 with an opponent on it.
pub fn ball_pressure(st: &GameState, team_id: i64) -> f64 {
    let _prof = crate::prof::scope("off_ball::ball_pressure");
    let mut nearest = f64::INFINITY;
    for o in opps(st, team_id) {
        let d = distance(o.pos, st.ball.pos);
        if d < nearest {
            nearest = d;
        }
    }
    py_min(1.0, py_max(0.0, (COMPACT_PRESSURE_FAR - nearest) / COMPACT_PRESSURE_FAR))
}

/// `_support_anchor(anchor, ball_pos, pressure)`: pull an in-possession station toward the support ring.
pub fn support_anchor(anchor: V2, ball_pos: V2, pressure: f64) -> V2 {
    let offset = sub(anchor, ball_pos);
    let d = np_norm2(offset);
    if d <= COMPACT_SUPPORT_DISTANCE {
        return anchor;
    }
    let reach = py_min(1.0, py_max(0.0, (COMPACT_REACH - d) / (COMPACT_REACH - COMPACT_FULL)));
    let pull = reach * (COMPACT_BASE_PULL + COMPACT_PRESSURE_PULL * pressure);
    let ring = add(ball_pos, mul(div(offset, d), COMPACT_SUPPORT_DISTANCE));
    clamp_to_pitch(add(anchor, mul(sub(ring, anchor), py_min(1.0, pull))))
}

/// `_shape_anchor(player, ball, team, state)`: the assigned position, slid toward the ball -- and never offside.
/// `with_state`: whether Python's `state` argument is given (depth shift and the onside hold).
pub fn shape_anchor(st: &GameState, pi: usize, ball_pos: V2, with_state: bool) -> V2 {
    let _prof = crate::prof::scope("off_ball::shape_anchor");
    let player = &st.players[pi];
    let team = st.team(player.team_id);
    let follow = COMPACT_SLIDE_NEUTRAL * py_pow(compactness_bias(player, team), COMPACT_SLIDE_GAIN);
    let slide_x = (ball_pos[0] - PITCH_LENGTH / 2.0) * py_min(0.95, SHAPE_BLOCK_SLIDE_X * follow);
    let slide_y = (ball_pos[1] - PITCH_WIDTH / 2.0) * py_min(0.95, SHAPE_BLOCK_SLIDE_Y * follow);
    let mut anchor = clamp_to_pitch(add(player.assigned_pos, [slide_x, slide_y]));
    if with_state {
        let level = if tmp::we_have_the_ball(st, team.team_id) { crate::depth::offensive(team) } else { crate::depth::defensive(team) };
        let dx = crate::depth::station_shift(player, team, level);
        if dx != 0.0 {
            anchor = clamp_to_pitch(add(anchor, [dx, 0.0]));
        }
        anchor = tmp::hold_onside(anchor, onside_limit(st, team, None), team.direction);
    }
    anchor
}

/// `_shape_factor(point, anchor, player, pressing, roaming, compactness)`: the Gaussian leash.
pub fn shape_factor(point: V2, anchor: V2, player: &Player, pressing: f64, roaming: f64, compactness: f64) -> f64 {
    let sigma = leash_sigma(player, pressing, roaming, compactness);
    let q = distance(point, anchor) / sigma;
    crt::exp(-py_pow(q, 2.0))
}

/// `_leash_sigma(player, pressing, roaming, compactness)`.
pub fn leash_sigma(player: &Player, pressing: f64, roaming: f64, compactness: f64) -> f64 {
    let mut sigma = role_leash(player.position) * tactical_leash(&player.tactical);
    sigma *= pressing * roaming;
    sigma *= py_pow(compactness, -COMPACT_LEASH_GAIN);
    sigma
}

/// `_hold_shape(player, state, team, pressing, committed)`: return toward station.
pub fn hold_shape(st: &mut GameState, ctx: &mut Ctx, m: &Mind, pi: usize, pressing: f64,
                  committed: Option<&[(i64, V2)]>) -> OffBallAction {
    let _prof = crate::prof::scope("off_ball::hold_shape");
    let (anchor, recovering) = crate::off_ball_def::zone_centre(st, ctx, m, pi, pressing);
    let anchor = tmp::spread_from_teammates(anchor, st, pi, committed.unwrap_or(&[]));
    let d = distance(st.players[pi].pos, anchor);
    let cut = if recovering { RECOVER_SPRINT_GAP } else { 10.0 };
    if ctx.cfg.smooth_pace {
        return paced(anchor, ramp(d, cut, PACE_BAND_M));
    }
    OffBallAction::to(anchor, d > cut)
}

// ---------------------------------------------------------------------------------------------------------------
// temporary copies of the other half's small helpers

pub mod tmp {
    use super::*;

    /// temporary copy of off_ball._shot_threatens: replace at merge
    pub fn shot_threatens(ball: &Ball, own_goal_x: f64) -> bool {
        (own_goal_x - ball.pos[0]) * ball.velocity[0] > 0.0
    }

    /// temporary copy of off_ball._intercept_action: replace at merge
    pub fn intercept_action(player: &Player, ball: &Ball) -> Option<OffBallAction> {
        let ball_dir = normalize(ball.velocity);
        if np_norm2(ball_dir) < 1e-9 {
            return None;
        }
        let proj = dot2(sub(player.pos, ball.pos), ball_dir);
        if proj <= 0.0 {
            return None;
        }
        Some(OffBallAction::to(clamp_to_pitch(add(ball.pos, mul(ball_dir, proj))), true))
    }

    /// temporary copy of off_ball._we_have_the_ball: replace at merge
    pub fn we_have_the_ball(st: &GameState, team_id: i64) -> bool {
        match ball_owner(st) {
            Some(o) => st.players[o].team_id == team_id,
            None => st.ball.last_toucher_team_id == Some(team_id),
        }
    }

    /// temporary copy of off_ball._hold_onside: replace at merge
    pub fn hold_onside(point: V2, onside_x: f64, direction: i64) -> V2 {
        if (point[0] - onside_x) * direction as f64 <= 0.0 {
            return point;
        }
        [onside_x, point[1]]
    }

    /// temporary copy of off_ball._spacing_radius: replace at merge
    pub fn spacing_radius(st: &GameState, pi: usize) -> f64 {
        let p = &st.players[pi];
        TEAMMATE_SPACING_RADIUS / compactness_bias(p, st.team(p.team_id))
    }

    /// temporary copy of off_ball._spread_from_teammates: replace at merge
    pub fn spread_from_teammates(target: V2, st: &GameState, pi: usize, committed: &[(i64, V2)]) -> V2 {
        let player = &st.players[pi];
        let mut target = target;
        let radius = spacing_radius(st, pi);
        for &(pid, spot) in committed {
            let mut offset = sub(target, spot);
            let mut gap = crt::c_hypot(offset[0], offset[1]);
            if gap >= radius {
                continue;
            }
            if gap < 1e-6 {
                let sign = if player.player_id > pid { 1.0 } else { -1.0 };
                offset = [0.0, sign];
                gap = 1.0;
            }
            let push = (radius - gap) * TEAMMATE_SPREAD_STRENGTH;
            target = add(target, mul(div(offset, gap), push));
        }
        clamp_to_pitch(target)
    }

    /// temporary copy of off_ball._eta: replace at merge
    pub fn eta(st: &GameState, pi: usize, point: V2) -> f64 {
        let p = &st.players[pi];
        kinematics::reach_ticks(p.pos, p.velocity, p.speed, point, 0.0, kinematics::face_if(p, kinematics::foresight(None, None)))
    }

    /// temporary copy of off_ball._eta_to_ball: replace at merge
    pub fn eta_to_ball(st: &GameState, pi: usize) -> f64 {
        let p = &st.players[pi];
        kinematics::reach_ticks(p.pos, p.velocity, p.speed, st.ball.pos, 0.0, None)
    }

    /// temporary copy of candidates._in_cross_zone: replace at merge
    pub fn in_cross_zone(st: &mut GameState, ctx: &Ctx, pi: usize, team_id: i64) -> bool {
        let direction = st.team(team_id).direction;
        let mt = mind::of(st, team_id, Some(pi), ctx.mind_ball, false);
        let p = &st.players[pi];
        let up = if direction == 1 { p.pos[0] } else { PITCH_LENGTH - p.pos[0] };
        up >= mt.vals[I_CROSS_FROM] && (p.pos[1] - PITCH_WIDTH / 2.0).abs() >= CROSS_WIDE
    }

    /// temporary copy of off_ball._teammate_is_favourite: replace at merge
    pub fn teammate_is_favourite(st: &GameState, pi: usize) -> bool {
        let p = &st.players[pi];
        let mut ours = f64::INFINITY;
        for mate in teammates_of(st, p) {
            if mate.speed <= 1e-9 {
                continue;
            }
            let mi = st.idx(mate.player_id).unwrap();
            ours = py_min(ours, eta_to_ball(st, mi));
        }
        let mut theirs = f64::INFINITY;
        for o in opps(st, p.team_id) {
            if o.speed <= 1e-9 {
                continue;
            }
            let oi = st.idx(o.player_id).unwrap();
            theirs = py_min(theirs, eta_to_ball(st, oi));
        }
        ours + ONE_TWO_SAFETY_TICKS < theirs
    }

    /// temporary copy of off_ball._just_passed_safely: replace at merge
    pub fn just_passed_safely(st: &GameState, pi: usize) -> bool {
        let ball = &st.ball;
        let p = &st.players[pi];
        if ball.last_passer_id != Some(p.player_id) {
            return false;
        }
        if (st.tick - ball.last_pass_tick) as f64 > ONE_TWO_WINDOW_TICKS {
            return false;
        }
        if ball.owner_id.is_some() {
            return false;
        }
        teammate_is_favourite(st, pi)
    }

    /// temporary copy of off_ball.ball_progression: replace at merge
    pub fn ball_progression(ball: &Ball, direction: i64) -> f64 {
        ball.velocity[0] * direction as f64
    }

    /// temporary copy of off_ball._breaking_forward: replace at merge
    pub fn breaking_forward(ball: &Ball, direction: i64) -> f64 {
        let rate = ball_progression(ball, direction);
        if rate <= ATTACK_CALL_MIN_RATE {
            return 0.0;
        }
        let span = py_max(1e-6, ATTACK_CALL_FULL_RATE - ATTACK_CALL_MIN_RATE);
        py_min(1.0, (rate - ATTACK_CALL_MIN_RATE) / span)
    }

    /// temporary copy of off_ball._our_ball_in_flight: replace at merge
    pub fn our_ball_in_flight(st: &GameState, pi: usize) -> bool {
        let ball = &st.ball;
        if ball.last_toucher_team_id != Some(st.players[pi].team_id) {
            return false;
        }
        if crt::c_hypot(ball.velocity[0], ball.velocity[1]) < 1e-6 {
            return false;
        }
        teammate_is_favourite(st, pi)
    }

    /// temporary copy of off_ball._is_our_best_collector: replace at merge
    pub fn is_our_best_collector(st: &GameState, pi: usize, at: Option<V2>) -> bool {
        let p = &st.players[pi];
        if p.speed <= 1e-9 {
            return false;
        }
        let taker_id = st.ball.restart_taker_id;
        if taker_id == Some(p.player_id) {
            return false;
        }
        let eta_of = |q: usize| match at {
            None => eta_to_ball(st, q),
            Some(t) => eta(st, q, t),
        };
        let mine = eta_of(pi);
        for mate in teammates_of(st, p) {
            if mate.speed <= 1e-9 || Some(mate.player_id) == taker_id {
                continue;
            }
            if eta_of(st.idx(mate.player_id).unwrap()) < mine {
                return false;
            }
        }
        true
    }

    /// temporary copy of off_ball._can_win_the_ball: replace at merge
    pub fn can_win_the_ball(st: &GameState, pi: usize) -> bool {
        let p = &st.players[pi];
        if p.speed <= 1e-9 {
            return false;
        }
        let mine = eta_to_ball(st, pi);
        for o in opps(st, p.team_id) {
            if o.speed <= 1e-9 {
                continue;
            }
            if eta_to_ball(st, st.idx(o.player_id).unwrap()) < mine {
                return false;
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------------------------------------------
// twins (parity checks): `w` is a loaded state (`fe.w_load(canon)`); players by their index, lists of players too.

fn act_dict<'py>(py: Python<'py>, a: &OffBallAction) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("on", false)?;
    d.set_item("target_pos", PyList::new(py, a.target_pos)?)?;
    d.set_item("sprint", a.sprint)?;
    d.set_item("pace", a.pace)?;
    d.set_item("through", a.through)?;
    d.set_item("dive", a.dive)?;
    d.set_item("press_velocity", a.press_velocity.map(|v| v.to_vec()))?;
    d.set_item("marking_id", a.marking_id)?;
    d.set_item("sprint_share", a.sprint_share)?;
    Ok(d)
}

fn opt_act<'py>(py: Python<'py>, a: Option<OffBallAction>) -> PyResult<Option<Bound<'py, PyDict>>> {
    a.map(|a| act_dict(py, &a)).transpose()
}

fn new_ctx(w: &WState, cfg: &str) -> PyResult<Ctx> {
    let c = crate::config::Config::by_name(cfg).ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("config {cfg}")))?;
    let mut ctx = Ctx::new(c);
    ctx.mind_ball = Some(w.st.ball.pos);
    Ok(ctx)
}

/// `_mind.enter(team, player)`.
fn enter(w: &mut WState, ctx: &Ctx, pi: usize) -> std::sync::Arc<Mind> {
    let tid = w.st.players[pi].team_id;
    mind::of(&mut w.st, tid, Some(pi), ctx.mind_ball, true)
}

fn ps<'a>(st: &'a GameState, idx: &[usize]) -> Vec<&'a Player> {
    idx.iter().map(|&i| &st.players[i]).collect()
}

#[pyfunction]
fn ob_ramp(x: f64, cut: f64, band: f64) -> f64 {
    ramp(x, cut, band)
}
#[pyfunction]
fn ob_paced<'py>(py: Python<'py>, target: V2, share: f64) -> PyResult<Bound<'py, PyDict>> {
    act_dict(py, &paced(target, share))
}
/// off_ball_decision(player, state, committed): (the action, ) -- the state after is `ob_dump(w)`.
#[pyfunction]
fn ob_off_ball_decision<'py>(py: Python<'py>, mut w: PyRefMut<WState>, cfg: &str, pi: usize, committed: Vec<(i64, V2)>)
                             -> PyResult<Bound<'py, PyDict>> {
    let mut ctx = new_ctx(&w, cfg)?;
    let a = off_ball_decision(&mut w.st, &mut ctx, pi, &committed);
    act_dict(py, &a)
}
#[pyfunction]
fn ob_dump<'py>(py: Python<'py>, w: PyRef<WState>) -> PyResult<Bound<'py, PyDict>> {
    crate::bridge::dump(py, &w.st)
}
/// box_slots for the mind of player `pi` (his decider's mind).
#[pyfunction]
fn ob_box_slots(mut w: PyRefMut<WState>, pi: usize) -> Vec<(String, f64, f64, f64)> {
    let ctx = Ctx::new(crate::config::Config::league());
    let m = enter(&mut w, &ctx, pi);
    box_slots(&m).into_iter().map(|(r, d, a, b)| (r.to_string(), d, a, b)).collect()
}
#[pyfunction]
fn ob_box_spot_weight(mut w: PyRefMut<WState>, pi: usize, point: V2, ball_y: f64) -> f64 {
    let ctx = Ctx::new(crate::config::Config::league());
    let m = enter(&mut w, &ctx, pi);
    let dir = w.st.team(w.st.players[pi].team_id).direction;
    box_spot_weight(point, dir, ball_y, &m)
}
#[pyfunction]
fn ob_cross_is_on(mut w: PyRefMut<WState>, cfg: &str, team_id: i64) -> PyResult<bool> {
    let ctx = new_ctx(&w, cfg)?;
    Ok(cross_is_on(&mut w.st, &ctx, team_id))
}
#[pyfunction]
fn ob_box_roles(mut w: PyRefMut<WState>, cfg: &str, team_id: i64) -> PyResult<(f64, Vec<(i64, V2)>)> {
    let ctx = new_ctx(&w, cfg)?;
    Ok(box_roles(&mut w.st, &ctx, team_id))
}
#[pyfunction]
fn ob_in_their_box(point: V2, direction: i64) -> bool {
    in_their_box(point, direction)
}
#[pyfunction]
fn ob_danger_level(w: PyRef<WState>, team_id: i64, own_goal_x: f64) -> f64 {
    danger_level(&w.st, team_id, own_goal_x)
}
#[pyfunction]
fn ob_collect_own_pass<'py>(py: Python<'py>, mut w: PyRefMut<WState>, cfg: &str, pi: usize) -> PyResult<Bound<'py, PyDict>> {
    let ctx = new_ctx(&w, cfg)?;
    let m = enter(&mut w, &ctx, pi);
    act_dict(py, &collect_own_pass(&mut w.st, &m, pi))
}
#[pyfunction]
fn ob_comes_to_ball<'py>(py: Python<'py>, mut w: PyRefMut<WState>, cfg: &str, pi: usize) -> PyResult<Option<Bound<'py, PyDict>>> {
    let ctx = new_ctx(&w, cfg)?;
    let m = enter(&mut w, &ctx, pi);
    opt_act(py, comes_to_ball(&mut w.st, &m, pi))
}
#[pyfunction]
fn ob_pass_arrival(w: PyRef<WState>, friction: f64) -> Option<(V2, f64)> {
    pass_arrival(&w.st.ball, friction)
}
#[pyfunction]
fn ob_timed_run<'py>(py: Python<'py>, mut w: PyRefMut<WState>, cfg: &str, pi: usize) -> PyResult<Option<Bound<'py, PyDict>>> {
    let ctx = new_ctx(&w, cfg)?;
    let m = enter(&mut w, &ctx, pi);
    opt_act(py, timed_run(&w.st, &m, pi))
}
#[pyfunction]
fn ob_dribbler(w: PyRef<WState>, team_id: i64) -> Option<usize> {
    dribbler(&w.st, team_id)
}
#[pyfunction]
fn ob_danger(pos: V2, own_goal_x: f64) -> f64 {
    danger(pos, own_goal_x)
}
#[pyfunction]
fn ob_shot_line_weight(pos: V2, own_goal_x: f64) -> f64 {
    shot_line_weight(pos, own_goal_x)
}
#[pyfunction]
fn ob_in_the_shot(w: PyRef<WState>, pi: usize, carrier: usize, own_goal_x: f64, engaged: Vec<i64>) -> bool {
    in_the_shot(&w.st, pi, carrier, own_goal_x, &engaged)
}
#[pyfunction]
#[pyo3(signature = (w, cfg, pi, target, t_arrive, committed, pressing=1.0, carrier=None, own_goal_x=None, danger=0.0))]
#[allow(clippy::too_many_arguments)]
fn ob_should_engage(mut w: PyRefMut<WState>, cfg: &str, pi: usize, target: V2, t_arrive: f64, committed: Vec<(i64, V2)>,
                    pressing: f64, carrier: Option<usize>, own_goal_x: Option<f64>, danger: f64) -> PyResult<bool> {
    let ctx = new_ctx(&w, cfg)?;
    let m = enter(&mut w, &ctx, pi);
    Ok(should_engage(&w.st, &m, pi, target, t_arrive, &committed, pressing, carrier, own_goal_x, danger))
}
#[pyfunction]
fn ob_running_at_goal(w: PyRef<WState>, carrier: usize, own_goal_x: f64) -> bool {
    running_at_goal(&w.st.players[carrier], own_goal_x)
}
#[pyfunction]
fn ob_goal_side_of(w: PyRef<WState>, defender: usize, carrier: usize, own_goal_x: f64) -> bool {
    goal_side_of(&w.st.players[defender], &w.st.players[carrier], own_goal_x)
}
#[pyfunction]
fn ob_ball_friction(w: PyRef<WState>) -> f64 {
    ball_friction(&w.st.ball)
}
#[pyfunction]
fn ob_in_possession<'py>(py: Python<'py>, mut w: PyRefMut<WState>, cfg: &str, pi: usize, committed: Vec<(i64, V2)>)
                         -> PyResult<Bound<'py, PyDict>> {
    let mut ctx = new_ctx(&w, cfg)?;
    let m = enter(&mut w, &ctx, pi);
    act_dict(py, &in_possession(&mut w.st, &mut ctx, &m, pi, &committed))
}
#[pyfunction]
fn ob_chosen_spot<'py>(py: Python<'py>, mut w: PyRefMut<WState>, cfg: &str, pi: usize, target: V2) -> PyResult<Bound<'py, PyDict>> {
    let ctx = new_ctx(&w, cfg)?;
    let m = enter(&mut w, &ctx, pi);
    act_dict(py, &chosen_spot(&mut w.st, &ctx, &m, pi, target))
}
#[pyfunction]
fn ob_move_context(w: PyRef<WState>, pi: usize) -> Vec<f64> {
    move_context(&w.st.players[pi]).to_vec()
}
#[pyfunction]
fn ob_support_share(mut w: PyRefMut<WState>, cfg: &str, pi: usize, target: V2) -> PyResult<f64> {
    let ctx = new_ctx(&w, cfg)?;
    let m = enter(&mut w, &ctx, pi);
    Ok(support_share(&w.st, &m, pi, target))
}
#[pyfunction]
fn ob_support_sprint(mut w: PyRefMut<WState>, cfg: &str, pi: usize, target: V2) -> PyResult<bool> {
    let ctx = new_ctx(&w, cfg)?;
    let m = enter(&mut w, &ctx, pi);
    Ok(support_sprint(&w.st, &m, pi, target))
}
#[pyfunction]
fn ob_candidate_points(pos: V2, anchor: V2, roaming: f64) -> Vec<V2> {
    candidate_points(pos, anchor, roaming)
}
#[pyfunction]
fn ob_ring_units() -> Vec<V2> {
    ring_units()
}
/// The scoring `_in_possession` hands to fb_core: index of the best spot.  `movers`: indices of the opponents who can move.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn ob_support_spot(w: PyRef<WState>, points: Vec<V2>, pi: usize, movers: Vec<usize>, opponents: Vec<usize>, mates: Vec<V2>,
                   context: [f64; 6], ball: V2, anchor: V2, goal_x: f64, direction: f64, sigma: f64, spacing_radius: f64,
                   carrier_pressure: f64, box_level: f64, support: f64, one_two: f64, onside: f64, last: Option<V2>) -> i64 {
    let p = &w.st.players[pi];
    let me = [p.pos[0], p.pos[1], p.velocity[0], p.velocity[1], py_max(p.speed, 1e-9)];
    let every: Vec<V2> = opponents.iter().map(|&i| w.st.players[i].pos).collect();
    support_spot(&points, me, kinematics::face_of(p), &ps(&w.st, &movers), BALL_FRICTION_COEFF, &every, &mates, context, ball,
                 anchor, goal_x, direction, sigma, spacing_radius, carrier_pressure, box_level, support, one_two, onside, last)
}
#[pyfunction]
fn ob_press_lane_share(aggression: f64) -> f64 {
    press_lane_share(aggression)
}
#[pyfunction]
fn ob_best_outlet(w: PyRef<WState>, carrier: usize, attacking_goal_x: f64) -> Option<V2> {
    best_outlet(&w.st, carrier, attacking_goal_x)
}
#[pyfunction]
fn ob_press_lane_spot(w: PyRef<WState>, pi: usize, carrier: usize, attacking_goal_x: f64) -> Option<V2> {
    press_lane_spot(&w.st, pi, carrier, attacking_goal_x)
}
#[pyfunction]
fn ob_retreat_from_box_point(pos: V2, goal_x: f64) -> V2 {
    retreat_from_box_point(pos, goal_x)
}
#[pyfunction]
fn ob_retreat_from_box(w: PyRef<WState>, pi: usize, goal_x: f64) -> Option<V2> {
    retreat_from_box(&w.st.players[pi], goal_x)
}
#[pyfunction]
fn ob_ball_pressure(w: PyRef<WState>, team_id: i64) -> f64 {
    ball_pressure(&w.st, team_id)
}
#[pyfunction]
fn ob_support_anchor(anchor: V2, ball_pos: V2, pressure: f64) -> V2 {
    support_anchor(anchor, ball_pos, pressure)
}
#[pyfunction]
fn ob_shape_anchor(w: PyRef<WState>, pi: usize, with_state: bool) -> V2 {
    shape_anchor(&w.st, pi, w.st.ball.pos, with_state)
}
#[pyfunction]
fn ob_shape_factor(w: PyRef<WState>, point: V2, anchor: V2, pi: usize, pressing: f64, roaming: f64, compactness: f64) -> f64 {
    shape_factor(point, anchor, &w.st.players[pi], pressing, roaming, compactness)
}
#[pyfunction]
fn ob_leash_sigma(w: PyRef<WState>, pi: usize, pressing: f64, roaming: f64, compactness: f64) -> f64 {
    leash_sigma(&w.st.players[pi], pressing, roaming, compactness)
}
/// temporary copies' twins
#[pyfunction]
#[pyo3(signature = (w, cfg, pi, pressing=1.0, committed=None))]
fn ob_hold_shape<'py>(py: Python<'py>, mut w: PyRefMut<WState>, cfg: &str, pi: usize, pressing: f64,
                      committed: Option<Vec<(i64, V2)>>) -> PyResult<Bound<'py, PyDict>> {
    let mut ctx = new_ctx(&w, cfg)?;
    let m = enter(&mut w, &ctx, pi);
    act_dict(py, &hold_shape(&mut w.st, &mut ctx, &m, pi, pressing, committed.as_deref()))
}
#[pyfunction]
fn ob_hold_outside_box(mut w: PyRefMut<WState>, cfg: &str, pi: usize, goal_x: f64) -> PyResult<V2> {
    let mut ctx = new_ctx(&w, cfg)?;
    let m = enter(&mut w, &ctx, pi);
    Ok(hold_outside_box(&mut w.st, &mut ctx, &m, pi, goal_x))
}
#[pyfunction]
fn ob_tmp_we_have_the_ball(w: PyRef<WState>, team_id: i64) -> bool {
    tmp::we_have_the_ball(&w.st, team_id)
}
#[pyfunction]
fn ob_tmp_just_passed_safely(w: PyRef<WState>, pi: usize) -> bool {
    tmp::just_passed_safely(&w.st, pi)
}
#[pyfunction]
fn ob_tmp_breaking_forward(w: PyRef<WState>, direction: i64) -> f64 {
    tmp::breaking_forward(&w.st.ball, direction)
}
#[pyfunction]
fn ob_tmp_our_ball_in_flight(w: PyRef<WState>, pi: usize) -> bool {
    tmp::our_ball_in_flight(&w.st, pi)
}
#[pyfunction]
fn ob_tmp_is_our_best_collector(w: PyRef<WState>, pi: usize, at: Option<V2>) -> bool {
    tmp::is_our_best_collector(&w.st, pi, at)
}
#[pyfunction]
fn ob_tmp_can_win_the_ball(w: PyRef<WState>, pi: usize) -> bool {
    tmp::can_win_the_ball(&w.st, pi)
}
#[pyfunction]
fn ob_tmp_eta(w: PyRef<WState>, pi: usize, point: V2) -> f64 {
    tmp::eta(&w.st, pi, point)
}
#[pyfunction]
fn ob_tmp_eta_to_ball(w: PyRef<WState>, pi: usize) -> f64 {
    tmp::eta_to_ball(&w.st, pi)
}
#[pyfunction]
fn ob_tmp_spread_from_teammates(w: PyRef<WState>, target: V2, pi: usize, committed: Vec<(i64, V2)>) -> V2 {
    tmp::spread_from_teammates(target, &w.st, pi, &committed)
}
#[pyfunction]
fn ob_tmp_hold_onside(point: V2, onside_x: f64, direction: i64) -> V2 {
    tmp::hold_onside(point, onside_x, direction)
}
#[pyfunction]
fn ob_tmp_intercept_action<'py>(py: Python<'py>, w: PyRef<WState>, pi: usize) -> PyResult<Option<Bound<'py, PyDict>>> {
    opt_act(py, tmp::intercept_action(&w.st.players[pi], &w.st.ball))
}
#[pyfunction]
fn ob_tmp_shot_threatens(w: PyRef<WState>, own_goal_x: f64) -> bool {
    tmp::shot_threatens(&w.st.ball, own_goal_x)
}
#[pyfunction]
fn ob_tmp_in_cross_zone(mut w: PyRefMut<WState>, cfg: &str, pi: usize) -> PyResult<bool> {
    let ctx = new_ctx(&w, cfg)?;
    let tid = w.st.players[pi].team_id;
    Ok(tmp::in_cross_zone(&mut w.st, &ctx, pi, tid))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    macro_rules! add {
        ($($f:ident),* $(,)?) => { $( m.add_function(wrap_pyfunction!($f, m)?)?; )* };
    }
    add!(
        ob_ramp, ob_paced, ob_off_ball_decision, ob_dump, ob_box_slots, ob_box_spot_weight, ob_cross_is_on, ob_box_roles,
        ob_in_their_box, ob_danger_level, ob_collect_own_pass, ob_comes_to_ball, ob_pass_arrival, ob_timed_run, ob_dribbler,
        ob_danger, ob_shot_line_weight, ob_in_the_shot, ob_should_engage, ob_running_at_goal, ob_goal_side_of,
        ob_ball_friction, ob_hold_shape, ob_hold_outside_box, ob_in_possession, ob_chosen_spot, ob_move_context, ob_support_share, ob_support_sprint,
        ob_candidate_points, ob_ring_units, ob_support_spot, ob_press_lane_share, ob_best_outlet, ob_press_lane_spot,
        ob_retreat_from_box_point, ob_retreat_from_box, ob_ball_pressure, ob_support_anchor, ob_shape_anchor,
        ob_shape_factor, ob_leash_sigma, ob_tmp_we_have_the_ball, ob_tmp_just_passed_safely, ob_tmp_breaking_forward,
        ob_tmp_our_ball_in_flight, ob_tmp_is_our_best_collector, ob_tmp_can_win_the_ball, ob_tmp_eta, ob_tmp_eta_to_ball,
        ob_tmp_spread_from_teammates, ob_tmp_hold_onside, ob_tmp_intercept_action, ob_tmp_shot_threatens,
        ob_tmp_in_cross_zone,
    );
    Ok(())
}

/// perception.rs: a decider with a view of his own (reaction time) gets fresh per-tick answers (Python clears
/// off_ball._DANGER_LEVEL and _BEST_OUTLET, among others).
pub fn forget_tick_caches() {
    DANGER_LEVEL.with(|c| c.borrow_mut().clear());
    BEST_OUTLET.with(|c| *c.borrow_mut() = None);
}
