//! game_loop.py: the tick.  Phase 1 (WP11): the APPLY phase -- everything after the players have decided --
//! line for line, with the decisions given (recorded from Python, or later from the Rust decisions).

use crate::actions::{Action, OffBallAction, OnBallAction, OnKind};
use crate::config::Ctx;
use crate::consts::constants::*;
use crate::consts::kinematics::{FACING, GATHER, KICK_RUN, TURN_BRAKE};
use crate::kinematics as K;
use crate::models::{BallState, GameState, Position, TurnAim};
use crate::num::*;
use crate::physics;

/// _tiebreak_rank: a match-specific shuffle of player ids, made once (per_match luck) and kept on the state.
pub fn tiebreak_rank(st: &mut GameState, ctx: &mut Ctx) -> Vec<(i64, i64)> {
    if let Some(r) = &st.tiebreak_rank {
        return r.clone();
    }
    let ids: Vec<i64> = st.players.iter().map(|p| p.player_id).collect();
    let order = ctx.luck.per_match(st, "tiebreak_order").permutation(ids.len());
    let r: Vec<(i64, i64)> = ids.iter().enumerate().map(|(i, &pid)| (pid, order[i])).collect();
    st.tiebreak_rank = Some(r.clone());
    r
}

/// _decision_order: players by how soon they reach the ball, ties by the match's tie-break rank.
pub fn decision_order(st: &mut GameState, ctx: &mut Ctx) -> Vec<usize> {
    let rank = tiebreak_rank(st, ctx);
    let movers: Vec<usize> = (0..st.players.len()).filter(|&i| st.players[i].speed > 1e-9).collect();
    let mut eta = vec![f64::INFINITY; st.players.len()];
    if !movers.is_empty() {
        let pos: Vec<V2> = movers.iter().map(|&i| st.players[i].pos).collect();
        let vel: Vec<V2> = movers.iter().map(|&i| st.players[i].velocity).collect();
        let top: Vec<f64> = movers.iter().map(|&i| st.players[i].speed).collect();
        let point = vec![st.ball.pos; movers.len()];
        let reach = vec![0.0; movers.len()];
        let t = K::reach_ticks_many(&pos, &vel, &top, &point, &reach, None);
        for (k, &i) in movers.iter().enumerate() {
            eta[i] = t[k];
        }
    }
    let rank_of = |i: usize| rank.iter().find(|(p, _)| *p == st.players[i].player_id).map(|x| x.1).unwrap();
    let mut order: Vec<usize> = (0..st.players.len()).collect();
    order.sort_by(|&a, &b| {
        eta[a].partial_cmp(&eta[b]).unwrap_or(std::cmp::Ordering::Equal).then(rank_of(a).cmp(&rank_of(b)))
    });
    order
}

/// mind.begin_tick: the tick, where the ball is, and who has just won or lost it.
pub fn mind_begin_tick(st: &mut GameState, ctx: &mut Ctx) {
    ctx.mind_ball = Some(st.ball.pos);
    st.mind_ball = Some(st.ball.pos);
    let mut holder = st.ball.last_toucher_team_id;
    if let Some(o) = st.ball.owner_id {
        if let Some(p) = st.get_player(o) {
            holder = Some(p.team_id);
        }
    }
    let before = st.possession_team_id;
    if holder.is_none() || holder == before {
        return;
    }
    let live = before.is_some() && st.restart_pause <= 0 && st.restart_setup.is_none() && !st.kickoff_pending;
    let now = st.tick;
    for t in [&mut st.home, &mut st.away] {
        t.in_possession = Some(t.team_id) == holder;
        if t.in_possession {
            t.won_tick = if live { now } else { crate::mind::LONG_AGO };
        } else {
            t.lost_tick = if live { now } else { crate::mind::LONG_AGO };
        }
    }
    st.possession_team_id = holder;
}

// ---- movement -----------------------------------------------------------------------------------------------------

/// _cap: his running pace off the ball.
fn cap(speed: f64, a: &OffBallAction) -> f64 {
    match a.sprint_share {
        None => {
            if a.sprint { speed } else { speed * JOG_SHARE }
        }
        Some(share) => speed * (JOG_SHARE + (1.0 - JOG_SHARE) * share),
    }
}

/// _at_his_feet: where an owned ball is this tick (under GATHER, on its way to his feet).
pub fn at_his_feet(ball: V2, feet: V2) -> V2 {
    if !GATHER {
        return feet;
    }
    let gap = sub(feet, ball);
    let d = crt::c_hypot(gap[0], gap[1]);
    if d <= BALL_GATHER_PER_TICK {
        return feet;
    }
    add(ball, mul(gap, BALL_GATHER_PER_TICK / d))
}

/// _turn: his facing turned toward `look` as far as his speed allows.
fn turn(st: &mut GameState, i: usize, look: Option<V2>) {
    let p = &mut st.players[i];
    let (Some(look), Some(f)) = (look, p.facing) else { return };
    let speed = crt::c_hypot(p.velocity[0], p.velocity[1]);
    p.facing = Some(K::turn_toward(f, look, K::turn_rate(speed, p.speed)));
}

/// _off_ball_look: where a player off the ball turns to face.
fn off_ball_look(st: &mut GameState, ctx: &mut Ctx, i: usize, desired: V2) -> Option<V2> {
    let p = &st.players[i];
    if crt::c_hypot(desired[0], desired[1]) > FACE_RUN_SHARE * p.speed {
        return Some(desired);
    }
    let to_ball = sub(st.ball.pos, p.pos);
    if crt::c_hypot(to_ball[0], to_ball[1]) < 1e-6 {
        return p.facing;
    }
    if st.ball.owner_id.is_none() && st.ball.intended_receiver_id == Some(p.player_id) && p.position != Position::GK {
        let tid = p.team_id;
        let forward = [st.team(tid).direction as f64, 0.0];
        let off = K::angle_off(to_ball, forward);
        if off > 1e-6 {
            let m = crate::mind::of(st, tid, Some(i), ctx.mind_ball, false);
            return Some(K::turn_toward(to_ball, forward, py_min(off, m.get(crate::mind::c("RECEIVE_OPEN_RAD")))));
        }
    }
    Some(to_ball)
}

/// _target_motion: how far his target moved since last tick, if it moved rather than jumped.
fn target_motion(prev: Option<V2>, speed: f64, target: V2) -> Option<V2> {
    let prev = prev?;
    let moved = sub(target, prev);
    if crt::c_hypot(moved[0], moved[1]) > TARGET_MOTION_MAX * speed {
        return None;
    }
    Some(moved)
}

/// _apply_player_movement (under FB_INERTIA, on in both configurations): _apply_inertial_movement.
pub fn apply_player_movement(st: &mut GameState, ctx: &mut Ctx, i: usize, action: &Action) {
    assert!(crate::consts::kinematics::INERTIA, "movement without FB_INERTIA is not ported");
    match action {
        Action::On(a) => {
            let p = &mut st.players[i];
            p.prev_move_target = None;
            let zero = [0.0, 0.0];
            if a.action_type == OnKind::Hold && a.r#move.is_some() {
                let mut mv = a.r#move.unwrap();
                if FACING {
                    mv = K::facing_cap(mv, p.facing, p.speed);
                }
                p.velocity = K::step_velocity(p.velocity, mv, p.speed);
                p.pos = add(p.pos, p.velocity);
            } else if a.action_type == OnKind::Hold && GATHER && a.face.is_some() {
                assert!(TURN_BRAKE, "turning with the ball without TURN_BRAKE is not ported");
                let carry = K::turn_brake_desired(p.facing.expect("facing"), p.velocity, p.speed);
                p.velocity = K::step_velocity(p.velocity, carry, p.speed);
                p.pos = add(p.pos, p.velocity);
            } else if matches!(a.action_type, OnKind::Hold | OnKind::Control) && GATHER {
                p.velocity = K::step_velocity(p.velocity, zero, p.speed);
                p.pos = add(p.pos, p.velocity);
            } else if a.action_type == OnKind::Hold {
                p.velocity = K::step_velocity(p.velocity, zero, p.speed);
            } else if KICK_RUN && matches!(a.action_type, OnKind::Pass | OnKind::Shot) {
                p.pos = add(p.pos, p.velocity);
                return;
            }
            if FACING {
                let look = if a.face.is_some() {
                    a.face
                } else if a.action_type == OnKind::Hold {
                    a.r#move
                } else {
                    Some(a.velocity)
                };
                turn(st, i, look);
            }
        }
        Action::Off(a) => {
            let target = a.target_pos;
            if a.dive {
                let p = &mut st.players[i];
                let offset = sub(target, p.pos);
                let dist = np_norm2(offset);
                let step = py_min(dist, a.pace.unwrap_or(p.speed));
                p.velocity = if dist > 1e-9 { mul(div(offset, dist), step) } else { [0.0, 0.0] };
                p.pos = add(p.pos, p.velocity);
                p.prev_move_target = None;
                return;
            }
            let (pos, vel, speed, prev) = {
                let p = &st.players[i];
                (p.pos, p.velocity, p.speed, p.prev_move_target)
            };
            let mut desired = if let Some(pace) = a.pace {
                K::pursuit_velocity(pos, vel, target, pace, crate::interception::control_radius(&st.players[i]))
            } else if a.through {
                K::pursuit_velocity(pos, vel, target, speed, crate::interception::control_radius(&st.players[i]))
            } else if a.press_velocity.is_some() {
                K::desired_velocity(pos, target, cap(speed, a), true, a.press_velocity, PRESS_ARRIVE_TAUS)
            } else {
                K::desired_velocity(pos, target, cap(speed, a), true, target_motion(prev, speed, target), ARRIVE_TAUS)
            };
            st.players[i].prev_move_target = Some(target);
            let mut look = None;
            if FACING {
                look = off_ball_look(st, ctx, i, desired);
                let p = &st.players[i];
                desired = K::facing_cap(desired, p.facing, p.speed);
            }
            let p = &mut st.players[i];
            p.velocity = K::step_velocity(p.velocity, desired, p.speed);
            p.pos = add(p.pos, p.velocity);
            if look.is_some() {
                turn(st, i, look);
            }
        }
    }
}

// ---- the kick, its errors and the first touch -------------------------------------------------------------------

#[inline]
fn rotate(v: V2, angle: f64) -> V2 {
    let (c, s) = (crt::cos(angle), crt::sin(angle));
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

#[inline]
fn quality(skill: f64) -> f64 {
    py_min(1.0, py_max(0.0, skill / 100.0))
}

fn lift_error(st: &mut GameState, ctx: &mut Ctx, i: usize, vz: f64) -> f64 {
    let q = quality(st.players[i].shooting);
    let pid = st.players[i].player_id;
    vz * py_max(0.0, 1.0 + ctx.luck.normal(st, "shot_lift", pid, 0.0, SHOT_LIFT_ERROR_MAX * (1.0 - q)))
}

fn curl_error(st: &mut GameState, ctx: &mut Ctx, i: usize, curl: f64) -> f64 {
    let q = quality(st.players[i].shooting);
    let pid = st.players[i].player_id;
    curl * (1.0 + ctx.luck.normal(st, "shot_curl", pid, 0.0, SHOT_CURL_ERROR_MAX * (1.0 - q)))
}

/// _apply_execution_error: the delivery turned by a skill-scaled random angle (and a lofted ball's length).
fn apply_execution_error(st: &mut GameState, ctx: &mut Ctx, velocity: V2, kind: OnKind, i: usize, lofted: bool) -> V2 {
    let (skill, max_err) = match kind {
        OnKind::Pass => (st.players[i].passing, PASS_ERROR_MAX_RAD),
        OnKind::Shot => (st.players[i].shooting, SHOT_ERROR_MAX_RAD),
        _ => return velocity,
    };
    let q = quality(skill);
    let mut sigma = max_err * (1.0 - q);
    if st.players[i].first_touch_speed > 0.0 {
        sigma *= crate::control::strike_error_factor(&st.players[i], Some(velocity));
        if st.aerial {
            // The graded touch: never more precise than the touch at that pace and turn (control.strike_floor).
            sigma = py_max(sigma, crate::control::strike_floor(&st.players[i], Some(velocity), true));
        }
    }
    if lofted {
        sigma *= LOFT_ANGLE_ERROR_GAIN;
    }
    if sigma <= 0.0 {
        return velocity;
    }
    let pid = st.players[i].player_id;
    let mut out = rotate(velocity, ctx.luck.normal(st, "kick_dir", pid, 0.0, sigma));
    if lofted {
        out = mul(out, py_max(0.5, 1.0 + ctx.luck.normal(st, "loft_range", pid, 0.0, LOFT_RANGE_ERROR_MAX * (1.0 - q))));
    }
    out
}

fn touch_physics(st: &GameState, i: usize) -> bool {
    crate::control::physics_for(st.players[i].team_id)
}

fn jump_now(st: &mut GameState, ctx: &mut Ctx, i: usize, way: Option<V2>) -> f64 {
    let j = crate::control::pending_jump_g(&st.players[i], 1.0, st.aerial, way);
    if j <= 0.0 {
        return 0.0;
    }
    if ctx.cfg.dice2 {
        return j;
    }
    let pid = st.players[i].player_id;
    j * py_max(0.0, 1.0 + ctx.luck.normal(st, "touch_jump", pid, 0.0, TOUCH_JUMP_NOISE))
}

fn speed_for_roll(dist: f64) -> f64 {
    let f = DRIBBLE_FRICTION_COEFF;
    if dist <= 0.0 {
        return 0.0;
    }
    (f + (f * f + 8.0 * f * dist).sqrt()) / 2.0
}

/// _first_touch_kick: the ball off a first touch of a fast ball he plays on: (velocity, extra touch length).
fn first_touch_kick(st: &mut GameState, ctx: &mut Ctx, a: &OnBallAction, i: usize) -> (V2, Option<f64>) {
    let v = a.velocity;
    match a.action_type {
        OnKind::Dribble => {
            let s = crt::c_hypot(v[0], v[1]);
            if s < 1e-9 {
                return (v, None);
            }
            let graded = st.aerial;
            let j = jump_now(st, ctx, i, if graded { Some(v) } else { None });
            let sd = if graded {
                let p = &st.players[i];
                crate::control::graded_aim_sd(p.first_touch_speed, p, p.first_touch_height > 0.0)
            } else {
                TOUCH_AIM_ERROR
            };
            let pid = st.players[i].player_id;
            let out = mul(rotate(v, ctx.luck.normal(st, "touch_aim_dribble", pid, 0.0, sd)), (s + j) / s);
            let touch = match a.touch {
                Some(t) if t != 0.0 => t,
                _ => DRIBBLE_NUDGE as f64,
            };
            (out, Some(crate::control::touch_jump_extra(&st.players[i], touch, s, j)))
        }
        OnKind::Pass | OnKind::Shot => {
            let u = crate::control::incoming_relative(&st.players[i]);
            let tid = st.players[i].team_id;
            let read = crate::mind::of(st, tid, Some(i), ctx.mind_ball, false).get(crate::mind::c("JUDGE_AIM_OFF"));
            if crate::control::heads_it(&st.players[i], st.aerial) {
                // A header: the bounce off his head, not his foot (constants HEAD_*; GameState.aerial).
                return (crate::control::redirect_with(u, crate::control::aim_off(u, v, read), crate::consts::constants::HEAD_REBOUND), None);
            }
            (crate::control::redirect(u, crate::control::aim_off(u, v, read)), None)
        }
        _ => (v, None),
    }
}

/// _tame: he tames the fast ball he has pending (TOUCH_PHYSICS).
fn tame(st: &mut GameState, ctx: &mut Ctx, i: usize, direction: V2) {
    let graded = st.aerial;
    let mut j = if graded { 0.0 } else { jump_now(st, ctx, i, None) };
    let nd = crt::c_hypot(direction[0], direction[1]);
    let mut d = if nd < 1e-9 {
        match st.players[i].facing {
            Some(f) if crt::c_hypot(f[0], f[1]) > 1e-9 => div(f, crt::c_hypot(f[0], f[1])),
            _ => [1.0, 0.0],
        }
    } else {
        div(direction, nd)
    };
    let pid = st.players[i].player_id;
    let mut sd = TOUCH_AIM_ERROR;
    if graded {
        // The graded touch: the aim error grows with the pace, and the jump depends on the way it goes.
        let p = &st.players[i];
        sd = crate::control::graded_aim_sd(p.first_touch_speed, p, p.first_touch_height > 0.0);
    }
    d = rotate(d, ctx.luck.normal(st, "touch_aim", pid, 0.0, sd));
    if graded {
        j = jump_now(st, ctx, i, Some(d));
    }
    {
        let p = &mut st.players[i];
        p.first_touch_speed = 0.0;
        p.first_touch_velocity = None;
        p.first_touch_height = 0.0;
    }
    let roll = crate::control::roll_distance(j);
    let start = at_his_feet(st.ball.pos, st.players[i].pos);
    if roll <= CAPTURE_RADIUS {
        st.ball.pos = start;
        return;
    }
    let nudge = CAPTURE_RADIUS + 0.1;
    st.ball_prev_pos = None;
    let (ppos, pvel, tid) = (st.players[i].pos, st.players[i].velocity, st.players[i].team_id);
    let tick = st.tick;
    st.players[i].has_ball = false;
    let b = &mut st.ball;
    b.pos = add(start, mul(d, nudge));
    b.velocity = add(pvel, mul(d, speed_for_roll(roll - nudge)));
    b.vz = 0.0;
    b.height = 0.0;
    b.curl = 0.0;
    b.state = BallState::InDribble;
    b.owner_id = None;
    b.is_cross = false;
    b.to_runner = false;
    b.intended_receiver_id = None;
    b.last_toucher_team_id = Some(tid);
    b.no_capture_id = Some(pid);
    b.no_capture_until = tick + KICK_LOCKOUT_TICKS;
    b.struck_from = Some(b.pos);
    b.struck_tick = tick;
    b.struck_error = None;
    if b.cross_team_id != Some(tid) {
        b.cross_team_id = None;
    }
    b.last_shooter_id = None;
    b.last_passer_id = None;
    b.last_dribbler_id = Some(pid);
    let t = j / DRIBBLE_FRICTION_COEFF;
    b.dribble_meet = Some(add(add(ppos, mul(pvel, t)), mul(d, roll)));
    b.dribble_meet_tick = tick + py_round(py_max(DRIBBLE_TOUCH_INTERVAL as f64, t)) as i64;
    if graded {
        // Out of his reach under the graded touch: a loose ball, both sides race for it.
        b.state = BallState::InPass;
        b.last_dribbler_id = None;
    }
}

/// _loose_touch: a fraction of the incoming pace, knocked off its line; he cannot retouch it for a while.
fn loose_touch(st: &mut GameState, ctx: &mut Ctx, i: usize, incoming: V2) {
    let pid = st.players[i].player_id;
    let spread = ctx.luck.uniform(st, "miscontrol", pid, -MISCONTROL_SPREAD, MISCONTROL_SPREAD);
    let loose = mul(rotate(incoming, spread), MISCONTROL_RESTITUTION);
    let n = np_norm2(loose);
    st.ball_prev_pos = None;
    st.players[i].has_ball = false;
    let (ppos, tid, tick) = (st.players[i].pos, st.players[i].team_id, st.tick);
    let b = &mut st.ball;
    b.owner_id = None;
    b.velocity = loose;
    b.state = if n > 1e-9 { BallState::InPass } else { BallState::Stationary };
    b.last_toucher_team_id = Some(tid);
    b.last_passer_id = None;
    b.intended_receiver_id = None;
    if n > 1e-9 {
        b.pos = add(ppos, mul(div(loose, n), CAPTURE_RADIUS + 0.3));
    }
    b.no_capture_id = Some(pid);
    b.no_capture_until = tick + MISCONTROL_LOCKOUT;
    st.player_inc(i, "touches");
}

fn miscontrol(st: &mut GameState, ctx: &mut Ctx, i: usize) {
    let incoming = st.players[i].first_touch_velocity;
    let p = &mut st.players[i];
    p.first_touch_speed = 0.0;
    p.first_touch_velocity = None;
    p.first_touch_height = 0.0;
    match incoming {
        None => st.ball.pos = at_his_feet(st.ball.pos, st.players[i].pos),
        Some(v) => loose_touch(st, ctx, i, v),
    }
}

/// _apply_control: he tries to trap a ball that came in too fast (without the physics of the first touch).
fn apply_control(st: &mut GameState, ctx: &mut Ctx, i: usize) {
    let p_trap = crate::control::trap_probability(&st.players[i]);
    let incoming = st.players[i].first_touch_velocity;
    {
        let p = &mut st.players[i];
        p.first_touch_speed = 0.0;
        p.first_touch_velocity = None;
        p.first_touch_height = 0.0;
    }
    let pid = st.players[i].player_id;
    if incoming.is_none() || ctx.luck.random(st, "trap", pid) < p_trap {
        st.ball.pos = at_his_feet(st.ball.pos, st.players[i].pos);
        return;
    }
    loose_touch(st, ctx, i, incoming.unwrap());
}

/// The side's attack call decided in COMPUTE (only without runner calls; RUNNER_CALLS is on in both configurations).
pub struct Caller;

/// The APPLY phase of game_loop.tick: `actions[i]` is player i's action (state.players order); `push_intents` from
/// push_intent.decide; `runner_runs` from runs.decide_runs; `shape_calls` updates the back callers' calls
/// (decisions/shape_call.update_shape_calls).
pub fn apply(st: &mut GameState, ctx: &mut Ctx, actions: &[Action], push_intents: Vec<(i64, i64)>,
             runner_runs: Option<(i64, Vec<crate::runs::Run>)>, shape_calls: &mut dyn FnMut(&mut GameState, &mut Ctx)) {
    assert!(crate::consts::decisions_runs::RUNNER_CALLS, "attack calls without runner calls are not ported");
    // 2a. the ball
    let delta = physics::compute_ball_update(&st.ball);
    st.ball_prev_pos = Some(st.ball.pos);
    physics::apply_ball_update(&mut st.ball, delta);
    // 2b. movement (a kick is judged on where he faced when he decided)
    let kick_facing: Vec<Option<V2>> = st.players.iter().map(|p| p.facing).collect();
    for i in 0..st.players.len() {
        apply_player_movement(st, ctx, i, &actions[i]);
        st.players[i].marking_id = match &actions[i] {
            Action::Off(a) => a.marking_id,
            Action::On(_) => None,
        };
    }
    st.push_intents = push_intents;
    physics::resolve_bodies(st);
    // 2c. the ball owners' actions
    for i in 0..st.players.len() {
        let Action::On(a) = &actions[i] else { continue };
        let tick = st.tick;
        st.players[i].turn_aim = match (&a.face, &a.aim) {
            (Some(_), Some(aim)) => Some(TurnAim { kind: aim.kind.clone(), recipient: aim.recipient, target: aim.target,
                                                    lofted: aim.lofted, cross: aim.cross, tick }),
            _ => None,
        };
        st.players[i].dribble_heading = None;
        if a.action_type == OnKind::Dribble {
            let way = crt::c_hypot(a.velocity[0], a.velocity[1]);
            if way > 1e-9 {
                st.players[i].dribble_heading = Some((div(a.velocity, way), tick));
            }
        }
        if FACING && matches!(a.action_type, OnKind::Pass | OnKind::Shot) && st.players[i].has_ball {
            if let Some(kf) = kick_facing[i] {
                if K::angle_off(kf, a.velocity) > KICK_CONE_RAD + 1e-6 {
                    st.ball.pos = at_his_feet(st.ball.pos, st.players[i].pos);
                    continue;
                }
            }
        }
        if a.action_type == OnKind::Hold {
            if st.players[i].has_ball {
                let mut ahead = [0.0, 0.0];
                if let Some(mv) = a.r#move {
                    let n = np_norm2(mv);
                    if n > 1e-9 {
                        ahead = mul(div(mv, n), SHIELD_BALL_OFFSET);
                    }
                }
                st.ball.pos = at_his_feet(st.ball.pos, add(st.players[i].pos, ahead));
                if a.face.is_none() {
                    st.players[i].hold_ticks += 1;
                }
            }
            continue;
        }
        if a.action_type == OnKind::Control {
            if st.players[i].has_ball {
                if touch_physics(st, i) && st.players[i].first_touch_height <= CONTROL_HEIGHT {
                    tame(st, ctx, i, a.velocity);
                } else {
                    apply_control(st, ctx, i);
                }
            }
            continue;
        }
        if a.action_type == OnKind::Dribble && a.touch_p.is_some() && st.players[i].has_ball
            && st.players[i].first_touch_speed > 0.0 && !touch_physics(st, i)
        {
            let pid = st.players[i].player_id;
            if ctx.luck.random(st, "touch_take", pid) >= a.touch_p.unwrap() {
                miscontrol(st, ctx, i);
                continue;
            }
        }
        st.players[i].hold_ticks = 0;
        if !st.players[i].has_ball {
            continue;
        }
        st.ball_prev_pos = None;
        let mut kick = a.velocity;
        let mut touch_extra = None;
        if touch_physics(st, i) && st.players[i].first_touch_speed > 0.0 {
            let (k2, te) = first_touch_kick(st, ctx, a, i);
            kick = k2;
            touch_extra = te;
        }
        let v = apply_execution_error(st, ctx, kick, a.action_type, i, a.vz > 0.0);
        st.ball.velocity = v;
        let vz = if a.action_type == OnKind::Shot && a.vz > 0.0 { lift_error(st, ctx, i, a.vz) } else { a.vz };
        st.ball.vz = vz;
        let curl = if a.curl != 0.0 { curl_error(st, ctx, i, a.curl) } else { 0.0 };
        st.ball.curl = curl;
        let fth = st.players[i].first_touch_height;
        st.ball.height = if fth > CONTROL_HEIGHT { fth } else { 0.0 };
        {
            let p = &mut st.players[i];
            p.first_touch_speed = 0.0;
            p.first_touch_velocity = None;
            p.first_touch_height = 0.0;
        }
        let (pid, tid, ppos) = (st.players[i].player_id, st.players[i].team_id, st.players[i].pos);
        st.ball.state = match a.action_type {
            OnKind::Shot => BallState::InShot,
            OnKind::Pass => BallState::InPass,
            _ => BallState::InDribble,
        };
        st.ball.is_cross = a.action_type == OnKind::Pass && a.is_cross;
        st.ball.to_runner = false;
        if a.action_type != OnKind::Pass {
            st.ball.intended_receiver_id = None;
        }
        st.ball.owner_id = None;
        st.ball.last_toucher_team_id = Some(tid);
        st.ball.no_capture_id = Some(pid);
        st.ball.no_capture_until = tick + KICK_LOCKOUT_TICKS;
        st.ball.struck_from = Some(st.ball.pos);
        st.ball.struck_tick = tick;
        st.ball.struck_error = Some([st.ball.velocity[0] - a.velocity[0], st.ball.velocity[1] - a.velocity[1]]);
        st.player_stats_entry(i);
        match a.action_type {
            OnKind::Shot => {
                crate::shot_stats::start(st, i);
                st.ball.last_shooter_id = Some(pid);
            }
            OnKind::Pass => {
                st.side_inc(tid, "passes");
                st.player_inc(i, "passes");
                st.ball.last_shooter_id = None;
                st.ball.intended_receiver_id = a.receiver_id;
                st.ball.pass_target = if a.runway_signal_target.is_some() {
                    a.runway_signal_target
                } else if a.pass_point.is_some() {
                    a.pass_point
                } else if let Some(r) = a.receiver_id {
                    st.get_player(r).map(|q| q.pos)
                } else {
                    None
                };
                if a.is_cross {
                    st.side_inc(tid, "crosses");
                    st.ball.cross_team_id = Some(tid);
                    st.ball.cross_tick = tick;
                } else {
                    st.ball.cross_team_id = None;
                }
                if let Some(r) = a.receiver_id {
                    let on_run = st.get_player(r).and_then(|q| q.attack_call.as_ref()).map(|c| c.spot.is_some()).unwrap_or(false);
                    if on_run {
                        st.side_inc(tid, "run_passes");
                        st.ball.to_runner = true;
                    }
                }
                let mut sus: Vec<i64> = Vec::new();
                for q in st.squad(tid) {
                    if st.players[q].player_id != pid && crate::offside::is_offside_position(q, st, st.team(tid), Some(ppos[0])) {
                        sus.push(st.players[q].player_id);
                    }
                }
                sus.sort();
                st.ball.offside_suspects = sus;
            }
            _ => {
                st.player_inc(i, "dribbles");
                if st.ball.cross_team_id != Some(tid) {
                    st.ball.cross_team_id = None;
                }
                st.ball.last_shooter_id = None;
                st.ball.last_dribbler_id = Some(pid);
            }
        }
        if a.action_type == OnKind::Pass {
            st.ball.last_passer_id = Some(pid);
            st.ball.last_pass_tick = tick;
        } else {
            st.ball.last_passer_id = None;
        }
        st.players[i].has_ball = false;
        let mut kick_dir = normalize(a.velocity);
        if touch_extra.is_some() && a.action_type == OnKind::Dribble {
            kick_dir = normalize(st.ball.velocity);
        }
        if np_norm2(kick_dir) > 1e-9 {
            if a.action_type == OnKind::Dribble {
                assert!(DRIBBLE_TOUCH_MODEL, "dribbles without the touch model are not ported");
                let base = match a.touch {
                    Some(t) if t != 0.0 => t,
                    _ => DRIBBLE_NUDGE as f64,
                };
                let touch = base + touch_extra.filter(|&x| x != 0.0).unwrap_or(0.0);
                let start = at_his_feet(st.ball.pos, ppos);
                st.ball.pos = add(start, mul(kick_dir, crate::control::dribble_nudge(touch)));
                st.ball.dribble_meet = Some(add(ppos, mul(kick_dir, touch)));
                let top = py_max(crate::control::dribble_top_speed(&st.players[i]), 1e-9);
                st.ball.dribble_meet_tick = tick + py_round(py_max(DRIBBLE_TOUCH_INTERVAL as f64, touch / top)) as i64;
                if crate::consts::decisions_pace::PACE {
                    st.ball.no_capture_until = st.ball.no_capture_until.max(st.ball.dribble_meet_tick - 1);
                }
            } else {
                let advance = py_max(np_norm2(a.velocity), CAPTURE_RADIUS + 0.3);
                st.ball.pos = add(st.ball.pos, mul(kick_dir, advance));
            }
        }
    }
    // 2d. possession, goals, out of play
    physics::resolve_possession(st, ctx);
    crate::shot_stats::resolve(st);
    // (learning.observe: no attempts are carried by the port; state_io refuses states that have them)
    // 2e. runway signals, commits, run calls
    for i in 0..st.players.len() {
        let Action::On(a) = &actions[i] else { continue };
        let Some(target) = a.runway_signal_target else { continue };
        let recipients: Vec<i64> = if !a.signal_runners.is_empty() {
            a.signal_runners.clone()
        } else {
            match a.signal_recipient_id {
                Some(r) if r != 0 => vec![r],
                _ => vec![],
            }
        };
        let sender = st.players[i].player_id;
        for r in recipients {
            crate::signals::emit_signal(st, sender, r, target);
        }
    }
    for i in 0..st.players.len() {
        if let Action::On(a) = &actions[i] {
            if a.commit {
                let (tid, x) = (st.players[i].team_id, st.players[i].pos[0]);
                crate::commit::start(st, tid, x);
            }
        }
    }
    if let Some((tid, runs)) = runner_runs {
        crate::runs::set_runner_runs(st, tid, &runs);
    }
    shape_calls(st, ctx);
    physics::clamp_players_to_pitch(st);
    st.tick += 1;
}

// ---- Python twin for the parity check (parity/check_apply.py) ----------------------------------------------------

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// apply_op(config, mid, actions, push, runs, after): Python's state after the tick's decisions (`mid`), the tick's
/// actions ([[player_id, action], ...] in decision order), pushes on purpose ({pusher: pushed} as pairs), the run
/// calls ((team_id, [(pid, spot, beyond)]) or None) -> the state after APPLY.  The back callers' shape calls are a
/// decision (phase 3): they are taken from Python's `after` state.
#[pyfunction]
#[pyo3(signature = (config, mid, actions, push, runs, after))]
fn apply_op<'py>(py: Python<'py>, config: &str, mid: &Bound<'py, PyDict>, actions: &Bound<'py, PyList>,
                 push: Vec<(i64, i64)>, runs: Option<(i64, Vec<(i64, Vec<f64>, Option<Vec<f64>>)>)>,
                 after: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let mut st = crate::bridge::load(mid)?;
    let cfg = crate::config::Config::by_name(config).ok_or_else(|| pyo3::exceptions::PyValueError::new_err("config"))?;
    let mut ctx = Ctx::new(cfg);
    ctx.mind_ball = Some(st.ball.pos);
    st.mind_ball = Some(st.ball.pos);
    let mut acts: Vec<Option<Action>> = vec![None; st.players.len()];
    for x in actions.iter() {
        let row: Vec<Bound<'py, PyAny>> = x.extract()?;
        let pid: i64 = row[0].extract()?;
        let i = st.idx(pid).ok_or_else(|| pyo3::exceptions::PyValueError::new_err("unknown player"))?;
        acts[i] = Some(crate::actions::load(&row[1].clone().cast_into::<PyDict>()?)?);
    }
    let acts: Vec<Action> = acts.into_iter().map(|a| a.expect("a player without an action")).collect();
    let runs = runs.map(|(t, v)| (t, v.into_iter().map(|(p, s, b)| (p, [s[0], s[1]], b.map(|b| [b[0], b[1]]))).collect()));
    let shapes = crate::bridge::load(after)?;
    let mut set_shapes = |s: &mut GameState, _c: &mut Ctx| {
        s.shape_calls = shapes.shape_calls.clone();
        s.shape_calls_waiting = shapes.shape_calls_waiting.clone();
        // update_shape_calls enters each side's mind (mind.enter(team)): its per-tick cache comes with it
        s.home.mind_at = shapes.home.mind_at;
        s.home.mind_key = shapes.home.mind_key;
        s.away.mind_at = shapes.away.mind_at;
        s.away.mind_key = shapes.away.mind_key;
    };
    apply(&mut st, &mut ctx, &acts, push, runs, &mut set_shapes);
    crate::bridge::dump(py, &st)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(apply_op, m)?)?;
    Ok(())
}

// ---- the tick frame ---------------------------------------------------------------------------------------------

/// What the players decided this tick (COMPUTE), for `apply`.
pub struct Decisions {
    /// per player, state.players order
    pub actions: Vec<Action>,
    pub push: Vec<(i64, i64)>,
    pub runs: Option<(i64, Vec<crate::runs::Run>)>,
}

/// The decision layer the tick calls (phase 3 ports it; the parity checks give the recorded decisions).
pub trait Decide {
    /// COMPUTE: every player's decision from the frozen snapshot, then pushes on purpose.
    fn decide(&mut self, st: &mut GameState, ctx: &mut Ctx) -> Decisions;
    /// decisions/shape_call.update_shape_calls (in APPLY).
    fn shape_calls(&mut self, st: &mut GameState, ctx: &mut Ctx);
    /// restart_runs.targets' off_ball._shape_anchor for a throw-in's other players.
    fn shape_anchor(&mut self, st: &mut GameState, ctx: &mut Ctx, p: usize, team_id: i64) -> V2;
    /// _throw_in_defence: the defending side's own off-ball decisions at a throw-in, (player id, action).
    fn throw_in_defence(&mut self, st: &mut GameState, ctx: &mut Ctx) -> Vec<(i64, OffBallAction)>;
}

/// _half_time: the teams change ends, reform, and the side that did not kick off the match kicks off.
fn half_time(st: &mut GameState, ctx: &mut Ctx) {
    st.half = 2;
    st.restart_setup = None;
    st.shape_calls.clear();
    st.shape_calls_waiting.clear();
    for tid in [st.home.team_id, st.away.team_id] {
        {
            let t = st.team_mut(tid);
            t.direction *= -1;
            t.commit_ticks = 0;
            t.commit_rest = 0;
        }
        crate::formations::apply_formation(st, tid, None).expect("formation");
    }
    st.ball.last_toucher_team_id = Some(st.first_kickoff_team_id.unwrap_or(st.home.team_id));
    physics::kickoff_restart(st, ctx);
    st.restart_pause = HALF_TIME_PAUSE_TICKS;
    let detail = format!("Half time: {} {}-{} {}", st.home.name, st.home_score, st.away_score, st.away.name);
    st.add_event("half_time", None, None, detail);
}

/// _full_time: the whistle; nothing moves afterwards.
fn full_time(st: &mut GameState) {
    crate::shot_stats::finish(st);
    st.finished = true;
    st.restart_pause = 0;
    st.ball.velocity = [0.0, 0.0];
    st.ball.state = BallState::Stationary;
    st.ball.ground();
    for p in st.players.iter_mut() {
        p.velocity = [0.0, 0.0];
    }
    let detail = format!("Full time: {} {}-{} {}", st.home.name, st.home_score, st.away_score, st.away.name);
    st.add_event("full_time", None, None, detail);
}

/// END_WAIT_MAX_TICKS (game_loop.py, rules_end of 2026-12-02): a half ends at most this late.
pub const END_WAIT_MAX_TICKS: i64 = 1800;

/// _end_ok: may the half end now (its time `due` has come)? Always, unless rules_end: then only with the ball outside
/// both final thirds and no shot in flight, or once END_WAIT_MAX_TICKS have passed.
fn end_ok(st: &GameState, due: i64) -> bool {
    if !st.rules_end {
        return true;
    }
    if st.tick >= due + END_WAIT_MAX_TICKS {
        return true;
    }
    let x = st.ball.pos[0];
    PITCH_LENGTH / 3.0 <= x && x <= 2.0 * PITCH_LENGTH / 3.0 && st.ball.state != BallState::InShot
}

/// _restart_setup_tick: everyone runs to where he belongs; the taker plays it once he is on it and it is safe.
fn restart_setup_tick(st: &mut GameState, ctx: &mut Ctx, d: &mut dyn Decide) {
    let kind = st.restart_setup.as_ref().unwrap().kind.clone();
    let targets = {
        let mut anchor = |s: &mut GameState, p: usize, t: i64| d.shape_anchor(s, ctx, p, t);
        crate::restart_runs::targets(st, &mut anchor)
    };
    let defend = if crate::restart_runs::set_kind(&kind) && crate::consts::restart_runs::THROW_DEFEND {
        d.throw_in_defence(st, ctx)
    } else {
        Vec::new()
    };
    for i in 0..st.players.len() {
        let pid = st.players[i].player_id;
        if let Some((_, a)) = defend.iter().find(|(id, _)| *id == pid) {
            let a = a.clone();
            apply_player_movement(st, ctx, i, &Action::Off(a.clone()));
            st.players[i].marking_id = a.marking_id;
            continue;
        }
        let t = targets.iter().find(|(id, _)| *id == pid).expect("target").1;
        apply_player_movement(st, ctx, i, &Action::Off(OffBallAction::to(t, true)));
        st.players[i].marking_id = None;
    }
    st.push_intents = Vec::new();
    physics::resolve_bodies(st);
    physics::clamp_players_to_pitch(st);
    let setup = st.restart_setup.clone().unwrap();
    st.ball.pos = setup.spot;
    let taker = st.idx(setup.taker_id).unwrap();
    let g = sub(st.players[taker].pos, setup.spot);
    let on_ball = crt::c_hypot(g[0], g[1]) <= crate::consts::restart_runs::RESTART_ARRIVE_M;
    if on_ball && crate::restart_runs::safe(st) {
        let tick = st.tick;
        let s = st.restart_setup.as_mut().unwrap();
        if s.ready_tick.is_none() {
            s.ready_tick = Some(tick);
        }
        if tick - s.ready_tick.unwrap() >= crate::consts::restart_runs::RESTART_SETTLE_TICKS {
            crate::restart_runs::go_live(st, false);
            return;
        }
    } else {
        st.restart_setup.as_mut().unwrap().ready_tick = None;
    }
    let started = st.restart_setup.as_ref().unwrap().started_tick;
    if st.tick - started >= crate::consts::restart_runs::RESTART_MAX_WAIT_TICKS {
        crate::restart_runs::go_live(st, true);
    }
}

/// game_loop.tick: one tick of the match.  `pre` sees the state after the steps before the decisions (checks).
pub fn tick(st: &mut GameState, ctx: &mut Ctx, d: &mut dyn Decide, pre: &mut dyn FnMut(&GameState)) {
    if st.finished {
        return;
    }
    mind_begin_tick(st, ctx);
    if st.half == 2 && st.tick >= 2 * HALF_LENGTH_TICKS + st.half_over && end_ok(st, 2 * HALF_LENGTH_TICKS + st.half_over) {
        full_time(st);
        return;
    }
    if st.restart_pause > 0 {
        crate::perception::forget(st);
        st.restart_pause -= 1;
        st.tick += 1;
        if st.dead_ball_motion.is_some() {
            physics::step_dead_ball(st);
        }
        if st.pending_places.is_some() && st.restart_pause <= st.pending_places_at {
            physics::apply_pending_places(st);
        }
        if st.restart_pause == 0 && st.kickoff_pending {
            st.kickoff_pending = false;
            physics::kickoff_restart(st, ctx);
            st.restart_pause = KICKOFF_PAUSE_TICKS - GOAL_PAUSE_TICKS;
        }
        let bpos = st.ball.pos;
        for p in st.players.iter_mut() {
            p.velocity = [0.0, 0.0];
            p.prev_move_target = None;
            if FACING {
                let to_ball = sub(bpos, p.pos);
                if crt::c_hypot(to_ball[0], to_ball[1]) > 1e-6 {
                    p.facing = Some(normalize(to_ball));
                }
            }
        }
        return;
    }
    if st.half == 1 && st.tick >= HALF_LENGTH_TICKS && end_ok(st, HALF_LENGTH_TICKS) {
        st.half_over = st.tick - HALF_LENGTH_TICKS;
        crate::perception::forget(st);
        half_time(st, ctx);
        st.tick += 1;
        return;
    }
    if st.restart_setup.is_some() {
        crate::perception::record(st);
        restart_setup_tick(st, ctx, d);
        st.tick += 1;
        return;
    }
    // before anyone decides
    crate::signals::expire_attack_calls(st);
    crate::commit::expire(st);
    crate::signals::clear_all_signals(st);
    if st.gk_hold_ticks > 0 {
        st.gk_hold_ticks -= 1;
    }
    let holder = match st.ball.owner_id.and_then(|o| st.get_player(o)) {
        Some(p) => Some(p.team_id),
        None => st.ball.last_toucher_team_id,
    };
    if let Some(h) = holder {
        let dir = st.team(h).direction as f64;
        let ahead = (st.ball.pos[0] - PITCH_LENGTH / 2.0) * dir;
        st.side_inc(h, "possession_ticks");
        if ahead > 0.0 {
            st.side_inc(h, "possession_opp_half_ticks");
            if ahead > PITCH_LENGTH / 6.0 {
                st.side_inc(h, "possession_final_third_ticks");
            }
        } else {
            st.side_inc(h, "possession_own_half_ticks");
        }
    }
    crate::perception::record(st);
    pre(st);
    let dec = d.decide(st, ctx);
    apply(st, ctx, &dec.actions, dec.push, dec.runs, &mut |s, c| d.shape_calls(s, c));
}

// ---- Python twin for the whole-tick check (parity/check_tick.py) --------------------------------------------------

/// The recorded decisions of one tick: Python's state after its decisions replaces the Rust state at the moment of
/// deciding (the decisions are phase 3); the state the Rust steps before the decisions reached is kept for the check.
struct Recorded {
    mid: Option<GameState>,
    actions: Vec<Action>,
    push: Vec<(i64, i64)>,
    runs: Option<(i64, Vec<crate::runs::Run>)>,
    after: GameState,
    pre: Option<GameState>,
}

impl Decide for Recorded {
    fn decide(&mut self, st: &mut GameState, _ctx: &mut Ctx) -> Decisions {
        self.pre = Some(st.clone());
        let mb = st.mind_ball;
        *st = self.mid.take().expect("a decision tick without the recorded mid state");
        st.mind_ball = mb;
        Decisions { actions: std::mem::take(&mut self.actions), push: std::mem::take(&mut self.push), runs: self.runs.take() }
    }
    fn shape_calls(&mut self, s: &mut GameState, _ctx: &mut Ctx) {
        s.shape_calls = self.after.shape_calls.clone();
        s.shape_calls_waiting = self.after.shape_calls_waiting.clone();
        s.home.mind_at = self.after.home.mind_at;
        s.home.mind_key = self.after.home.mind_key;
        s.away.mind_at = self.after.away.mind_at;
        s.away.mind_key = self.after.away.mind_key;
    }
    fn shape_anchor(&mut self, _st: &mut GameState, _ctx: &mut Ctx, _p: usize, _t: i64) -> V2 {
        panic!("throw-in set-ups need off_ball._shape_anchor (phase 3)")
    }
    fn throw_in_defence(&mut self, _st: &mut GameState, _ctx: &mut Ctx) -> Vec<(i64, OffBallAction)> {
        panic!("throw-in set-ups need the throw-in defence decisions (phase 3)")
    }
}

/// tick_op(config, before, mid, actions, push, runs, after) -> (state after the steps before the decisions or None,
/// state after the tick).
#[pyfunction]
#[pyo3(signature = (config, before, mid, actions, push, runs, after))]
#[allow(clippy::too_many_arguments)]
fn tick_op<'py>(py: Python<'py>, config: &str, before: &Bound<'py, PyDict>, mid: Option<Bound<'py, PyDict>>,
                actions: &Bound<'py, PyList>, push: Vec<(i64, i64)>,
                runs: Option<(i64, Vec<(i64, Vec<f64>, Option<Vec<f64>>)>)>, after: &Bound<'py, PyDict>)
                -> PyResult<(Option<Bound<'py, PyDict>>, Bound<'py, PyDict>)> {
    let mut st = crate::bridge::load(before)?;
    let cfg = crate::config::Config::by_name(config).ok_or_else(|| pyo3::exceptions::PyValueError::new_err("config"))?;
    let mut ctx = Ctx::new(cfg);
    let mid_st = match &mid {
        Some(m) => Some(crate::bridge::load(m)?),
        None => None,
    };
    let mut acts: Vec<Option<Action>> = vec![None; st.players.len()];
    for x in actions.iter() {
        let row: Vec<Bound<'py, PyAny>> = x.extract()?;
        let pid: i64 = row[0].extract()?;
        let i = st.idx(pid).ok_or_else(|| pyo3::exceptions::PyValueError::new_err("unknown player"))?;
        acts[i] = Some(crate::actions::load(&row[1].clone().cast_into::<PyDict>()?)?);
    }
    let actions: Vec<Action> = if acts.iter().all(|a| a.is_some()) { acts.into_iter().map(|a| a.unwrap()).collect() } else { Vec::new() };
    let runs = runs.map(|(t, v)| (t, v.into_iter().map(|(p, s, b)| (p, [s[0], s[1]], b.map(|b| [b[0], b[1]]))).collect()));
    let mut rec = Recorded { mid: mid_st, actions, push, runs, after: crate::bridge::load(after)?, pre: None };
    tick(&mut st, &mut ctx, &mut rec, &mut |_| {});
    let pre = match &rec.pre {
        Some(p) => Some(crate::bridge::dump(py, p)?),
        None => None,
    };
    Ok((pre, crate::bridge::dump(py, &st)?))
}

pub fn register_tick(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tick_op, m)?)?;
    Ok(())
}
