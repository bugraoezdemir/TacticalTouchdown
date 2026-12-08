//! physics.py: the ball's motion, goals, out of play and restarts, captures, blocks, the keeper's hands, contests.
//! Line for line as Python (both configurations; FB_SOFT_BRANCH is off in both, so the soft capture edge is left out).

use crate::config::Ctx;
use crate::consts::constants::*;
use crate::consts::physics::{BLOCK_DEFLECT, RESTART_LAW, SWEPT_CAPTURE};
use crate::interception::{control_radius, keeper_reach as reach_of};
use crate::models::{Ball, BallState, DeadBallMotion, GameState, PendingPlaces, Position};
use crate::num::*;
use pyo3::prelude::*;
use pyo3::types::PyDict;

const EPS: f64 = 1e-9;

pub type BallDelta = (V2, V2, BallState, f64, f64);

// ---- the restart taker --------------------------------------------------------------------------------------------

pub fn mark_restart_taker(st: &mut GameState, player: Option<usize>, kind: &str) {
    if RESTART_LAW && player.is_some() {
        st.ball.restart_taker_id = Some(st.players[player.unwrap()].player_id);
        st.ball.restart_kind = Some(kind.to_string());
    } else {
        st.ball.restart_taker_id = None;
        st.ball.restart_kind = None;
    }
}

pub fn clear_restart_taker(ball: &mut Ball) {
    ball.restart_taker_id = None;
    ball.restart_kind = None;
}

pub fn restart_taker_of(ball: &Ball) -> Option<i64> {
    if RESTART_LAW { ball.restart_taker_id } else { None }
}

// ---- the ball's motion --------------------------------------------------------------------------------------------

/// compute_ball_update: (pos, velocity, state, height, vz) next tick, nothing changed.
pub fn compute_ball_update(ball: &Ball) -> BallDelta {
    if ball.state == BallState::Stationary {
        return (ball.pos, ball.velocity, BallState::Stationary, 0.0, 0.0);
    }
    let friction = match ball.state {
        BallState::InShot => SHOT_FRICTION_COEFF,
        BallState::InDribble => DRIBBLE_FRICTION_COEFF,
        _ => BALL_FRICTION_COEFF,
    };
    if crate::ball_flight::airborne(ball.height, ball.vz) {
        let (pos, vel, height, vz) = crate::ball_flight::step(ball.pos, ball.velocity, ball.height, ball.vz, friction, ball.curl);
        return (pos, vel, ball.state, height, vz);
    }
    let speed = np_norm2(ball.velocity);
    let mut new_vel = if speed > EPS {
        let new_speed = py_max(0.0, speed - friction);
        mul(ball.velocity, new_speed / speed)
    } else {
        mul(ball.velocity, 0.0)
    };
    let new_pos = add(ball.pos, new_vel);
    let mut new_state = ball.state;
    if np_norm2(new_vel) < BALL_STOP_THRESHOLD {
        new_vel = [0.0, 0.0];
        new_state = BallState::Stationary;
    }
    (new_pos, new_vel, new_state, 0.0, 0.0)
}

pub fn apply_ball_update(ball: &mut Ball, d: BallDelta) {
    ball.pos = d.0;
    ball.velocity = d.1;
    ball.state = d.2;
    ball.height = d.3;
    ball.vz = d.4;
    if ball.height <= 0.0 {
        ball.curl = 0.0;
    }
}

// ---- possession ---------------------------------------------------------------------------------------------------

// ---- the woodwork (2026-12-08, models.py GameState.woodwork; physics.py _woodwork, line for line) -----------------

const POST_RADIUS: f64 = 0.06;
const BALL_RADIUS: f64 = 0.11;
const WOODWORK_RESTITUTION: f64 = 0.6;

/// _first_contact: the first t in [0, 1] at which the path p0 -> p1 comes within r of c.
fn first_contact(p0x: f64, p0y: f64, p1x: f64, p1y: f64, cx: f64, cy: f64, r: f64) -> Option<f64> {
    let dx = p1x - p0x;
    let dy = p1y - p0y;
    let fx = p0x - cx;
    let fy = p0y - cy;
    let a = dx * dx + dy * dy;
    let c = fx * fx + fy * fy - r * r;
    if a < 1e-12 || c < 0.0 {
        return None;
    }
    let b = 2.0 * (fx * dx + fy * dy);
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let t = (-b - disc.sqrt()) / (2.0 * a);
    if (0.0..=1.0).contains(&t) { Some(t) } else { None }
}

/// _woodwork: the ball off a post or the bar this tick (true: it hit one).
fn woodwork(st: &mut GameState) -> bool {
    if st.ball.owner_id.is_some() {
        return false;
    }
    let (mut vx, mut vy) = (st.ball.velocity[0], st.ball.velocity[1]);
    if vx == 0.0 && vy == 0.0 {
        return false;
    }
    let (x1, y1) = (st.ball.pos[0], st.ball.pos[1]);
    let x0 = x1 - vx;
    let y0 = y1 - vy;
    let h1 = st.ball.height;
    let h0 = h1 - st.ball.vz;
    let r = POST_RADIUS + BALL_RADIUS;
    let mut best: Option<(f64, bool, f64, f64)> = None;
    for gx in [LEFT_GOAL_X, RIGHT_GOAL_X] {
        if py_min(x0, x1) > gx + r || py_max(x0, x1) < gx - r {
            continue;
        }
        for gy in [GOAL_TOP_Y, GOAL_BOTTOM_Y] {
            if let Some(t) = first_contact(x0, y0, x1, y1, gx, gy, r) {
                if h0 + t * (h1 - h0) <= CROSSBAR_HEIGHT && best.map_or(true, |b| t < b.0) {
                    best = Some((t, false, gx, gy));
                }
            }
        }
        if let Some(t) = first_contact(x0, h0, x1, h1, gx, CROSSBAR_HEIGHT, r) {
            let y = y0 + t * (y1 - y0);
            if GOAL_TOP_Y <= y && y <= GOAL_BOTTOM_Y && best.map_or(true, |b| t < b.0) {
                best = Some((t, true, gx, 0.0));
            }
        }
    }
    let Some((t, bar, gx, gy)) = best else { return false };
    let cx = x0 + t * (x1 - x0);
    let cy = y0 + t * (y1 - y0);
    let ch = h0 + t * (h1 - h0);
    let k = 1.0 + WOODWORK_RESTITUTION;
    if !bar {
        let n0 = (cx - gx) / r;
        let n1 = (cy - gy) / r;
        let vn = vx * n0 + vy * n1;
        if vn >= 0.0 {
            return false;
        }
        vx = vx - k * vn * n0;
        vy = vy - k * vn * n1;
        st.ball.pos = [gx + n0 * (r + 0.02), gy + n1 * (r + 0.02)];
        st.ball.height = py_max(ch, 0.0);
    } else {
        let n0 = (cx - gx) / r;
        let n2 = (ch - CROSSBAR_HEIGHT) / r;
        let mut vz = st.ball.vz;
        let vn = vx * n0 + vz * n2;
        if vn >= 0.0 {
            return false;
        }
        vx = vx - k * vn * n0;
        vz = vz - k * vn * n2;
        st.ball.pos = [gx + n0 * (r + 0.02), cy];
        st.ball.height = py_max(CROSSBAR_HEIGHT + n2 * (r + 0.02), 0.0);
        st.ball.vz = vz;
    }
    st.ball.velocity = [vx, vy];
    st.ball.state = BallState::InPass;
    let who = st.ball.last_shooter_id.and_then(|sid| st.idx(sid)).map(|i| st.players[i].name.clone());
    let what = if bar { "the bar" } else { "the post" };
    let detail = format!("{} hits {what}", who.clone().unwrap_or_else(|| "The ball".to_string()));
    let team = st.ball.last_toucher_team_id;
    st.add_event("woodwork", team, who, detail);
    true
}

/// resolve_possession: goals, out of play, the keeper's hands, blocks, captures and contests.
pub fn resolve_possession(st: &mut GameState, ctx: &mut Ctx) {
    if st.woodwork {
        woodwork(st);
    }
    let under_bar = st.ball.height <= CROSSBAR_HEIGHT;
    let (bx, by) = (st.ball.pos[0], st.ball.pos[1]);
    if bx <= LEFT_GOAL_X && GOAL_TOP_Y <= by && by <= GOAL_BOTTOM_Y && under_bar {
        record_goal(st, ctx, LEFT_GOAL_X);
        goal_pause(st);
        return;
    }
    if bx >= RIGHT_GOAL_X && GOAL_TOP_Y <= by && by <= GOAL_BOTTOM_Y && under_bar {
        record_goal(st, ctx, RIGHT_GOAL_X);
        goal_pause(st);
        return;
    }
    let clamped_x = np_clip(bx, 0.0, PITCH_LENGTH);
    let clamped_y = np_clip(by, 0.0, PITCH_WIDTH);
    if clamped_x != bx || clamped_y != by {
        let out_y = by;
        let motion = DeadBallMotion { velocity: st.ball.velocity, height: st.ball.height, vz: st.ball.vz };
        let rest = st.ball.pos;
        st.ball.velocity = [0.0, 0.0];
        st.ball.state = BallState::Stationary;
        st.ball.ground();
        if st.ball.pos[1] < 0.0 || st.ball.pos[1] > PITCH_WIDTH {
            after_beat(st, ctx, rest, Restart::ThrowIn([clamped_x, clamped_y]));
        } else if st.ball.pos[0] < 0.0 || st.ball.pos[0] > PITCH_LENGTH {
            let left = st.ball.pos[0] < 0.0;
            after_beat(st, ctx, rest, Restart::GoalLine(left, out_y));
        }
        st.ball.height = motion.height;
        st.ball.vz = motion.vz;
        st.dead_ball_motion = Some(motion);
        return;
    }
    if let (Some(oid), BallState::InDribble) = (st.ball.owner_id, st.ball.state) {
        if let Some(oi) = st.idx(oid) {
            if np_norm2(sub(st.ball.pos, st.players[oi].pos)) > CAPTURE_RADIUS {
                st.players[oi].has_ball = false;
                st.ball.owner_id = None;
            }
        }
    }
    let speed = np_norm2(st.ball.velocity);
    if st.ball.owner_id.is_none() {
        let prev = sub(st.ball.pos, st.ball.velocity);
        let keepers = [find_gk(st, st.home.team_id), find_gk(st, st.away.team_id)];
        for ko in keepers {
            let Some(k) = ko else { continue };
            let own_goal_x = if st.players[k].assigned_pos[0] < PITCH_LENGTH / 2.0 { LEFT_GOAL_X } else { RIGHT_GOAL_X };
            if !in_penalty_area(st.ball.pos, own_goal_x) {
                continue;
            }
            if st.ball.height > GK_REACH_HEIGHT {
                continue;
            }
            if restart_taker_of(&st.ball) == Some(st.players[k].player_id) {
                continue;
            }
            if segment_gap(st.players[k].pos, prev, st.ball.pos) > reach_of(&st.players[k], st.ball.height) {
                continue;
            }
            if st.ball.last_passer_id == Some(st.players[k].player_id)
                && st.tick - st.ball.last_pass_tick <= GK_RERECEIVE_LOCKOUT
            {
                continue;
            }
            crate::shot_stats::keeper_stopped(st, k);
            if speed > GK_GATHER_SPEED {
                parry(st, ctx, k, own_goal_x);
                return;
            }
            clear_restart_taker(&mut st.ball);
            give_possession(st, Some(k));
            st.ball.pos = st.players[k].pos;
            let keeper_pos = st.players[k].pos;
            restation_all(st);
            st.players[k].pos = keeper_pos;
            st.ball.pos = keeper_pos;
            let tid = st.players[k].team_id;
            let m = crate::mind::of(st, tid, Some(k), None, false);
            st.gk_hold_ticks = m.get(crate::mind::c("GK_HOLD_TICKS")) as i64;
            let name = st.players[k].name.clone();
            st.add_event("gk_hold", Some(tid), Some(name.clone()), format!("{name} gathers it"));
            return;
        }
    }
    if st.ball.owner_id.is_none() {
        let swept = SWEPT_CAPTURE && st.ball_prev_pos.is_some();
        let mut on_ball: Vec<(usize, f64)> = Vec::new();
        let reachable = st.ball.height <= (if st.ball.vz > 0.0 { RISING_REACH } else { HEADER_HEIGHT });
        let struck = st.ball.struck_from.is_some() && st.tick <= st.ball.struck_tick + STRIKE_REACT_TICKS;
        let deflects = BLOCK_DEFLECT && matches!(st.ball.state, BallState::InShot | BallState::InPass);
        let mut blockers: Vec<usize> = Vec::new();
        let taker_id = restart_taker_of(&st.ball);
        if reachable {
            for i in 0..st.players.len() {
                let pid = st.players[i].player_id;
                if st.ball.no_capture_id == Some(pid) && st.tick <= st.ball.no_capture_until {
                    continue;
                }
                if taker_id == Some(pid) {
                    continue;
                }
                if struck && Some(st.players[i].team_id) != st.ball.last_toucher_team_id {
                    if blocks(st.players[i].pos, &st.ball, st.ball_prev_pos) {
                        if deflects && ctx.cfg.dice2 {
                            if speed <= crate::control::easy_speed(&st.players[i]) {
                                on_ball.push((i, 0.0));
                            } else {
                                blockers.push(i);
                            }
                        } else if deflects {
                            blockers.push(i);
                        } else {
                            on_ball.push((i, 0.0));
                        }
                    }
                    continue;
                }
                if struck && Some(pid) != st.ball.intended_receiver_id {
                    continue;
                }
                let d = if swept {
                    segment_gap(st.players[i].pos, st.ball_prev_pos.unwrap(), st.ball.pos)
                } else {
                    np_norm2(sub(st.ball.pos, st.players[i].pos))
                };
                let reach = if st.players[i].position == Position::GK {
                    reach_of(&st.players[i], st.ball.height)
                } else {
                    control_radius(&st.players[i])
                };
                if d < reach && !reach_blocked(st, i, if swept { st.ball_prev_pos } else { None }) {
                    on_ball.push((i, d));
                }
            }
        }
        if !blockers.is_empty() {
            let start = match st.ball_prev_pos {
                None => st.ball.struck_from.unwrap(),
                Some(p) => p,
            };
            let vel = st.ball.velocity;
            let mut first = blockers[0];
            let mut best = dot2(sub(st.players[first].pos, start), vel);
            for &b in &blockers[1..] {
                let v = dot2(sub(st.players[b].pos, start), vel);
                if v < best {
                    best = v;
                    first = b;
                }
            }
            deflect(st, ctx, first, start);
            return;
        }
        if !on_ball.is_empty() {
            let mut team_strength: Vec<(i64, f64)> = Vec::new();
            let mut team_players: Vec<(i64, Vec<usize>)> = Vec::new();
            for &(p, _) in &on_ball {
                let tid = st.players[p].team_id;
                match team_strength.iter_mut().find(|(t, _)| *t == tid) {
                    Some(e) => e.1 += st.players[p].strength,
                    None => team_strength.push((tid, 0.0 + st.players[p].strength)),
                }
                match team_players.iter_mut().find(|(t, _)| *t == tid) {
                    Some(e) => e.1.push(p),
                    None => team_players.push((tid, vec![p])),
                }
            }
            let mut best = team_strength[0].1;
            for &(_, v) in &team_strength[1..] {
                best = py_max(best, v);
            }
            let tied: Vec<i64> = team_strength.iter().filter(|(_, v)| *v >= best - 1e-9).map(|(t, _)| *t).collect();
            let winning_team_id = if tied.len() == 1 {
                tied[0]
            } else if ctx.cfg.dice2 {
                let rank = crate::game_loop::tiebreak_rank(st, ctx);
                crate::dice2::contest_winner_team(st, &on_ball, &tied, &rank)
            } else {
                let k = ctx.luck.integers(st, "contest_tie", 0, 0, tied.len() as i64);
                tied[k as usize]
            };
            let ps = &team_players.iter().find(|(t, _)| *t == winning_team_id).unwrap().1;
            let mut winner = ps[0];
            for &p in &ps[1..] {
                if st.players[p].strength > st.players[winner].strength {
                    winner = p;
                }
            }
            let wid = st.players[winner].player_id;
            let wteam = st.players[winner].team_id;
            if st.ball.state == BallState::InPass && st.ball.last_passer_id.is_some() && Some(wid) != st.ball.last_passer_id {
                if let Some(passer) = st.idx(st.ball.last_passer_id.unwrap()) {
                    if wteam == st.players[passer].team_id {
                        st.side_inc(wteam, "passes_completed");
                        st.player_inc(passer, "passes_completed");
                        if st.ball.is_cross {
                            st.side_inc(wteam, "crosses_completed");
                        }
                        if st.ball.to_runner {
                            st.side_inc(wteam, "run_passes_completed");
                        }
                    } else {
                        st.player_inc(passer, "passes_intercepted");
                        st.side_inc(wteam, "interceptions");
                    }
                }
            }
            if st.ball.state == BallState::InDribble && st.ball.last_dribbler_id.is_some() && Some(wid) != st.ball.last_dribbler_id {
                if let Some(carrier) = st.idx(st.ball.last_dribbler_id.unwrap()) {
                    if wteam != st.players[carrier].team_id {
                        st.player_inc(carrier, "dribbles_lost");
                    }
                }
                st.ball.last_dribbler_id = None;
            }
            st.player_inc(winner, "touches");
            clear_restart_taker(&mut st.ball);
            if st.ball.offside_suspects.contains(&wid) {
                let rest = st.ball.pos;
                after_beat(st, ctx, rest, Restart::Offside(winner));
                return;
            }
            let incoming = st.ball.velocity;
            let (height, vz) = (st.ball.height, st.ball.vz);
            let own_touch = st.ball.state == BallState::InDribble && st.ball.last_dribbler_id == Some(wid);
            give_possession(st, Some(winner));
            if crate::consts::kinematics::GATHER && !own_touch {
                st.ball.pos = nearest_on_path(st.players[winner].pos, if swept { st.ball_prev_pos } else { None }, st.ball.pos);
            } else {
                st.ball.pos = st.players[winner].pos;
            }
            if st.players[winner].position != Position::GK && !own_touch {
                let rel = crt::c_hypot(crate::control::relative_speed(incoming, st.players[winner].velocity), vz);
                let header = height > CONTROL_HEIGHT;
                let air = crate::ball_flight::airborne(height, vz);
                if rel > crate::control::easy_speed(&st.players[winner]) || header || air {
                    let w = &mut st.players[winner];
                    w.first_touch_speed = py_max(rel, 1e-6);
                    w.first_touch_velocity = Some(incoming);
                    w.first_touch_height = if air { py_max(height, 1e-3) } else { 0.0 };
                }
            }
        }
    }
}

fn blocks(pos: V2, ball: &Ball, prev: Option<V2>) -> bool {
    let sf = ball.struck_from.unwrap();
    let start = prev.unwrap_or(sf);
    let path = sub(ball.pos, sf);
    let n = np_norm2(path);
    if n < 1e-9 {
        return false;
    }
    if dot2(sub(pos, sf), path) / n < BLOCK_MIN_AHEAD {
        return false;
    }
    segment_gap(pos, start, ball.pos) < BLOCK_RADIUS
}

fn deflect(st: &mut GameState, ctx: &mut Ctx, blocker: usize, start: V2) {
    let speed = np_norm2(st.ball.velocity);
    if speed < EPS {
        return;
    }
    let mut v = div(st.ball.velocity, speed);
    let bpos = st.players[blocker].pos;
    let d = sub(start, bpos);
    let half_b = dot2(d, v);
    let c = dot2(d, d) - py_pow(BLOCK_RADIUS, 2.0);
    let disc = half_b * half_b - c;
    let n = if c <= 0.0 {
        neg(v)
    } else if disc < 0.0 {
        let side = sub(d, mul(v, half_b));
        let ns = np_norm2(side);
        if ns < EPS { neg(v) } else { div(side, ns) }
    } else {
        div(add(d, mul(v, -half_b - disc.sqrt())), BLOCK_RADIUS)
    };
    if dot2(v, n) < 0.0 {
        v = sub(v, mul(n, 2.0 * dot2(v, n)));
    }
    let aimed = if ctx.cfg.dice2 { crate::dice2::block_direction(st, ctx, blocker, speed) } else { None };
    if let Some(a) = aimed {
        v = a;
    } else {
        let pid = st.players[blocker].player_id;
        let angle = ctx.luck.uniform(st, "block_angle", pid, -BLOCK_SPREAD, BLOCK_SPREAD);
        let (c2, s2) = (crt::cos(angle), crt::sin(angle));
        v = [c2 * v[0] - s2 * v[1], s2 * v[0] + c2 * v[1]];
    }
    let tid = st.players[blocker].team_id;
    let pid = st.players[blocker].player_id;
    let b = &mut st.ball;
    b.velocity = mul(mul(v, speed), BLOCK_RESTITUTION);
    b.pos = add(bpos, mul(v, BLOCK_RADIUS));
    b.ground();
    b.state = BallState::InPass;
    b.is_cross = false;
    b.last_toucher_team_id = Some(tid);
    b.last_shooter_id = None;
    b.last_passer_id = None;
    b.intended_receiver_id = None;
    b.offside_suspects.clear();
    b.no_capture_id = Some(pid);
    b.no_capture_until = st.tick + BLOCK_LOCKOUT_TICKS;
    clear_restart_taker(b);
    st.ball_prev_pos = None;
}

pub fn nearest_on_path(point: V2, prev: Option<V2>, now: V2) -> V2 {
    let Some(prev) = prev else { return now };
    let ab = sub(now, prev);
    let n2 = dot2(ab, ab);
    let t = if n2 < 1e-12 { 0.0 } else { py_min(1.0, py_max(0.0, dot2(sub(point, prev), ab) / n2)) };
    add(prev, mul(ab, t))
}

fn reach_blocked(st: &GameState, i: usize, prev: Option<V2>) -> bool {
    if !crate::consts::kinematics::BODIES || st.ball.height > BODY_REACH_HEIGHT {
        return false;
    }
    let ppos = st.players[i].pos;
    let at = match prev {
        None => st.ball.pos,
        Some(prev) => {
            let ab = sub(st.ball.pos, prev);
            let n2 = dot2(ab, ab);
            let t = if n2 < 1e-12 { 0.0 } else { py_min(1.0, py_max(0.0, dot2(sub(ppos, prev), ab) / n2)) };
            add(prev, mul(ab, t))
        }
    };
    for (j, other) in st.players.iter().enumerate() {
        if j == i {
            continue;
        }
        if segment_gap(other.pos, ppos, at) < BODY_RADIUS {
            return true;
        }
    }
    false
}

/// resolve_bodies (with FB_PUSH, on in both configurations: push.resolve).
pub fn resolve_bodies(st: &mut GameState) {
    if !crate::consts::kinematics::BODIES {
        return;
    }
    assert!(crate::consts::push::PUSH, "resolve_bodies without FB_PUSH is not ported");
    crate::push::resolve(st);
}

#[inline]
pub fn segment_gap(point: V2, a: V2, b: V2) -> f64 {
    let ab = sub(b, a);
    let n2 = dot2(ab, ab);
    if n2 < 1e-12 {
        return np_norm2(sub(point, a));
    }
    let t = py_min(1.0, py_max(0.0, dot2(sub(point, a), ab) / n2));
    np_norm2(sub(point, add(a, mul(ab, t))))
}

fn parry(st: &mut GameState, ctx: &mut Ctx, k: usize, own_goal_x: f64) {
    let away = if own_goal_x < PITCH_LENGTH / 2.0 { 1.0 } else { -1.0 };
    let incoming = np_norm2(st.ball.velocity);
    let speed = incoming * GK_PARRY_RESTITUTION;
    if ctx.cfg.dice2 {
        let d = crate::dice2::parry_direction(st, ctx, k, own_goal_x, incoming);
        st.ball.velocity = mul(d, speed);
    } else {
        let pid = st.players[k].player_id;
        let angle = ctx.luck.uniform(st, "parry", pid, -GK_PARRY_SPREAD, GK_PARRY_SPREAD);
        st.ball.velocity = mul([away * crt::cos(angle), crt::sin(angle)], speed);
    }
    st.ball.pos = add(st.players[k].pos, mul(div(st.ball.velocity, py_max(speed, 1e-9)), 0.6));
    st.ball.ground();
    st.ball.state = BallState::InPass;
    st.ball.last_toucher_team_id = Some(st.players[k].team_id);
    st.ball.last_shooter_id = None;
    st.ball.last_passer_id = None;
    st.ball.intended_receiver_id = None;
    st.ball.offside_suspects.clear();
    clear_restart_taker(&mut st.ball);
    let name = st.players[k].name.clone();
    let tid = st.players[k].team_id;
    st.add_event("save", Some(tid), Some(name.clone()), format!("{name} saves"));
}

// ---- restarts -----------------------------------------------------------------------------------------------------

pub enum Restart {
    ThrowIn(V2),
    GoalLine(bool, f64),
    Offside(usize),
}

fn after_beat(st: &mut GameState, ctx: &mut Ctx, ball_rest: V2, restart: Restart) {
    let held: Vec<V2> = st.players.iter().map(|p| p.pos).collect();
    match restart {
        Restart::ThrowIn(pos) => throw_in(st, ctx, pos),
        Restart::GoalLine(left, out_y) => goal_line_restart(st, ctx, left, out_y),
        Restart::Offside(p) => offside_free_kick(st, ctx, p),
    }
    st.pending_places = Some(PendingPlaces {
        places: st.players.iter().map(|p| (p.player_id, p.pos)).collect(),
        ball: st.ball.pos,
    });
    for (p, h) in st.players.iter_mut().zip(held) {
        p.pos = h;
    }
    st.ball.pos = ball_rest;
    st.pending_places_at = st.restart_pause;
    st.restart_pause += DEAD_BALL_TICKS;
}

pub fn apply_pending_places(st: &mut GameState) {
    let pp = st.pending_places.take().expect("no pending places");
    for p in st.players.iter_mut() {
        if let Some((_, pos)) = pp.places.iter().find(|(id, _)| *id == p.player_id) {
            p.pos = *pos;
        }
    }
    st.ball.pos = pp.ball;
    st.ball.ground();
    st.dead_ball_motion = None;
}

pub fn step_dead_ball(st: &mut GameState) {
    let m = st.dead_ball_motion.clone().expect("no dead ball motion");
    let (mut pos, mut vel, mut height, vz) = crate::ball_flight::step(st.ball.pos, m.velocity, m.height, m.vz, DEAD_BALL_FRICTION, 0.0);
    if st.kickoff_pending {
        let depth = if pos[0] > PITCH_LENGTH / 2.0 {
            (RIGHT_GOAL_X, RIGHT_GOAL_X + GOAL_NET_DEPTH)
        } else {
            (LEFT_GOAL_X - GOAL_NET_DEPTH, LEFT_GOAL_X)
        };
        for (i, (lo, hi)) in [depth, (GOAL_TOP_Y, GOAL_BOTTOM_Y)].into_iter().enumerate() {
            if !(lo <= pos[i] && pos[i] <= hi) {
                pos[i] = py_min(py_max(pos[i], lo), hi);
                vel[i] = 0.0;
            }
        }
        height = py_min(height, CROSSBAR_HEIGHT);
    } else {
        for (i, top) in [(0usize, PITCH_LENGTH), (1usize, PITCH_WIDTH)] {
            let (lo, hi) = (-DEAD_BALL_LIMIT_M, top + DEAD_BALL_LIMIT_M);
            if !(lo <= pos[i] && pos[i] <= hi) {
                pos[i] = py_min(py_max(pos[i], lo), hi);
                vel = [0.0, 0.0];
            }
        }
    }
    st.ball.pos = pos;
    st.ball.height = height;
    st.ball.vz = vz;
    st.dead_ball_motion = Some(DeadBallMotion { velocity: vel, height, vz });
}

fn offside_free_kick(st: &mut GameState, ctx: &mut Ctx, offender: usize) {
    let oteam = st.players[offender].team_id;
    let defending_id = other_team_id(st, ctx, Some(oteam));
    let spot = st.players[offender].pos;
    let taker = nearest_player(st, spot, Some(defending_id), false);
    if st.rules_restart && crate::consts::restart_runs::RESTART_RUNS && taker.is_some() {
        // rules_restart (2026-12-02): set up on the run -- the opponents keep 9.15 m (restart_runs)
        st.ball.offside_suspects.clear();
        crate::restart_runs::begin(st, "offside", defending_id, taker.unwrap(), spot, None);
        st.restart_pause = 0;
        st.side_inc(oteam, "offsides");
        st.player_inc(offender, "offsides");
        let name = st.players[offender].name.clone();
        st.add_event("offside", Some(oteam), Some(name.clone()), format!("{name} is offside"));
        return;
    }
    if let Some(t) = taker {
        st.players[t].pos = spot;
    }
    give_possession(st, taker);
    mark_restart_taker(st, taker, "offside");
    st.ball.pos = spot;
    st.ball.offside_suspects.clear();
    st.restart_pause = OFFSIDE_PAUSE_TICKS;
    st.side_inc(oteam, "offsides");
    st.player_inc(offender, "offsides");
    let name = st.players[offender].name.clone();
    st.add_event("offside", Some(oteam), Some(name.clone()), format!("{name} is offside"));
}

fn throw_in(st: &mut GameState, ctx: &mut Ctx, restart_pos: V2) {
    let ltt = st.ball.last_toucher_team_id;
    let throw_team_id = other_team_id(st, ctx, ltt);
    assert!(crate::consts::restart_runs::RESTART_RUNS, "throw-ins without FB_RESTART_RUNS are not ported");
    let player = nearest_player(st, restart_pos, Some(throw_team_id), true).expect("no thrower");
    crate::restart_runs::begin(st, "throw_in", throw_team_id, player, restart_pos, None);
    st.restart_pause = 0;
    st.side_inc(throw_team_id, "throw_ins");
    let name = st.players[player].name.clone();
    let tname = st.team(throw_team_id).name.clone();
    st.add_event("throw_in", Some(throw_team_id), Some(name), format!("Throw-in to {tname}"));
}

fn goal_line_restart(st: &mut GameState, ctx: &mut Ctx, left_line: bool, out_y: f64) {
    let goal_x = if left_line { LEFT_GOAL_X } else { RIGHT_GOAL_X };
    let defending = team_defending_x(st, goal_x);
    let attacking_team_id = other_team_id(st, ctx, Some(defending));
    let last_team = st.ball.last_toucher_team_id;
    let (restart_pos, player, kind, restart_team_id);
    if last_team.is_none() || last_team == Some(defending) {
        let corner_y = if out_y < GOAL_CENTER_Y { 0.0 } else { PITCH_WIDTH };
        restart_pos = [goal_x, corner_y];
        player = nearest_player(st, restart_pos, Some(attacking_team_id), false);
        kind = "corner";
        restart_team_id = attacking_team_id;
    } else {
        let kick_x = if left_line { 6.0 } else { PITCH_LENGTH - 6.0 };
        restart_pos = [kick_x, GOAL_CENTER_Y];
        let gk = find_gk(st, defending);
        player = gk.or_else(|| nearest_player(st, restart_pos, Some(defending), false));
        kind = "goal_kick";
        restart_team_id = defending;
    }
    if kind == "goal_kick" && crate::consts::restart_runs::RESTART_RUNS && player.is_some() {
        let p = player.unwrap();
        crate::restart_runs::begin(st, "goal_kick", restart_team_id, p, restart_pos, Some(goal_x));
        st.restart_pause = 0;
        st.side_inc(restart_team_id, "goal_kicks");
        let name = st.players[p].name.clone();
        let tname = st.team(restart_team_id).name.clone();
        st.add_event("goal_kick", Some(restart_team_id), Some(name), format!("Goal kick to {tname}"));
        return;
    }
    if kind == "corner" && st.rules_restart && crate::consts::restart_runs::RESTART_RUNS && player.is_some() {
        // rules_restart (2026-12-02): set up on the run like a free kick (the opponents keep 9.15 m)
        let p = player.unwrap();
        crate::restart_runs::begin(st, "corner", restart_team_id, p, restart_pos, None);
        st.restart_pause = 0;
        st.side_inc(restart_team_id, "corners");
        let name = st.players[p].name.clone();
        let tname = st.team(restart_team_id).name.clone();
        st.add_event("corner", Some(restart_team_id), Some(name), format!("Corner to {tname}"));
        return;
    }
    if kind == "goal_kick" {
        restation_all(st);
    }
    if let Some(p) = player {
        st.players[p].pos = restart_pos;
    }
    give_possession(st, player);
    mark_restart_taker(st, player, kind);
    st.ball.pos = restart_pos;
    st.restart_pause = if kind == "goal_kick" { GOAL_KICK_PAUSE_TICKS } else { CORNER_PAUSE_TICKS };
    st.side_inc(restart_team_id, if kind == "corner" { "corners" } else { "goal_kicks" });
    let label = if kind == "corner" { "Corner" } else { "Goal kick" };
    let name = player.map(|p| st.players[p].name.clone());
    let tname = st.team(restart_team_id).name.clone();
    st.add_event(kind, Some(restart_team_id), name, format!("{label} to {tname}"));
}

fn goal_pause(st: &mut GameState) {
    st.dead_ball_motion = Some(DeadBallMotion { velocity: st.ball.velocity, height: st.ball.height, vz: st.ball.vz });
    st.ball.velocity = [0.0, 0.0];
    st.ball.state = BallState::Stationary;
    clear_restart_taker(&mut st.ball);
    st.kickoff_pending = true;
    st.restart_pause = GOAL_PAUSE_TICKS;
}

/// _kickoff_restart: the ball to the centre, the side that conceded kicks off.
pub fn kickoff_restart(st: &mut GameState, ctx: &mut Ctx) {
    st.dead_ball_motion = None;
    st.ball.pos = [52.5, 34.0];
    st.ball.velocity = [0.0, 0.0];
    st.ball.state = BallState::Stationary;
    st.ball.ground();
    let ltt = st.ball.last_toucher_team_id;
    let conceding = other_team_id(st, ctx, ltt);
    let cf = find_position(st, conceding, Position::CF);
    let player = cf.or_else(|| nearest_player(st, st.ball.pos, Some(conceding), false));
    restation_all(st);
    give_possession(st, player);
    mark_restart_taker(st, player, "kickoff");
    if let Some(p) = player {
        st.ball.pos = [52.5, 34.0];
        st.players[p].pos = [52.5, 34.0];
    }
    st.restart_pause = KICKOFF_PAUSE_TICKS;
    let name = player.map(|p| st.players[p].name.clone());
    let tname = st.team(conceding).name.clone();
    st.add_event("kickoff", Some(conceding), name, format!("Kick-off: {tname}"));
}

pub fn clamp_players_to_pitch(st: &mut GameState) {
    for p in st.players.iter_mut() {
        p.pos[0] = np_clip(p.pos[0], 0.0, PITCH_LENGTH);
        p.pos[1] = np_clip(p.pos[1], 0.0, PITCH_WIDTH);
    }
}

// ---- helpers ------------------------------------------------------------------------------------------------------

pub fn give_possession(st: &mut GameState, player: Option<usize>) {
    let Some(i) = player else { return };
    for p in st.players.iter_mut() {
        p.has_ball = false;
    }
    let pid = st.players[i].player_id;
    let p = &mut st.players[i];
    p.has_ball = true;
    st.ball.owner_id = Some(pid);
    st.ball.state = BallState::Stationary;
    st.ball.velocity = [0.0, 0.0];
    st.ball.ground();
    st.ball.is_cross = false;
    p.first_touch_speed = 0.0;
    p.first_touch_velocity = None;
    p.first_touch_height = 0.0;
}

pub fn nearest_player(st: &GameState, pos: V2, team_id: Option<i64>, outfield: bool) -> Option<usize> {
    let cands: Vec<usize> = if team_id == Some(st.home.team_id) {
        st.home.players.clone()
    } else if team_id == Some(st.away.team_id) {
        st.away.players.clone()
    } else {
        (0..st.players.len()).collect()
    };
    let (mut best, mut best_d) = (None, f64::INFINITY);
    for p in cands {
        if outfield && st.players[p].position == Position::GK {
            continue;
        }
        let d = np_norm2(sub(st.players[p].pos, pos));
        if d < best_d {
            best = Some(p);
            best_d = d;
        }
    }
    best
}

pub fn find_gk(st: &GameState, team_id: i64) -> Option<usize> {
    find_position(st, team_id, Position::GK)
}

pub fn find_position(st: &GameState, team_id: i64, pos: Position) -> Option<usize> {
    st.team(team_id).players.iter().copied().find(|&p| st.players[p].position == pos)
}

pub fn team_defending_x(st: &GameState, goal_x: f64) -> i64 {
    for t in [&st.home, &st.away] {
        let own = if t.direction == 1 { LEFT_GOAL_X } else { RIGHT_GOAL_X };
        if (own - goal_x).abs() < 1.0 {
            return t.team_id;
        }
    }
    st.home.team_id
}

pub fn other_team_id(st: &mut GameState, ctx: &mut Ctx, team_id: Option<i64>) -> i64 {
    match team_id {
        None => {
            if ctx.luck.random(st, "untracked_coin", 0) < 0.5 { st.home.team_id } else { st.away.team_id }
        }
        Some(t) => {
            if t == st.home.team_id { st.away.team_id } else { st.home.team_id }
        }
    }
}

fn record_goal(st: &mut GameState, ctx: &mut Ctx, conceding_goal_x: f64) {
    let conceding = team_defending_x(st, conceding_goal_x);
    let scoring = other_team_id(st, ctx, Some(conceding));
    if scoring == st.home.team_id {
        st.home_score += 1;
    } else {
        st.away_score += 1;
    }
    st.side_inc(scoring, "goals");
    if st.ball.shot_from_cross && st.ball.cross_team_id == Some(scoring) && st.tick - st.ball.cross_tick <= 240 {
        st.side_inc(scoring, "cross_goals");
    }
    st.ball.shot_from_cross = false;
    let scorer = st.ball.last_toucher_team_id;
    let mut scorer_name = None;
    let shooter_id = st.ball.last_shooter_id.or(st.ball.owner_id);
    if let Some(sid) = shooter_id {
        if let Some(s) = st.idx(sid) {
            scorer_name = Some(st.players[s].name.clone());
            if st.players[s].team_id == scoring {
                st.player_inc(s, "goals");
            }
        }
    }
    let sname = st.team(scoring).name.clone();
    let own_goal = scorer.is_some() && scorer != Some(scoring);
    let mut detail = format!("GOAL! {sname} {}-{}", st.home_score, st.away_score);
    if own_goal {
        detail.push_str(" (own goal)");
    }
    st.add_event("goal", Some(scoring), scorer_name, detail);
}

fn restation_team(st: &mut GameState, team_id: i64) {
    for p in st.squad(team_id) {
        let pl = &mut st.players[p];
        pl.pos = pl.assigned_pos;
        pl.velocity = [0.0, 0.0];
        pl.last_off_ball_target = None;
    }
}

pub fn restation_all(st: &mut GameState) {
    restation_team(st, st.home.team_id);
    restation_team(st, st.away.team_id);
    for tid in [st.home.team_id, st.away.team_id] {
        let line = crate::offside::offside_line(st, st.team(tid));
        let dir = st.team(tid).direction as f64;
        for p in st.squad(tid) {
            if (st.players[p].pos[0] - line) * dir > 0.0 {
                st.players[p].pos = [line, st.players[p].pos[1]];
            }
        }
    }
}

pub fn in_penalty_area(pos: V2, goal_x: f64) -> bool {
    let depth = (pos[0] - goal_x).abs();
    depth <= PENALTY_AREA_DEPTH && PENALTY_AREA_TOP <= pos[1] && pos[1] <= PENALTY_AREA_BOTTOM
}

pub fn clear_opponents_from_box(st: &mut GameState, keeper_team_id: i64, goal_x: f64) {
    for p in st.players.iter_mut() {
        if p.team_id == keeper_team_id || !in_penalty_area(p.pos, goal_x) {
            continue;
        }
        let edge_x = if goal_x < PITCH_LENGTH / 2.0 {
            goal_x + PENALTY_AREA_DEPTH + BOX_CLEARANCE
        } else {
            goal_x - PENALTY_AREA_DEPTH - BOX_CLEARANCE
        };
        let out_x = (p.pos[0] - edge_x).abs();
        let top_gap = (p.pos[1] - (PENALTY_AREA_TOP - BOX_CLEARANCE)).abs();
        let bottom_gap = (p.pos[1] - (PENALTY_AREA_BOTTOM + BOX_CLEARANCE)).abs();
        if out_x <= py_min(top_gap, bottom_gap) {
            p.pos = [edge_x, p.pos[1]];
        } else if top_gap <= bottom_gap {
            p.pos = [p.pos[0], PENALTY_AREA_TOP - BOX_CLEARANCE];
        } else {
            p.pos = [p.pos[0], PENALTY_AREA_BOTTOM + BOX_CLEARANCE];
        }
        p.pos = [np_clip(p.pos[0], 0.0, PITCH_LENGTH), np_clip(p.pos[1], 0.0, PITCH_WIDTH)];
        p.velocity = [0.0, 0.0];
        p.last_off_ball_target = None;
    }
}

// ---- Python twins for the parity checks ---------------------------------------------------------------------------

fn cfg_of(name: &str) -> PyResult<crate::config::Config> {
    crate::config::Config::by_name(name).ok_or_else(|| pyo3::exceptions::PyValueError::new_err("config: league|arena"))
}

/// physics_op(config, state, op): one physics step on the canonical state; the state back.
#[pyfunction]
fn physics_op<'py>(py: Python<'py>, config: &str, d: &Bound<'py, PyDict>, op: &str) -> PyResult<Bound<'py, PyDict>> {
    let mut st = crate::bridge::load(d)?;
    let mut ctx = Ctx::new(cfg_of(config)?);
    match op {
        "ball_update" => {
            let delta = compute_ball_update(&st.ball);
            apply_ball_update(&mut st.ball, delta);
        }
        "resolve_possession" => resolve_possession(&mut st, &mut ctx),
        "clamp" => clamp_players_to_pitch(&mut st),
        "restation_all" => restation_all(&mut st),
        "kickoff_restart" => kickoff_restart(&mut st, &mut ctx),
        _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {op}"))),
    }
    crate::bridge::dump(py, &st)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(physics_op, m)?)?;
    Ok(())
}
