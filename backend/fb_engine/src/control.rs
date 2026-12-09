//! decisions/control.py: the first touch (hardness, easy speed, trap / strike errors, redirect, jumps), plus
//! candidates.dribble_top_speed / dribble_nudge.
//!
//! Functions of a player take `&Player` (`&st.players[i]`).  Left out: TOUCH_COUNTS (measurement only).
//! TOUCH_TEAMS and PHYSICS_TEAMS are None in both configurations (env FB_TOUCH_TEAMS unset): touch_side is always
//! true and physics_for is TOUCH_PHYSICS.

use crate::consts::constants as C;
use crate::consts::decisions_control as K;
use crate::models::Player;
use crate::num::{crt, dot2, py_max, py_min, py_pow, V2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[inline]
fn hyp(v: V2) -> f64 {
    crt::c_hypot(v[0], v[1]) // np.hypot
}

/// strike_weight(came_from, kick, in_air)
pub fn strike_weight(came_from: Option<V2>, kick: Option<V2>, in_air: bool) -> f64 {
    if !K::STRIKE_DIRECTION {
        return 1.0;
    }
    let (a, b) = match (came_from, kick) {
        (Some(a), Some(b)) => (a, b),
        _ => return 1.0,
    };
    let (na, nb) = (hyp(a), hyp(b));
    if na < 1e-9 || nb < 1e-9 {
        return 1.0;
    }
    let cos = dotp(a, b) / (na * nb);
    let behind = if in_air { C::STRIKE_BEHIND_AIR } else { C::STRIKE_BEHIND };
    C::STRIKE_HEAD_ON + (behind - C::STRIKE_HEAD_ON) * (1.0 - cos) / 2.0
}

/// blind_share(came_from, kick, in_air, air, ground)
pub fn blind_share(came_from: Option<V2>, kick: Option<V2>, in_air: bool, air: Option<f64>, ground: Option<f64>) -> f64 {
    if !(K::STRIKE_DIRECTION && K::STRIKE_BLIND) {
        return 0.0;
    }
    let (a, b) = match (came_from, kick) {
        (Some(a), Some(b)) => (a, b),
        _ => return 0.0,
    };
    let (na, nb) = (hyp(a), hyp(b));
    if na < 1e-9 || nb < 1e-9 {
        return 0.0;
    }
    let cos = dotp(a, b) / (na * nb);
    let full = if in_air { air.unwrap_or(C::STRIKE_BLIND_AIR) } else { ground.unwrap_or(C::STRIKE_BLIND_GROUND) };
    full * py_max(0.0, -cos)
}

/// strike_error_factor(player, kick)
pub fn strike_error_factor(player: &Player, kick: Option<V2>) -> f64 {
    if player.first_touch_speed <= 0.0 {
        return 1.0;
    }
    let mut hard = hardness(player.first_touch_speed, player);
    if player.first_touch_height > C::CONTROL_HEIGHT {
        hard = py_max(hard, 0.5);
    }
    let mut factor =
        1.0 + C::FIRST_TIME_ERROR_GAIN * hard * strike_weight(came_from(player), kick, player.first_touch_height > 0.0);
    if K::STRIKE_BLIND {
        factor += C::STRIKE_BLIND_ERROR * blind_share(came_from(player), kick, player.first_touch_height > 0.0, None, None);
    }
    factor
}

/// came_from(player): None with nothing pending.
pub fn came_from(player: &Player) -> Option<V2> {
    let v = player.first_touch_velocity?;
    if player.first_touch_speed <= 0.0 {
        return None;
    }
    Some([-(v[0] - player.velocity[0]), -(v[1] - player.velocity[1])])
}

/// planned_first_time_quality(receiver, incoming, kick, in_air, doubt, blind)
pub fn planned_first_time_quality(receiver: &Player, incoming: V2, kick: Option<V2>, in_air: bool, doubt: f64, blind: f64) -> f64 {
    let rel = [incoming[0] - receiver.velocity[0], incoming[1] - receiver.velocity[1]];
    let speed = hyp(rel);
    let nrel = [-rel[0], -rel[1]];
    first_time_quality(speed, receiver, strike_weight(Some(nrel), kick, in_air), doubt)
        * (1.0 - py_min(0.95, blind * blind_share(Some(nrel), kick, in_air, None, None)))
}

/// strike_speed(player, kick, speed)
pub fn strike_speed(player: &Player, kick: V2, speed: f64) -> f64 {
    if !K::STRIKE_DIRECTION {
        return speed;
    }
    let came = came_from(player);
    let nk = hyp(kick);
    let came = match came {
        Some(c) if !(nk < 1e-9) => c,
        _ => return speed,
    };
    let toward = dotp(came, kick) / nk;
    let (lo, hi) = (C::STRIKE_SPEED_RANGE[0], C::STRIKE_SPEED_RANGE[1]);
    py_min(hi * speed, py_max(lo * speed, speed + C::STRIKE_REBOUND * toward))
}

/// easy_speed(player)
pub fn easy_speed(player: &Player) -> f64 {
    let skill = py_min(1.0, py_max(0.0, player.dribbling / 100.0));
    C::CONTROL_EASY_SPEED * (1.0 - C::CONTROL_SKILL_SPAN / 2.0 + C::CONTROL_SKILL_SPAN * skill)
}

/// hardness(speed, player)
pub fn hardness(speed: f64, player: &Player) -> f64 {
    let easy = easy_speed(player);
    if speed <= easy {
        return 0.0;
    }
    py_min(1.0, (speed - easy) / py_max(C::CONTROL_HARD_SPEED - easy, 1e-9))
}

/// control_probability(speed, player)
pub fn control_probability(speed: f64, player: &Player) -> f64 {
    1.0 - (1.0 - C::CONTROL_MIN_P) * hardness(speed, player)
}

/// first_time_quality(speed, player, weight, doubt)
pub fn first_time_quality(speed: f64, player: &Player, weight: f64, doubt: f64) -> f64 {
    py_max(0.05, 1.0 - (1.0 - C::FIRST_TIME_MIN_Q) * doubt * py_min(1.0, hardness(speed, player) * weight))
}

/// trap_probability(player)
pub fn trap_probability(player: &Player) -> f64 {
    if player.first_touch_height > C::CONTROL_HEIGHT {
        return 0.0;
    }
    let mut p = control_probability(player.first_touch_speed, player);
    if player.first_touch_height > 0.0 {
        p *= C::AERIAL_CONTROL_FACTOR;
    }
    p
}

/// touch_side(team_id): TOUCH_TEAMS is None
pub fn touch_side(_team_id: i64) -> bool {
    true
}

/// physics_for(team_id): PHYSICS_TEAMS is None
pub fn physics_for(_team_id: i64) -> bool {
    K::TOUCH_PHYSICS
}

/// touch_probability(player, way)
pub fn touch_probability(player: &Player, way: V2) -> f64 {
    let p = trap_probability(player);
    let v = match player.first_touch_velocity {
        Some(v) if !(p <= 0.0) => v,
        _ => return p,
    };
    let rel = [v[0] - player.velocity[0], v[1] - player.velocity[1]];
    let (nr, nw) = (hyp(rel), hyp(way));
    if nr < 1e-9 || nw < 1e-9 {
        return p;
    }
    let cos = dotp(rel, way) / (nr * nw);
    let weight = C::FIRST_TOUCH_ALONG + (C::FIRST_TOUCH_TURNED - C::FIRST_TOUCH_ALONG) * (1.0 - cos) / 2.0;
    py_pow(p, weight)
}

/// comfortable_strike(dist, receiver, friction)
pub fn comfortable_strike(dist: f64, receiver: &Player, friction: f64) -> f64 {
    let a = C::CONTROL_COMFORT * easy_speed(receiver);
    if friction <= 0.0 {
        return a;
    }
    let b = a - friction / 2.0;
    let t = (-b + (b * b + 2.0 * friction * dist).sqrt()) / friction;
    a + friction * t
}

/// relative_speed(ball_velocity, player_velocity)
pub fn relative_speed(ball_velocity: V2, player_velocity: V2) -> f64 {
    hyp([ball_velocity[0] - player_velocity[0], ball_velocity[1] - player_velocity[1]])
}

/// ball_physics.carry_distance(speed, friction) with the default stop threshold (private copy; origin ball_physics.py)
fn carry_distance(speed: f64, friction: f64) -> f64 {
    let stop = C::BALL_STOP_THRESHOLD;
    let eps = crate::consts::ball_physics::P_EPS;
    if speed < eps || speed <= stop {
        return 0.0;
    }
    if friction <= eps {
        return f64::INFINITY;
    }
    let n = ((speed - stop) / friction).floor() + 1.0;
    let n = if n < (speed / friction).floor() { n } else { (speed / friction).floor() }; // min(n, floor(speed / friction))
    if n <= 0.0 {
        return 0.0;
    }
    n * speed - friction * n * (n + 1.0) / 2.0
}

/// roll_distance(speed)
pub fn roll_distance(speed: f64) -> f64 {
    if speed > 0.0 {
        carry_distance(py_max(0.0, speed), C::DRIBBLE_FRICTION_COEFF)
    } else {
        0.0
    }
}

/// jump_share(speed, player, aerial)
pub fn jump_share(speed: f64, player: &Player, aerial: bool) -> f64 {
    jump_share_g(speed, player, aerial, false, 1.0)
}

/// jump_share(speed, player, aerial, graded_on, cap)
pub fn jump_share_g(speed: f64, player: &Player, aerial: bool, graded_on: bool, cap: f64) -> f64 {
    if graded_on {
        return py_min(cap, graded_share(speed, player, aerial));
    }
    let e = C::TOUCH_JUMP_HARD * hardness(speed, player);
    if aerial { e / C::AERIAL_CONTROL_FACTOR } else { e }
}

/// jump_speed(speed, player, aerial, read)
pub fn jump_speed(speed: f64, player: &Player, aerial: bool, read: f64) -> f64 {
    jump_speed_g(speed, player, aerial, read, false, 1.0)
}

/// jump_speed(speed, player, aerial, read, graded_on, cap)
pub fn jump_speed_g(speed: f64, player: &Player, aerial: bool, read: f64, graded_on: bool, cap: f64) -> f64 {
    read * jump_share_g(speed, player, aerial, graded_on, cap) * speed
}

/// pending_jump(player, read)
pub fn pending_jump(player: &Player, read: f64) -> f64 {
    pending_jump_g(player, read, false, None)
}

/// pending_jump(player, read, graded_on, way)
pub fn pending_jump_g(player: &Player, read: f64, graded_on: bool, way: Option<V2>) -> f64 {
    if player.first_touch_speed <= 0.0 || player.first_touch_height > C::CONTROL_HEIGHT {
        return 0.0;
    }
    let cap = if graded_on && way.is_some() { turn_back_cap(incoming_relative(player), way) } else { 1.0 };
    jump_speed_g(player.first_touch_speed, player, player.first_touch_height > 0.0, read, graded_on, cap)
}

/// candidates.dribble_top_speed(player): his fastest pace WITH the ball (origin: decisions/candidates.py)
pub fn dribble_top_speed(player: &Player) -> f64 {
    let skill = py_min(1.0, py_max(0.0, player.dribbling / 100.0));
    player.speed * (C::DRIBBLE_PACE_POOR + (C::DRIBBLE_PACE_GREAT - C::DRIBBLE_PACE_POOR) * skill)
}

/// candidates.dribble_nudge(touch) (origin: decisions/candidates.py); PACE is const (decisions/pace.py)
pub fn dribble_nudge(touch: f64) -> f64 {
    let nudge = C::DRIBBLE_NUDGE as f64;
    if !crate::consts::decisions_pace::PACE {
        return nudge;
    }
    // min(DRIBBLE_NUDGE, touch, max(CAPTURE_RADIUS + 0.1, 0.5 * touch)): the first smallest wins
    let m = py_max(C::CAPTURE_RADIUS + 0.1, 0.5 * touch);
    let mut r = nudge;
    if touch < r {
        r = touch;
    }
    if m < r {
        r = m;
    }
    r
}

/// touch_jump_extra(player, touch, speed, jump)
pub fn touch_jump_extra(player: &Player, touch: f64, speed: f64, jump: f64) -> f64 {
    if jump <= 0.0 {
        return 0.0;
    }
    let t = py_max(C::DRIBBLE_TOUCH_INTERVAL, touch / py_max(dribble_top_speed(player), 1e-9));
    py_max(0.0, py_min(jump * t, roll_distance(speed + jump) - roll_distance(speed)))
}

/// incoming_relative(player): None with nothing pending
pub fn incoming_relative(player: &Player) -> Option<V2> {
    let v = player.first_touch_velocity?;
    if player.first_touch_speed <= 0.0 {
        return None;
    }
    Some([v[0] - player.velocity[0], v[1] - player.velocity[1]])
}

/// redirect(incoming_rel, kick)
pub fn redirect(incoming_rel: Option<V2>, kick: V2) -> V2 {
    redirect_with(incoming_rel, kick, C::STRIKE_REBOUND)
}

/// redirect(incoming_rel, kick, rebound): HEAD_REBOUND for a header (GameState.aerial)
pub fn redirect_with(incoming_rel: Option<V2>, kick: V2, rebound: f64) -> V2 {
    let k = kick;
    let s = hyp(k);
    let u = match incoming_rel {
        Some(u) if !(s < 1e-9) => u,
        _ => return k,
    };
    let n = [k[0] / s, k[1] / s];
    let un = dotp(u, n);
    let across = [u[0] - un * n[0], u[1] - un * n[1]];
    let floor = if un < 0.0 { rebound * -un } else { un };
    let m = py_max(s, floor);
    [n[0] * m + C::REDIRECT_CARRY * across[0], n[1] * m + C::REDIRECT_CARRY * across[1]]
}

/// aim_off(incoming_rel, wanted, read)
pub fn aim_off(incoming_rel: Option<V2>, wanted: V2, read: f64) -> V2 {
    let w = wanted;
    let u = match incoming_rel {
        Some(u) => u,
        None => return w,
    };
    let carry = C::REDIRECT_CARRY * read;
    let mut k = w;
    for _ in 0..6 {
        let nk = hyp(k);
        if nk < 1e-9 {
            return w;
        }
        let n = [k[0] / nk, k[1] / nk];
        let un = dotp(u, n);
        k = [w[0] - carry * (u[0] - un * n[0]), w[1] - carry * (u[1] - un * n[1])];
    }
    k
}

/// redirect_floor(incoming_rel, way)
pub fn redirect_floor(incoming_rel: Option<V2>, way: V2) -> f64 {
    redirect_floor_with(incoming_rel, way, C::STRIKE_REBOUND)
}

/// redirect_floor(incoming_rel, way, rebound)
pub fn redirect_floor_with(incoming_rel: Option<V2>, way: V2, rebound: f64) -> f64 {
    let u = match incoming_rel {
        Some(u) => u,
        None => return 0.0,
    };
    let nw = hyp(way);
    if nw < 1e-9 {
        return 0.0;
    }
    let un = dotp(u, [way[0] / nw, way[1] / nw]);
    if un < 0.0 { rebound * -un } else { un }
}

/// head_reach(pace, height, friction): how far a ball headed flat at `pace` from `height` goes before it stops
pub fn head_reach(pace: f64, height: f64, friction: f64) -> f64 {
    let (pts, _) = crate::ball_flight::trajectory([0.0, 0.0], [pace, 0.0], height, 0.0, friction, K::HEAD_REACH_TICKS as usize);
    pts[pts.len() - 1][0]
}

/// planned_header_pace(incoming, runner_velocity, way): header_pace for a ball he has not got yet
pub fn planned_header_pace(incoming: V2, runner_velocity: V2, way: V2) -> f64 {
    let nw = hyp(way);
    if nw < 1e-9 {
        return C::HEAD_DRIVE;
    }
    let n = [way[0] / nw, way[1] / nw];
    let run = dotp(runner_velocity, n);
    let un = dotp([incoming[0] - runner_velocity[0], incoming[1] - runner_velocity[1]], n);
    let off = if un < 0.0 { C::HEAD_DRIVE + C::HEAD_REBOUND * -un } else { py_max(C::HEAD_DRIVE, un) };
    py_max(C::HEAD_MIN_PACE, off + run)
}

/// graded_fraction(speed, player, in_air): 0..1 from his easy speed to TOUCH_NO_CONTROL_SPEED (the graded touch)
pub fn graded_fraction(speed: f64, player: &Player, in_air: bool) -> f64 {
    let easy = easy_speed(player);
    let f = py_min(1.0, py_max(0.0, (speed - easy) / py_max(C::TOUCH_NO_CONTROL_SPEED - easy, 1e-9)));
    if in_air { py_min(1.0, f / C::AERIAL_CONTROL_FACTOR) } else { f }
}

/// graded_share(speed, player, in_air): the share of the pace he cannot cushion, f^2 (in the air / AERIAL_CONTROL_FACTOR)
pub fn graded_share(speed: f64, player: &Player, in_air: bool) -> f64 {
    let easy = easy_speed(player);
    let f = py_min(1.0, py_max(0.0, (speed - easy) / py_max(C::TOUCH_NO_CONTROL_SPEED - easy, 1e-9)));
    let e = f * f;
    if in_air { py_min(1.0, e / C::AERIAL_CONTROL_FACTOR) } else { e }
}

/// graded_aim_sd(speed, player, in_air): his aim error on a touch under the graded touch
pub fn graded_aim_sd(speed: f64, player: &Player, in_air: bool) -> f64 {
    C::TOUCH_AIM_ERROR + (C::TOUCH_AIM_ERROR_MAX - C::TOUCH_AIM_ERROR) * graded_fraction(speed, player, in_air)
}

/// turn_back_cap(incoming_rel, way): all of its pace sent on or across, down to BLOCK_RESTITUTION straight back
pub fn turn_back_cap(incoming_rel: Option<V2>, way: Option<V2>) -> f64 {
    let (a, b) = match (incoming_rel, way) {
        (Some(a), Some(b)) => (a, b),
        _ => return 1.0,
    };
    let (na, nb) = (hyp(a), hyp(b));
    if na < 1e-9 || nb < 1e-9 {
        return 1.0;
    }
    let cos = (a[0] * b[0] + a[1] * b[1]) / (na * nb);
    if cos >= 0.0 { 1.0 } else { 1.0 + (1.0 - C::BLOCK_RESTITUTION) * cos }
}

/// strike_floor(player, kick, graded_on): the least angle error of a first-time strike under the graded touch
pub fn strike_floor(player: &Player, kick: Option<V2>, graded_on: bool) -> f64 {
    let b = match kick {
        Some(b) => b,
        None => return 0.0,
    };
    if !graded_on || player.first_touch_speed <= 0.0 || player.first_touch_height > C::CONTROL_HEIGHT {
        return 0.0;
    }
    let u = match incoming_relative(player) {
        Some(u) => u,
        None => return 0.0,
    };
    let (na, nb) = (hyp(u), hyp(b));
    if na < 1e-9 || nb < 1e-9 {
        return 0.0;
    }
    let cos = (u[0] * b[0] + u[1] * b[1]) / (na * nb);
    let w = py_min(1.0, 1.0 - cos);
    graded_aim_sd(player.first_touch_speed, player, player.first_touch_height > 0.0) * w
}

/// heads_it(player, state): his pending ball is a header under the aerial physics (GameState.aerial)
pub fn heads_it(player: &Player, aerial: bool) -> bool {
    aerial && player.first_touch_height > C::CONTROL_HEIGHT
}

/// chest_high(player, state): above the waist, below a header (GameState.aerial): only brought down
pub fn chest_high(player: &Player, aerial: bool) -> bool {
    aerial && C::VOLLEY_HEIGHT < player.first_touch_height && player.first_touch_height <= C::CONTROL_HEIGHT
}

/// header_pace(player, way): the hardest a header goes along `way` (constants HEAD_*), his run along it included
pub fn header_pace(player: &Player, way: V2) -> f64 {
    let nw = hyp(way);
    if nw < 1e-9 {
        return C::HEAD_DRIVE;
    }
    let n = [way[0] / nw, way[1] / nw];
    let run = dotp(player.velocity, n);
    let off = match incoming_relative(player) {
        None => C::HEAD_DRIVE,
        Some(u) => {
            let un = dotp(u, n);
            if un < 0.0 { C::HEAD_DRIVE + C::HEAD_REBOUND * -un } else { py_max(C::HEAD_DRIVE, un) }
        }
    };
    py_max(C::HEAD_MIN_PACE, off + run)
}

// ---- Python twins (functions of the state take the canonical dict) --------------------------------------------

fn player_of(d: &Bound<PyDict>, pi: usize) -> PyResult<Player> {
    let mut st = crate::bridge::load(d)?;
    Ok(st.players.swap_remove(pi))
}

#[pyfunction]
fn tw_strike_weight(a: Option<V2>, k: Option<V2>, in_air: bool) -> f64 { strike_weight(a, k, in_air) }
#[pyfunction]
#[pyo3(signature = (a, k, in_air, air=None, ground=None))]
fn tw_blind_share(a: Option<V2>, k: Option<V2>, in_air: bool, air: Option<f64>, ground: Option<f64>) -> f64 {
    blind_share(a, k, in_air, air, ground)
}
#[pyfunction]
#[pyo3(signature = (d, pi, kick=None))]
fn tw_strike_error_factor(d: &Bound<PyDict>, pi: usize, kick: Option<V2>) -> PyResult<f64> {
    Ok(strike_error_factor(&player_of(d, pi)?, kick))
}
#[pyfunction]
fn tw_came_from(d: &Bound<PyDict>, pi: usize) -> PyResult<Option<V2>> { Ok(came_from(&player_of(d, pi)?)) }
#[pyfunction]
fn tw_planned_first_time_quality(d: &Bound<PyDict>, pi: usize, incoming: V2, kick: Option<V2>, in_air: bool, doubt: f64, blind: f64) -> PyResult<f64> {
    Ok(planned_first_time_quality(&player_of(d, pi)?, incoming, kick, in_air, doubt, blind))
}
#[pyfunction]
fn tw_strike_speed(d: &Bound<PyDict>, pi: usize, kick: V2, speed: f64) -> PyResult<f64> {
    Ok(strike_speed(&player_of(d, pi)?, kick, speed))
}
#[pyfunction]
fn tw_easy_speed(d: &Bound<PyDict>, pi: usize) -> PyResult<f64> { Ok(easy_speed(&player_of(d, pi)?)) }
#[pyfunction]
fn tw_hardness(d: &Bound<PyDict>, pi: usize, speed: f64) -> PyResult<f64> { Ok(hardness(speed, &player_of(d, pi)?)) }
#[pyfunction]
fn tw_control_probability(d: &Bound<PyDict>, pi: usize, speed: f64) -> PyResult<f64> {
    Ok(control_probability(speed, &player_of(d, pi)?))
}
#[pyfunction]
fn tw_first_time_quality(d: &Bound<PyDict>, pi: usize, speed: f64, weight: f64, doubt: f64) -> PyResult<f64> {
    Ok(first_time_quality(speed, &player_of(d, pi)?, weight, doubt))
}
#[pyfunction]
fn tw_trap_probability(d: &Bound<PyDict>, pi: usize) -> PyResult<f64> { Ok(trap_probability(&player_of(d, pi)?)) }
#[pyfunction]
fn tw_touch_probability(d: &Bound<PyDict>, pi: usize, way: V2) -> PyResult<f64> {
    Ok(touch_probability(&player_of(d, pi)?, way))
}
#[pyfunction]
fn tw_comfortable_strike(d: &Bound<PyDict>, pi: usize, dist: f64, friction: f64) -> PyResult<f64> {
    Ok(comfortable_strike(dist, &player_of(d, pi)?, friction))
}
#[pyfunction]
fn tw_relative_speed(a: V2, b: V2) -> f64 { relative_speed(a, b) }
#[pyfunction]
fn tw_roll_distance(speed: f64) -> f64 { roll_distance(speed) }
#[pyfunction]
fn tw_jump_share(d: &Bound<PyDict>, pi: usize, speed: f64, aerial: bool) -> PyResult<f64> {
    Ok(jump_share(speed, &player_of(d, pi)?, aerial))
}
#[pyfunction]
fn tw_jump_speed(d: &Bound<PyDict>, pi: usize, speed: f64, aerial: bool, read: f64) -> PyResult<f64> {
    Ok(jump_speed(speed, &player_of(d, pi)?, aerial, read))
}
#[pyfunction]
fn tw_pending_jump(d: &Bound<PyDict>, pi: usize, read: f64) -> PyResult<f64> { Ok(pending_jump(&player_of(d, pi)?, read)) }
#[pyfunction]
fn tw_dribble_top_speed(d: &Bound<PyDict>, pi: usize) -> PyResult<f64> { Ok(dribble_top_speed(&player_of(d, pi)?)) }
#[pyfunction]
fn tw_dribble_nudge(touch: f64) -> f64 { dribble_nudge(touch) }
#[pyfunction]
fn tw_touch_jump_extra(d: &Bound<PyDict>, pi: usize, touch: f64, speed: f64, jump: f64) -> PyResult<f64> {
    Ok(touch_jump_extra(&player_of(d, pi)?, touch, speed, jump))
}
#[pyfunction]
fn tw_incoming_relative(d: &Bound<PyDict>, pi: usize) -> PyResult<Option<V2>> { Ok(incoming_relative(&player_of(d, pi)?)) }
#[pyfunction]
fn tw_redirect(u: Option<V2>, kick: V2) -> V2 { redirect(u, kick) }
#[pyfunction]
fn tw_aim_off(u: Option<V2>, wanted: V2, read: f64) -> V2 { aim_off(u, wanted, read) }
#[pyfunction]
fn tw_redirect_floor(u: Option<V2>, way: V2) -> f64 { redirect_floor(u, way) }
#[pyfunction]
fn tw_touch_side(team_id: i64) -> bool { touch_side(team_id) }
#[pyfunction]
fn tw_physics_for(team_id: i64) -> bool { physics_for(team_id) }

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tw_strike_weight, m)?)?;
    m.add_function(wrap_pyfunction!(tw_blind_share, m)?)?;
    m.add_function(wrap_pyfunction!(tw_strike_error_factor, m)?)?;
    m.add_function(wrap_pyfunction!(tw_came_from, m)?)?;
    m.add_function(wrap_pyfunction!(tw_planned_first_time_quality, m)?)?;
    m.add_function(wrap_pyfunction!(tw_strike_speed, m)?)?;
    m.add_function(wrap_pyfunction!(tw_easy_speed, m)?)?;
    m.add_function(wrap_pyfunction!(tw_hardness, m)?)?;
    m.add_function(wrap_pyfunction!(tw_control_probability, m)?)?;
    m.add_function(wrap_pyfunction!(tw_first_time_quality, m)?)?;
    m.add_function(wrap_pyfunction!(tw_trap_probability, m)?)?;
    m.add_function(wrap_pyfunction!(tw_touch_probability, m)?)?;
    m.add_function(wrap_pyfunction!(tw_comfortable_strike, m)?)?;
    m.add_function(wrap_pyfunction!(tw_relative_speed, m)?)?;
    m.add_function(wrap_pyfunction!(tw_roll_distance, m)?)?;
    m.add_function(wrap_pyfunction!(tw_jump_share, m)?)?;
    m.add_function(wrap_pyfunction!(tw_jump_speed, m)?)?;
    m.add_function(wrap_pyfunction!(tw_pending_jump, m)?)?;
    m.add_function(wrap_pyfunction!(tw_dribble_top_speed, m)?)?;
    m.add_function(wrap_pyfunction!(tw_dribble_nudge, m)?)?;
    m.add_function(wrap_pyfunction!(tw_touch_jump_extra, m)?)?;
    m.add_function(wrap_pyfunction!(tw_incoming_relative, m)?)?;
    m.add_function(wrap_pyfunction!(tw_redirect, m)?)?;
    m.add_function(wrap_pyfunction!(tw_aim_off, m)?)?;
    m.add_function(wrap_pyfunction!(tw_redirect_floor, m)?)?;
    m.add_function(wrap_pyfunction!(tw_touch_side, m)?)?;
    m.add_function(wrap_pyfunction!(tw_physics_for, m)?)?;
    Ok(())
}

/// `a @ b` of two 2-vectors in NumPy (BLAS ddot): num::dot2, but a zero result is +0.0 (the sum starts at 0.0), where
/// dot2 gives -0.0 when both products are -0.0.
#[inline]
fn dotp(a: V2, b: V2) -> f64 {
    dot2(a, b) + 0.0
}
