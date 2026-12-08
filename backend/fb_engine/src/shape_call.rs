//! decisions/shape_call.py: the back caller's shape call (made in APPLY, read by the next tick's decisions).

use crate::config::Ctx;
use crate::consts::constants::*;
use crate::consts::decisions_shape_call::{SHAPE_CALL, SHAPE_FUNNEL};
use crate::mind::{c, of};
use crate::models::{GameState, Position, ShapeCall};
use crate::num::*;

#[inline]
fn depth_of(point: V2, direction: i64) -> f64 {
    let own_goal_x = if direction == 1 { LEFT_GOAL_X } else { RIGHT_GOAL_X };
    (point[0] - own_goal_x) * direction as f64
}

#[inline]
fn clip01(v: f64) -> f64 {
    py_min(1.0, py_max(0.0, v))
}

fn outlet(st: &GameState, outfield: &[usize], dir: i64, previous: Option<&ShapeCall>) -> i64 {
    let mut top = outfield[0];
    for &p in &outfield[1..] {
        if depth_of(st.players[p].pos, dir) > depth_of(st.players[top].pos, dir) {
            top = p;
        }
    }
    if let Some(prev) = previous {
        for &p in outfield {
            if Some(st.players[p].player_id) == prev.outlet_id
                && depth_of(st.players[p].pos, dir) >= depth_of(st.players[top].pos, dir) - SHAPE_CALL_OUTLET_KEEP_M
            {
                return st.players[p].player_id;
            }
        }
    }
    st.players[top].player_id
}

/// make_call: what the back caller calls now, from where the ball is.
pub fn make_call(st: &mut GameState, ctx: &mut Ctx, tid: i64, previous: Option<&ShapeCall>) -> ShapeCall {
    let dir = st.team(tid).direction;
    let outfield: Vec<usize> = st.team(tid).players.iter().copied().filter(|&p| st.players[p].position != Position::GK).collect();
    let key = |p: usize| depth_of(st.players[p].pos, dir) + 0.5 * (st.players[p].pos[1] - GOAL_CENTER_Y).abs();
    let mut caller = outfield[0];
    for &p in &outfield[1..] {
        if key(p) < key(caller) {
            caller = p;
        }
    }
    let ball = st.ball.pos;
    let ball_depth = depth_of(ball, dir);
    let mut slots: Vec<f64> = outfield.iter().map(|&p| depth_of(st.players[p].assigned_pos, dir)).collect();
    slots.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let back = slots[0];
    let front = slots[(BLOCK_FRONT_RANK as usize).min(slots.len() - 1)];
    let follow = COMPACT_SLIDE_NEUTRAL * py_pow(st.team(tid).tactics.get("compactness"), COMPACT_SLIDE_GAIN);
    let slid = back + (ball_depth - PITCH_LENGTH / 2.0) * py_min(0.95, SHAPE_BLOCK_SLIDE_X * follow);
    let weight = clip01((LINE_FADE_FAR - ball_depth) / (LINE_FADE_FAR - DANGER_FAR));
    let mind = of(st, tid, None, ctx.mind_ball, false);
    let floor = mind.get(c("LINE_SHARE")) * ball_depth;
    let mut line = py_max(BLOCK_LINE_MIN, slid + weight * py_max(0.0, floor - slid));
    line = crate::depth::called_line(st, tid, line, ball_depth);
    let room = ball_depth - mind.get(c("RECOVER_DEPTH")) - line;
    let length = py_min(1.0, py_max(BLOCK_LENGTH_MIN, room / py_max(front - back, 1e-6)));
    let offset = ball[1] - GOAL_CENTER_Y;
    let near = BLOCK_ACROSS_NEAR + (1.0 - BLOCK_ACROSS_NEAR) * clip01(ball_depth / DANGER_FAR);
    let across = offset * py_min(0.95, SHAPE_BLOCK_SLIDE_Y * follow) * near;
    let squeeze = clip01((BLOCK_SQUEEZE_FAR - ball_depth) / (BLOCK_SQUEEZE_FAR - DANGER_FAR));
    let width = 1.0 - (1.0 - BLOCK_WIDTH_MIN) * squeeze;
    let mut narrow = 0.0;
    if SHAPE_FUNNEL {
        let own_goal_x = if dir == 1 { LEFT_GOAL_X } else { RIGHT_GOAL_X };
        let level = crate::off_ball::danger_level(st, tid, own_goal_x);
        let mind = of(st, tid, None, ctx.mind_ball, false);
        let call_level = mind.get(c("NARROW_CALL_LEVEL"));
        let on = level >= call_level
            || (previous.is_some_and(|p| p.narrow > 0.0) && level >= NARROW_RELEASE * call_level);
        narrow = if on { mind.get(c("NARROW_SHARE")) } else { 0.0 };
    }
    let ys: Vec<f64> = outfield.iter().map(|&p| st.players[p].assigned_pos[1]).collect();
    let tick = st.tick;
    ShapeCall {
        caller_id: st.players[caller].player_id, made_tick: tick, heard_tick: tick + SHAPE_CALL_HEAR_TICKS, ball,
        line, back, length, across, width, centre_y: py_sum(&ys) / outfield.len() as f64,
        outlet_id: Some(outlet(st, &outfield, dir, previous)), previous: None, narrow,
    }
}

fn station(st: &GameState, p: usize, call: &ShapeCall, dir: i64) -> V2 {
    let pl = &st.players[p];
    let length = if Some(pl.player_id) == call.outlet_id { 1.0 } else { call.length };
    let depth = call.line + (depth_of(pl.assigned_pos, dir) - call.back) * length;
    let own_goal_x = if dir == 1 { LEFT_GOAL_X } else { RIGHT_GOAL_X };
    let y = call.centre_y + call.across + (pl.assigned_pos[1] - call.centre_y) * call.width;
    let mut s = [py_min(PITCH_LENGTH, py_max(0.0, own_goal_x + dir as f64 * depth)), py_min(PITCH_WIDTH, py_max(0.0, y))];
    if call.narrow > 1e-9 {
        s[1] = GOAL_CENTER_Y + (s[1] - GOAL_CENTER_Y) * (1.0 - call.narrow);
    }
    s
}

/// called_station: his slot put through the call, part way from the last one while the team moves to it.
pub fn called_station(st: &GameState, p: usize, call: &ShapeCall, dir: i64, tick: i64) -> V2 {
    let s = station(st, p, call, dir);
    if let Some(prev) = &call.previous {
        let done = (tick - call.heard_tick) as f64 / SHAPE_CALL_EASE_TICKS as f64;
        if done < 1.0 {
            let before = station(st, p, prev, dir);
            return add(before, mul(sub(s, before), py_max(0.0, done)));
        }
    }
    s
}

/// update_shape_calls: hear the call that has arrived, and make a new one if it is time.
pub fn update_shape_calls(st: &mut GameState, ctx: &mut Ctx) {
    if !SHAPE_CALL {
        return;
    }
    for tid in [st.home.team_id, st.away.team_id] {
        let _ = of(st, tid, None, ctx.mind_ball, true); // mind.enter(team)
        let wpos = st.shape_calls_waiting.iter().position(|(t, _)| *t == tid);
        let mut waiting_live = wpos.is_some();
        if let Some(wp) = wpos {
            if st.tick >= st.shape_calls_waiting[wp].1.heard_tick {
                let (_, mut w) = st.shape_calls_waiting.remove(wp);
                let cur = st.shape_calls.iter().position(|(t, _)| *t == tid);
                w.previous = cur.map(|k| {
                    let mut p = st.shape_calls[k].1.clone();
                    p.previous = None;
                    Box::new(p)
                });
                match cur {
                    Some(k) => st.shape_calls[k].1 = w,
                    None => st.shape_calls.push((tid, w)),
                }
                waiting_live = false;
            }
        }
        let cur = st.shape_calls.iter().position(|(t, _)| *t == tid);
        let Some(k) = cur else {
            let call = make_call(st, ctx, tid, None);
            st.shape_calls.push((tid, call));
            continue;
        };
        if waiting_live {
            continue;
        }
        let current = st.shape_calls[k].1.clone();
        let since = st.tick - current.made_tick;
        let g = sub(st.ball.pos, current.ball);
        let moved = crt::c_hypot(g[0], g[1]);
        if since >= SHAPE_CALL_TICKS || (since >= SHAPE_CALL_MIN_TICKS && moved >= SHAPE_CALL_BALL_M) {
            let call = make_call(st, ctx, tid, Some(&current));
            match st.shape_calls_waiting.iter().position(|(t, _)| *t == tid) {
                Some(w) => st.shape_calls_waiting[w].1 = call,
                None => st.shape_calls_waiting.push((tid, call)),
            }
        }
    }
}

// ---- twins (parity checks): `w` is a loaded state (fe.w_load) --------------------------------------------------

use crate::wstate::WState;
use pyo3::prelude::*;

fn new_ctx(w: &WState, cfg: &str) -> PyResult<Ctx> {
    let c = crate::config::Config::by_name(cfg).ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("config {cfg}")))?;
    let mut ctx = Ctx::new(c);
    ctx.mind_ball = Some(w.st.ball.pos);
    Ok(ctx)
}

/// update_shape_calls(state): the state after is `ob_dump(w)`.
#[pyfunction]
fn sc_update_shape_calls(mut w: PyRefMut<WState>, cfg: &str) -> PyResult<()> {
    let mut ctx = new_ctx(&w, cfg)?;
    update_shape_calls(&mut w.st, &mut ctx);
    Ok(())
}

/// called_station(player, the team's current call, team, tick); None without a call.
#[pyfunction]
fn sc_called_station(w: PyRef<WState>, pi: usize, tick: i64) -> Option<V2> {
    let tid = w.st.players[pi].team_id;
    let call = w.st.shape_calls.iter().find(|(t, _)| *t == tid).map(|(_, c)| c)?;
    Some(called_station(&w.st, pi, call, w.st.team(tid).direction, tick))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sc_update_shape_calls, m)?)?;
    m.add_function(wrap_pyfunction!(sc_called_station, m)?)?;
    Ok(())
}
