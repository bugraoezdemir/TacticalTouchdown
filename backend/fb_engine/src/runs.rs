//! decisions/runs.py (phase 3; for now what APPLY needs: set_runner_runs and _bend_point).

use crate::consts::constants::{JOIN_ARRIVE_M, JOIN_BEND_MIN_M, PITCH_LENGTH, PITCH_WIDTH, TOUCHLINE_MARGIN};
use crate::mind::Mind;
use crate::models::{BallState, GameState, Player, Position};
use crate::num::*;
use crate::tunables::ci;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;
use crate::consts::constants as C;

/// One run judged this tick: (runner id, spot, the point beyond the line for a run in behind).
pub type Run = (i64, V2, Option<V2>);

/// _bend_point: the middle point of a bent run to `spot`, or None for a straight one.
pub fn bend_point(st: &mut GameState, p: usize, spot: V2) -> Option<V2> {
    let tid = st.players[p].team_id;
    let bend = crate::mind::of(st, tid, Some(p), None, false).get(crate::mind::c("JOIN_BEND"));
    if bend == 0.0 {
        return None;
    }
    let start = st.players[p].pos;
    let run = sub(spot, start);
    let length = crt::c_hypot(run[0], run[1]);
    if length < JOIN_BEND_MIN_M {
        return None;
    }
    let mut side = div([-run[1], run[0]], length);
    let middle = add(start, div(run, 2.0));
    if side[1] * (if middle[1] >= PITCH_WIDTH / 2.0 { 1.0 } else { -1.0 }) < 0.0 {
        side = neg(side);
    }
    let mut via = add(middle, mul(mul(side, bend), length));
    via[0] = py_min(py_max(via[0], TOUCHLINE_MARGIN), PITCH_LENGTH - TOUCHLINE_MARGIN);
    via[1] = py_min(py_max(via[1], TOUCHLINE_MARGIN), PITCH_WIDTH - TOUCHLINE_MARGIN);
    Some(via)
}

/// set_runner_runs: each runner calls for the ball on his own run; a kept run gets its new spot if it moved; a run
/// no longer chosen is dropped.
pub fn set_runner_runs(st: &mut GameState, team_id: i64, runs: &[Run]) {
    for p in st.squad(team_id) {
        let pid = st.players[p].player_id;
        let wanted = runs.iter().find(|r| r.0 == pid);
        let has_spot = st.players[p].attack_call.as_ref().map(|c| c.spot.is_some());
        match wanted {
            Some(&(_, spot, beyond)) => {
                if has_spot != Some(true) {
                    crate::signals::emit_attack_call(st, pid, pid, Some(spot), None);
                    st.side_inc(team_id, "runs");
                    if st.players[p].attack_call.is_some() {
                        let via = bend_point(st, p, spot);
                        let c = st.players[p].attack_call.as_mut().unwrap();
                        c.via = via;
                        c.behind = beyond;
                    }
                } else {
                    let cs = st.players[p].attack_call.as_ref().unwrap().spot.unwrap();
                    if py_hypot(spot[0] - cs[0], spot[1] - cs[1]) > JOIN_ARRIVE_M {
                        let tick = st.tick;
                        let via = bend_point(st, p, spot);
                        let c = st.players[p].attack_call.as_mut().unwrap();
                        c.spot = Some(spot);
                        c.arrived_tick = None;
                        c.best_gap = f64::INFINITY;
                        c.best_tick = tick;
                        c.via = via;
                        c.behind = beyond;
                    } else {
                        st.players[p].attack_call.as_mut().unwrap().behind = beyond;
                    }
                }
            }
            None => {
                if has_spot == Some(true) {
                    st.players[p].attack_call = None;
                }
            }
        }
    }
}

/// team_in_possession: the team whose move it is (the owner's, else whoever last played it) and the owner.
pub fn team_in_possession(st: &GameState) -> (Option<i64>, Option<usize>) {
    let owner = st.ball.owner_id.and_then(|o| st.idx(o));
    let tid = match owner {
        Some(o) => Some(st.players[o].team_id),
        None => st.ball.last_toucher_team_id,
    };
    (tid, owner)
}

/// calling_spot: where a calling runner is going right now, or None if he is not on a called run.
pub fn calling_spot(st: &GameState, p: usize) -> Option<V2> {
    let mate = &st.players[p];
    let call = mate.attack_call.as_ref()?;
    if !crate::consts::decisions_runs::RUNNER_CALLS || call.spot.is_none() || call.sender_id != mate.player_id {
        return None;
    }
    Some(crate::signals::join_spot_now(call, st))
}

// ════════════════════════════════════════════════════════════════════════════════════════════════
// decide_runs and everything under it (porter J)
//
// Port notes:
// * INERTIA is on in both configurations (consts::kinematics::INERTIA): the `else` branches of `_beyond` and `_judge`
//   (plain hypot races, FB_INERTIA=0) are left out.
// * `_mind.enter(team)` in `_judge` -> `mind::of(.., None, None, true)`; `_mind.of(team)` -> `of(.., None, None, false)`
//   (the variant `enter` cached on the team); `_mind.of(team, m)` -> `of(.., Some(m), ..)`, held in the row.
// ════════════════════════════════════════════════════════════════════════════════════════════════

const I_JOIN_RACE_TAU: usize = ci("JOIN_RACE_TAU");
const I_JOIN_MIN_GAIN: usize = ci("JOIN_MIN_GAIN");
const I_JOIN_RISK_EXPONENT: usize = ci("JOIN_RISK_EXPONENT");
const I_JOIN_REST_DEFENCE: usize = ci("JOIN_REST_DEFENCE");
const I_JOIN_DIAGONAL: usize = ci("JOIN_DIAGONAL");
const I_JOIN_INSIDE: usize = ci("JOIN_INSIDE");
const I_JOIN_BEHIND: usize = ci("JOIN_BEHIND");
const I_JOIN_BEHIND_CREDIT: usize = ci("JOIN_BEHIND_CREDIT");
const I_JOIN_BEHIND_DEPTH_M: usize = ci("JOIN_BEHIND_DEPTH_M");
const I_JOIN_CROSS_CREDIT: usize = ci("JOIN_CROSS_CREDIT");
const I_JOIN_SPACE_EXP: usize = ci("JOIN_SPACE_EXP");
const I_JOIN_LANE_EXP: usize = ci("JOIN_LANE_EXP");
const I_JOIN_REACH_TAU: usize = ci("JOIN_REACH_TAU");
const I_JOIN_STICKY: usize = ci("JOIN_STICKY");
const I_RUN_CLAIM_RADIUS: usize = ci("RUN_CLAIM_RADIUS");

/// np.min of a non-empty float array (NaN propagates).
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

/// np.allclose(a, b) of two 2-vectors (rtol 1e-5, atol 1e-8).
fn allclose2(a: V2, b: V2) -> bool {
    (0..2).all(|k| (a[k] - b[k]).abs() <= 1e-8 + 1e-5 * b[k].abs())
}

/// Python's `(a0, a1) > (b0, b1)` for (float, int) keys.
fn tuple_gt(a: (f64, i64), b: (f64, i64)) -> bool {
    if a.0 != b.0 { a.0 > b.0 } else { a.1 > b.1 }
}

/// np.sign
fn np_sign(x: f64) -> f64 {
    if x.is_nan() { x } else if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 }
}

/// 1 / (1 + np.exp(np.clip(x, -50, 50)))
fn race_share(x: f64) -> f64 {
    1.0 / (1.0 + crt::exp(np_clip(x, -50.0, 50.0)))
}

// temporary copy of off_ball._clamp_to_pitch: replace at merge
fn clamp_to_pitch(p: V2) -> V2 {
    [py_min(PITCH_LENGTH, py_max(0.0, p[0])), py_min(PITCH_WIDTH, py_max(0.0, p[1]))]
}

// temporary copy of off_ball._we_have_the_ball: replace at merge
fn we_have_the_ball(st: &GameState, team_id: i64) -> bool {
    match st.ball.owner_id.and_then(|o| st.get_player(o)) {
        Some(o) => o.team_id == team_id,
        None => st.ball.last_toucher_team_id == Some(team_id),
    }
}

// temporary copy of off_ball._hold_onside: replace at merge
fn hold_onside(p: V2, onside_x: f64, direction: i64) -> V2 {
    if (p[0] - onside_x) * direction as f64 <= 0.0 { p } else { [onside_x, p[1]] }
}

// temporary copy of off_ball._shape_anchor: replace at merge
/// The assigned position, slid toward the ball -- and never offside.
pub fn shape_anchor(st: &GameState, p: usize, team_id: i64) -> V2 {
    let team = st.team(team_id);
    let player = &st.players[p];
    let follow = C::COMPACT_SLIDE_NEUTRAL * py_pow(crate::tunables::compactness_bias(player, team), C::COMPACT_SLIDE_GAIN);
    let slide_x = (st.ball.pos[0] - C::PITCH_LENGTH / 2.0) * py_min(0.95, C::SHAPE_BLOCK_SLIDE_X * follow);
    let slide_y = (st.ball.pos[1] - C::PITCH_WIDTH / 2.0) * py_min(0.95, C::SHAPE_BLOCK_SLIDE_Y * follow);
    let mut anchor = clamp_to_pitch(add(player.assigned_pos, [slide_x, slide_y]));
    let level = if we_have_the_ball(st, team_id) { crate::depth::offensive(team) } else { crate::depth::defensive(team) };
    let dx = crate::depth::station_shift(player, team, level);
    if dx != 0.0 {
        anchor = clamp_to_pitch(add(anchor, [dx, 0.0]));
    }
    hold_onside(anchor, crate::offside::onside_limit(st, team, None), team.direction)
}

/// arrows_of(team): {player id: (dx, dy)} from the team's custom_runs, turned round with the team (insertion order;
/// a repeated slot keeps its first position and takes its last value, as a Python dict does).
pub fn arrows_of(st: &GameState, team_id: i64) -> Vec<(i64, V2)> {
    let team = st.team(team_id);
    let d = team.direction as f64;
    let mut out: Vec<(i64, V2)> = Vec::new();
    for &(slot, dx, dy) in &team.tactics.custom_runs {
        if 0 <= slot && (slot as usize) < team.players.len() {
            let pid = st.players[team.players[slot as usize]].player_id;
            let v = [d * dx, d * dy];
            match out.iter().position(|e| e.0 == pid) {
                Some(k) => out[k].1 = v,
                None => out.push((pid, v)),
            }
        }
    }
    out
}

/// arrow_segment(player, team, state, arrow): his arrow on the pitch now, from his station as the shape has it.
pub fn arrow_segment(st: &GameState, p: usize, team_id: i64, arrow: V2) -> (V2, V2) {
    let start = shape_anchor(st, p, team_id);
    let mut end = add(start, arrow);
    end[0] = py_min(py_max(end[0], C::TOUCHLINE_MARGIN), C::PITCH_LENGTH - C::TOUCHLINE_MARGIN);
    end[1] = py_min(py_max(end[1], C::TOUCHLINE_MARGIN), C::PITCH_WIDTH - C::TOUCHLINE_MARGIN);
    (start, end)
}

/// _segment_distance(points, a, b)
pub fn segment_distance(points: &[V2], a: V2, b: V2) -> Vec<f64> {
    let ab = sub(b, a);
    let n = dot2(ab, ab);
    if n < 1e-9 {
        return points.iter().map(|p| crt::c_hypot(p[0] - a[0], p[1] - a[1])).collect();
    }
    points
        .iter()
        .map(|p| {
            // (points - a) @ ab: one row is a dot product; several rows go through BLAS gemv, which fuses the second
            // product into the first (measured: fma(x, b0, y * b1), 0 differences in 600k rows)
            let d = sub(*p, a);
            let dotv = if points.len() == 1 { dot2(d, ab) } else { d[0].mul_add(ab[0], d[1] * ab[1]) };
            let t = np_clip(dotv / n, 0.0, 1.0);
            let proj = [a[0] + t * ab[0], a[1] + t * ab[1]];
            crt::c_hypot(p[0] - proj[0], p[1] - proj[1])
        })
        .collect()
}

/// _arrow_spots(player, team, state, start, end): points along the arrow (the end, two thirds, a third), held onside.
pub fn arrow_spots(st: &GameState, p: usize, team_id: i64, start: V2, end: V2) -> Vec<V2> {
    let team = st.team(team_id);
    let line = crate::offside::onside_limit(st, team, None);
    let pos = st.players[p].pos;
    let mut out = Vec::new();
    let delta = sub(end, start);
    for q in [end, add(start, mul(delta, 2.0 / 3.0)), add(start, div(delta, 3.0))] {
        let (mut x, y) = (q[0], q[1]);
        if (x - line) * team.direction as f64 > 0.0 {
            x = line;
        }
        if py_hypot(x - pos[0], y - pos[1]) >= 3.0 {
            out.push([x, y]);
        }
    }
    out
}

/// _run_shape(mate, pts, team, state, mm): his mind's taste in runs, a multiplier per spot.
pub fn run_shape(st: &GameState, mi: usize, pts: &[V2], team_id: i64, mm: &Mind) -> Vec<f64> {
    let (diag, inside, behind_m) = (mm.get(I_JOIN_DIAGONAL), mm.get(I_JOIN_INSIDE), mm.get(I_JOIN_BEHIND));
    if diag == 1.0 && inside == 1.0 && behind_m == 1.0 {
        return vec![1.0; pts.len()];
    }
    let team = st.team(team_id);
    let d = team.direction as f64;
    let mate = &st.players[mi];
    let mid = PITCH_WIDTH / 2.0;
    let line = if behind_m != 1.0 { crate::offside::onside_limit(st, team, None) } else { 0.0 };
    pts.iter()
        .map(|p| {
            let dx = (p[0] - mate.pos[0]) * d;
            let dy = p[1] - mate.pos[1];
            let share = np_minimum(degrees(crt::atan2(dy.abs(), np_maximum(dx, 1e-9))), 60.0) / 60.0;
            let inward = np_sign((mate.pos[1] - mid).abs() - (p[1] - mid).abs());
            let mut out = crt::pow(diag, share) * crt::pow(inside, inward * share);
            if behind_m != 1.0 {
                let behind = (p[0] - line).abs() <= 0.5 && dy.abs() <= 0.5 && dx >= 5.0;
                if behind {
                    out *= behind_m;
                }
            }
            out
        })
        .collect()
}

/// _on_cross_ground(point, team, mm)
pub fn on_cross_ground(point: V2, direction: i64, mm: &Mind) -> bool {
    if mm.get(I_JOIN_CROSS_CREDIT) <= 0.0 {
        return false;
    }
    let up = if direction == 1 { point[0] } else { PITCH_LENGTH - point[0] };
    up >= PITCH_LENGTH - C::CROSS_GROUND_DEPTH_M && (point[1] - PITCH_WIDTH / 2.0).abs() >= C::CROSS_WIDE
}

/// _beyond(m, pts, team, state, mm, outfield, OP, OV, OS): for his spots on the offside line, the point beyond the
/// line in the same channel and his chance of being first there: (points with NaN for the other spots, P(first)).
pub fn beyond(st: &mut GameState, mi: usize, pts: &[V2], team_id: i64, mm: &Mind, outfield_idx: &[usize])
              -> Option<(Vec<V2>, Vec<f64>)> {
    let _prof = crate::prof::scope("runs::beyond");
    let d = st.team(team_id).direction;
    let line = crate::offside::onside_limit(st, st.team(team_id), None);
    let far = py_min(py_max(line + d as f64 * mm.get(I_JOIN_BEHIND_DEPTH_M), C::TOUCHLINE_MARGIN), C::PITCH_LENGTH - C::TOUCHLINE_MARGIN);
    if (far - line) * (d as f64) < C::JOIN_BEHIND_MIN_M {
        return None;
    }
    let on: Vec<bool> = pts.iter().map(|p| (p[0] - line).abs() <= 0.5).collect();
    if !on.iter().any(|&b| b) {
        return None;
    }
    let mut bb: Vec<V2> = vec![[f64::NAN, f64::NAN]; pts.len()];
    for i in 0..pts.len() {
        if on[i] {
            bb[i] = [far, pts[i][1]];
        }
    }
    let tau = crate::mind::of(st, team_id, None, None, false).get(I_JOIN_RACE_TAU);
    let s: &GameState = st;
    let m = &s.players[mi];
    let fs = crate::kinematics::foresight(None, None);
    let outfield: Vec<&Player> = outfield_idx.iter().map(|&o| &s.players[o]).collect();
    let fo = crate::kinematics::faces_if(&outfield, fs);
    let face_m = crate::kinematics::face_if(m, fs);
    let mut first = vec![0.0; pts.len()];
    for i in 0..pts.len() {
        if !on[i] {
            continue;
        }
        let b = bb[i];
        let mine = crate::kinematics::reach_ticks(m.pos, m.velocity, py_max(m.speed, 1e-9), b, 0.0, face_m);
        let theirs = if outfield.is_empty() {
            f64::INFINITY
        } else {
            crate::kinematics::reach_min(&outfield, fo.as_deref(), b, 0.0)
        };
        first[i] = race_share((mine - theirs) / tau);
    }
    Some((bb, first))
}

struct Row {
    m: usize,
    pts: Vec<V2>,
    ticks: Vec<f64>,
    first: Vec<f64>,
    arrow: Vec<f64>,
    will: f64,
    mm: Arc<Mind>,
    shape: Vec<f64>,
    bpts: Option<Vec<V2>>,
    bfirst: Option<Vec<f64>>,
}

struct Opt {
    pid: i64,
    m: usize,
    pts: Vec<V2>,
    score: Vec<f64>,
    will: f64,
    bp: Option<Vec<V2>>,
}

/// decide_runs(state): (team id, runs) for the side in possession, or None when no runs are judged this tick.
pub fn decide_runs(st: &mut GameState) -> Option<(i64, Vec<Run>)> {
    if st.tick % C::JOIN_REJUDGE_TICKS != 0 {
        return None;
    }
    let (tid, owner) = team_in_possession(st);
    let tid = tid?;
    Some((tid, judge(st, tid, owner)))
}

/// _judge(team, owner, state): who in the side in possession makes which run.
pub fn judge(st: &mut GameState, tid: i64, owner: Option<usize>) -> Vec<Run> {
    let _prof = crate::prof::scope("runs::judge");
    use crate::interception::route_survival_many;
    let _ = crate::mind::of(st, tid, None, None, true); // _mind.enter(team)

    let attack_call = st.team(tid).tactics.get("attack_call");
    let budget = (C::JOIN_PER_SETTING * py_min(C::TACTIC_BIAS_MAX, py_max(C::TACTIC_BIAS_MIN, attack_call)) + 0.5).trunc() as i64;
    if budget <= 0 {
        return Vec::new();
    }
    let direction = st.team(tid).direction;
    let goal_x = if direction == 1 { C::PITCH_LENGTH } else { 0.0 };
    let opp_idx: Vec<usize> = crate::offside::opponents_of(st, tid).to_vec();
    let mut busy: Vec<i64> = Vec::new();
    if let Some(o) = owner {
        busy.push(st.players[o].player_id);
    }
    if st.ball.owner_id.is_none() && st.ball.state == BallState::InPass {
        if let Some(r) = st.ball.intended_receiver_id {
            busy.push(r);
        }
    }
    let mates: Vec<usize> = st.team(tid).players.iter().copied().filter(|&q| st.players[q].position != Position::GK).collect();
    let arrows = arrows_of(st, tid);
    let outfield_idx: Vec<usize> = opp_idx.iter().copied().filter(|&o| st.players[o].speed > 1e-9).collect();
    let fs = crate::kinematics::foresight(None, None);

    let mut rows: Vec<Row> = Vec::new();
    for &mi in &mates {
        let pid = st.players[mi].player_id;
        if busy.contains(&pid) || st.tick < st.players[mi].join_cooldown_until {
            continue;
        }
        let mut spots = crate::playmaking::run_spots(st, mi, tid);
        let mut seg: Option<(V2, V2)> = None;
        if let Some(a) = arrows.iter().find(|e| e.0 == pid) {
            let sg = arrow_segment(st, mi, tid, a.1);
            spots.extend(arrow_spots(st, mi, tid, sg.0, sg.1));
            seg = Some(sg);
        }
        let cur_spot = st.players[mi].attack_call.as_ref().and_then(|c| c.spot);
        let running = cur_spot.is_some();
        if let Some(sp) = cur_spot {
            spots.push(sp);
        }
        if spots.is_empty() {
            continue;
        }
        let pts = spots;
        let tau = crate::mind::of(st, tid, None, None, false).get(I_JOIN_RACE_TAU);
        let (ticks, t_opp) = {
            let _prof = crate::prof::scope("runs::judge.races");
            let s: &GameState = st;
            let m = &s.players[mi];
            let outfield: Vec<&Player> = outfield_idx.iter().map(|&o| &s.players[o]).collect();
            let fo = crate::kinematics::faces_if(&outfield, fs);
            let face_m = crate::kinematics::face_if(m, fs);
            let ticks: Vec<f64> = pts.iter().map(|&p| crate::kinematics::reach_ticks(m.pos, m.velocity, py_max(m.speed, 1e-9), p, 0.0, face_m)).collect();
            let t_opp: Vec<f64> = pts
                .iter()
                .map(|&p| {
                    if outfield.is_empty() {
                        f64::INFINITY
                    } else {
                        crate::kinematics::reach_min(&outfield, fo.as_deref(), p, 0.0)
                    }
                })
                .collect();
            (ticks, t_opp)
        };
        let first: Vec<f64> = (0..pts.len()).map(|i| race_share((ticks[i] - t_opp[i]) / tau)).collect();
        let mut ours: Vec<bool> = first.iter().map(|&f| f >= C::JOIN_MIN_RACE).collect();
        let mm = crate::mind::of(st, tid, Some(mi), None, false);
        let mut bres: Option<(Vec<V2>, Vec<f64>)> = None;
        if mm.get(I_JOIN_BEHIND_CREDIT) > 0.0 {
            bres = beyond(st, mi, &pts, tid, &mm, &outfield_idx);
            if let Some((_, bf)) = &bres {
                for i in 0..ours.len() {
                    ours[i] = ours[i] || bf[i] >= C::JOIN_MIN_RACE;
                }
            }
        }
        if running {
            let n = ours.len();
            ours[n - 1] = true;
        }
        if !ours.iter().any(|&b| b) {
            continue;
        }
        let arrow: Vec<f64> = match &seg {
            Some((a, b)) => segment_distance(&pts, *a, *b)
                .iter()
                .map(|&d| 1.0 + C::RUN_ARROW_WEIGHT * crt::exp(-0.5 * np_pow(d / C::RUN_ARROW_SIGMA, 2.0)))
                .collect(),
            None => vec![1.0; pts.len()],
        };
        let sel = |v: &Vec<f64>| -> Vec<f64> { (0..v.len()).filter(|&i| ours[i]).map(|i| v[i]).collect() };
        let selp = |v: &Vec<V2>| -> Vec<V2> { (0..v.len()).filter(|&i| ours[i]).map(|i| v[i]).collect() };
        let kpts = selp(&pts);
        let shape = run_shape(st, mi, &kpts, tid, &mm);
        let will = crate::tunables::attack_call_bias(&st.players[mi], st.team(tid));
        rows.push(Row {
            m: mi,
            ticks: sel(&ticks),
            first: sel(&first),
            arrow: sel(&arrow),
            will,
            mm,
            shape,
            bpts: bres.as_ref().map(|(b, _)| selp(b)),
            bfirst: bres.as_ref().map(|(_, f)| sel(f)),
            pts: kpts,
        });
    }
    if rows.is_empty() {
        return Vec::new();
    }

    // the side's own mind (cached by enter): JOIN_MIN_GAIN, JOIN_RISK_EXPONENT, JOIN_REST_DEFENCE
    let tm = crate::mind::of(st, tid, None, None, false);
    let s: &GameState = st;
    let ball = s.ball.pos;
    let opponents: Vec<&Player> = opp_idx.iter().map(|&o| &s.players[o]).collect();
    let mut allpts: Vec<V2> = rows.iter().map(|r| s.players[r.m].pos).collect();
    for r in &rows {
        allpts.extend(r.pts.iter().copied());
    }
    let gaps: Vec<f64> = allpts.iter().map(|p| crt::c_hypot(p[0] - ball[0], p[1] - ball[1])).collect();
    let paces = crate::ball_physics::nominal_pass_speeds(C::BALL_FRICTION_COEFF, &gaps);
    let lanes = route_survival_many(ball, &allpts, &paces, C::BALL_FRICTION_COEFF, &opponents, None, false);
    let (mut vals, spaces) = crate::pursuit::values_spaces(&allpts, goal_x, &opponents, C::SPACE_RADIUS);
    // which row each point belongs to: the rows' own positions, then their spots
    let mut whose: Vec<usize> = (0..rows.len()).collect();
    for (r, row) in rows.iter().enumerate() {
        whose.extend(std::iter::repeat(r).take(row.pts.len()));
    }
    let mut cross_ref: Option<f64> = None;
    if rows.iter().any(|r| r.mm.get(I_JOIN_CROSS_CREDIT) > 0.0) {
        let cr = crate::value::position_value([goal_x - direction as f64 * C::CROSS_SETUP_SPOT_M, C::PITCH_WIDTH / 2.0], goal_x);
        cross_ref = Some(cr);
        for (i, &r) in whose.iter().enumerate() {
            if on_cross_ground(allpts[i], direction, &rows[r].mm) {
                vals[i] = py_max(vals[i], rows[r].mm.get(I_JOIN_CROSS_CREDIT) * cr);
            }
        }
    }
    let worth: Vec<f64> = if rows.iter().any(|r| r.mm.get(I_JOIN_SPACE_EXP) != 1.0 || r.mm.get(I_JOIN_LANE_EXP) != 1.0) {
        (0..allpts.len())
            .map(|i| {
                let mm = &rows[whose[i]].mm;
                crt::pow(np_maximum(lanes[i], 0.0), mm.get(I_JOIN_LANE_EXP))
                    * (vals[i] * py_pow(py_max(spaces[i], 0.0), mm.get(I_JOIN_SPACE_EXP)))
            })
            .collect()
    } else {
        (0..allpts.len()).map(|i| lanes[i] * (vals[i] * spaces[i])).collect()
    };

    // The space behind the line, for the spots on it (JOIN_BEHIND_CREDIT): lane x value x space x P(first) there.
    let mut behind_worth: std::collections::HashMap<(usize, usize), f64> = std::collections::HashMap::new();
    let mut who: Vec<(usize, usize)> = Vec::new();
    for (r, row) in rows.iter().enumerate() {
        if let Some(b) = &row.bpts {
            for (k, p) in b.iter().enumerate() {
                if p[0].is_finite() {
                    who.push((r, k));
                }
            }
        }
    }
    if !who.is_empty() {
        let bb: Vec<V2> = who.iter().map(|&(r, k)| rows[r].bpts.as_ref().unwrap()[k]).collect();
        let gb: Vec<f64> = bb.iter().map(|p| crt::c_hypot(p[0] - ball[0], p[1] - ball[1])).collect();
        let lb = route_survival_many(ball, &bb, &crate::ball_physics::nominal_pass_speeds(C::BALL_FRICTION_COEFF, &gb),
                                     C::BALL_FRICTION_COEFF, &opponents, None, false);
        let (vb, sb) = crate::pursuit::values_spaces(&bb, goal_x, &opponents, C::SPACE_RADIUS);
        for (n, &(r, k)) in who.iter().enumerate() {
            let mut v = vb[n];
            if let Some(cr) = cross_ref {
                if on_cross_ground(rows[r].bpts.as_ref().unwrap()[k], direction, &rows[r].mm) {
                    v = py_max(v, rows[r].mm.get(I_JOIN_CROSS_CREDIT) * cr);
                }
            }
            behind_worth.insert((r, k), py_max(lb[n], 0.0) * v * py_max(sb[n], 0.0) * rows[r].bfirst.as_ref().unwrap()[k]);
        }
    }

    // Per runner: his spots with their score before claims and risk.
    let min_gain = tm.get(I_JOIN_MIN_GAIN);
    let mut options: Vec<Opt> = Vec::new();
    let mut at = rows.len();
    for (r, row) in rows.iter().enumerate() {
        let n = row.pts.len();
        let now = worth[r];
        let mut there: Vec<f64> = (0..n).map(|i| worth[at + i] * row.first[i] * row.arrow[i] * row.shape[i]).collect();
        at += n;
        let mut for_behind = vec![false; n];
        for k in 0..n {
            if let Some(&w0) = behind_worth.get(&(r, k)) {
                let w = w0 * (row.mm.get(I_JOIN_BEHIND_CREDIT) * row.arrow[k] * row.shape[k]);
                if w > there[k] {
                    there[k] = w;
                    for_behind[k] = true;
                }
            }
        }
        // A spot on his arrow is his instruction: it need not beat where he stands, only be his to reach.
        let on_arrow_t = 1.0 + C::RUN_ARROW_WEIGHT * crt::exp(-0.5);
        let thr = min_gain / py_max(row.will, 1e-9);
        let keep: Vec<bool> = (0..n).map(|i| ((there[i] - now) > thr) || row.arrow[i] > on_arrow_t).collect();
        if !keep.iter().any(|&b| b) {
            continue;
        }
        let mut score: Vec<f64> = (0..n).map(|i| there[i] / (1.0 + row.ticks[i] / row.mm.get(I_JOIN_REACH_TAU))).collect();
        let m = &s.players[row.m];
        if let Some(cs) = m.attack_call.as_ref().and_then(|c| c.spot) {
            let sticky = row.mm.get(I_JOIN_STICKY);
            for v in score.iter_mut() {
                *v *= 1.0 + sticky;
            }
            if allclose2(row.pts[n - 1], cs) {
                score[n - 1] *= 1.0 + sticky;
            }
        }
        let bp = if for_behind.iter().any(|&b| b) {
            let b = row.bpts.as_ref().unwrap();
            Some((0..n).filter(|&i| keep[i]).map(|i| if for_behind[i] { b[i] } else { [f64::NAN, f64::NAN] }).collect::<Vec<V2>>())
        } else {
            None
        };
        options.push(Opt {
            pid: m.player_id,
            m: row.m,
            pts: (0..n).filter(|&i| keep[i]).map(|i| row.pts[i]).collect(),
            score: (0..n).filter(|&i| keep[i]).map(|i| score[i]).collect(),
            will: row.will,
            bp,
        });
    }

    let rest_defence = tm.get(I_JOIN_REST_DEFENCE);
    let risk_exp = tm.get(I_JOIN_RISK_EXPONENT);
    let mut behind: Vec<i64> = mates.iter().map(|&q| s.players[q].player_id).collect();
    let mut claimed: Vec<V2> = Vec::new();
    let mut chosen: Vec<Run> = Vec::new();
    while !options.is_empty() && (chosen.len() as i64) < budget {
        // best: (total, pid, spot, behind point), the first greatest by (total, -pid)
        let mut best: Option<(f64, i64, V2, Option<V2>)> = None;
        for o in &options {
            let mut sc = o.score.clone();
            let radius = rows.iter().find(|r| r.m == o.m).unwrap().mm.get(I_RUN_CLAIM_RADIUS);
            for c in &claimed {
                for (i, p) in o.pts.iter().enumerate() {
                    if crt::c_hypot(p[0] - c[0], p[1] - c[1]) <= radius {
                        sc[i] *= C::RUN_CLAIM_FACTOR;
                    }
                }
            }
            let k = crate::candidates::np_argmax(&sc);
            let total = sc[k] * py_pow(1.0 - crate::playmaking::risk(s, o.m, &behind, tid, rest_defence), risk_exp / py_max(o.will, 1e-9));
            if total > 0.0 && best.as_ref().map_or(true, |b| tuple_gt((total, -o.pid), (b.0, -b.1))) {
                let bp = match &o.bp {
                    Some(b) if b[k][0].is_finite() => Some(b[k]),
                    _ => None,
                };
                best = Some((total, o.pid, o.pts[k], bp));
            }
        }
        let Some((_, pid, spot, behind_pt)) = best else { break };
        chosen.push((pid, spot, behind_pt));
        claimed.push(spot);
        behind.retain(|&x| x != pid);
        options.retain(|o| o.pid != pid);
    }
    chosen
}

// ── Python-callable twins ─────────────────────────────────────────────────────

fn canon_runs(v: Vec<Run>) -> Vec<(i64, V2, Option<V2>)> {
    v
}

/// decide_runs on the canonical state (already past the expiries and mind.begin_tick); with `prep` the steps before the
/// decisions are run here first (expire_attack_calls, commit.expire, clear_all_signals, mind.begin_tick).
/// Returns (result, the state afterwards).
#[pyfunction]
#[pyo3(signature = (d, mind_ball=None, prep=false))]
fn runs_decide_runs<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, mind_ball: Option<V2>, prep: bool)
                         -> PyResult<(Option<(i64, Vec<(i64, V2, Option<V2>)>)>, Bound<'py, PyDict>)> {
    let mut st = crate::bridge::load(d)?;
    if prep {
        let mut ctx = crate::config::Ctx::new(crate::config::Config::league());
        crate::game_loop::mind_begin_tick(&mut st, &mut ctx);
        crate::signals::expire_attack_calls(&mut st);
        crate::commit::expire(&mut st);
        crate::signals::clear_all_signals(&mut st);
    } else {
        st.mind_ball = mind_ball.or(Some(st.ball.pos));
    }
    let r = decide_runs(&mut st).map(|(t, v)| (t, canon_runs(v)));
    Ok((r, crate::bridge::dump(py, &st)?))
}

#[pyfunction]
fn runs_arrows_of(d: &Bound<'_, PyDict>, team_id: i64) -> PyResult<Vec<(i64, V2)>> {
    let st = crate::bridge::load(d)?;
    Ok(arrows_of(&st, team_id))
}

#[pyfunction]
fn runs_shape_anchor(d: &Bound<'_, PyDict>, player_id: i64, team_id: i64) -> PyResult<V2> {
    let st = crate::bridge::load(d)?;
    let p = st.idx(player_id).ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(player_id))?;
    Ok(shape_anchor(&st, p, team_id))
}

#[pyfunction]
fn runs_arrow_segment(d: &Bound<'_, PyDict>, player_id: i64, team_id: i64, arrow: V2) -> PyResult<(V2, V2)> {
    let st = crate::bridge::load(d)?;
    let p = st.idx(player_id).ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(player_id))?;
    Ok(arrow_segment(&st, p, team_id, arrow))
}

#[pyfunction]
fn runs_segment_distance(points: Vec<V2>, a: V2, b: V2) -> Vec<f64> {
    segment_distance(&points, a, b)
}

#[pyfunction]
fn runs_arrow_spots(d: &Bound<'_, PyDict>, player_id: i64, team_id: i64, start: V2, end: V2) -> PyResult<Vec<V2>> {
    let st = crate::bridge::load(d)?;
    let p = st.idx(player_id).ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(player_id))?;
    Ok(arrow_spots(&st, p, team_id, start, end))
}

#[pyfunction]
#[pyo3(signature = (d, player_id, pts, mind_ball=None))]
fn runs_run_shape(d: &Bound<'_, PyDict>, player_id: i64, pts: Vec<V2>, mind_ball: Option<V2>) -> PyResult<Vec<f64>> {
    let mut st = crate::bridge::load(d)?;
    st.mind_ball = mind_ball.or(Some(st.ball.pos));
    let p = st.idx(player_id).ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(player_id))?;
    let tid = st.players[p].team_id;
    let mm = crate::mind::of(&mut st, tid, Some(p), None, false);
    Ok(run_shape(&st, p, &pts, tid, &mm))
}

#[pyfunction]
#[pyo3(signature = (d, player_id, point, mind_ball=None))]
fn runs_on_cross_ground(d: &Bound<'_, PyDict>, player_id: i64, point: V2, mind_ball: Option<V2>) -> PyResult<bool> {
    let mut st = crate::bridge::load(d)?;
    st.mind_ball = mind_ball.or(Some(st.ball.pos));
    let p = st.idx(player_id).ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(player_id))?;
    let tid = st.players[p].team_id;
    let mm = crate::mind::of(&mut st, tid, Some(p), None, false);
    Ok(on_cross_ground(point, st.team(tid).direction, &mm))
}

/// _beyond for one player and his spots (the outfield opponents are worked out here as `_judge` does).
#[pyfunction]
#[pyo3(signature = (d, player_id, pts, mind_ball=None))]
fn runs_beyond(d: &Bound<'_, PyDict>, player_id: i64, pts: Vec<V2>, mind_ball: Option<V2>) -> PyResult<Option<(Vec<V2>, Vec<f64>)>> {
    let mut st = crate::bridge::load(d)?;
    st.mind_ball = mind_ball.or(Some(st.ball.pos));
    let p = st.idx(player_id).ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(player_id))?;
    let tid = st.players[p].team_id;
    let _ = crate::mind::of(&mut st, tid, None, None, true);
    let outfield: Vec<usize> = crate::offside::opponents_of(&st, tid).iter().copied().filter(|&o| st.players[o].speed > 1e-9).collect();
    let mm = crate::mind::of(&mut st, tid, Some(p), None, false);
    Ok(beyond(&mut st, p, &pts, tid, &mm, &outfield))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(runs_decide_runs, m)?)?;
    m.add_function(wrap_pyfunction!(runs_arrows_of, m)?)?;
    m.add_function(wrap_pyfunction!(runs_shape_anchor, m)?)?;
    m.add_function(wrap_pyfunction!(runs_arrow_segment, m)?)?;
    m.add_function(wrap_pyfunction!(runs_segment_distance, m)?)?;
    m.add_function(wrap_pyfunction!(runs_arrow_spots, m)?)?;
    m.add_function(wrap_pyfunction!(runs_run_shape, m)?)?;
    m.add_function(wrap_pyfunction!(runs_on_cross_ground, m)?)?;
    m.add_function(wrap_pyfunction!(runs_beyond, m)?)?;
    Ok(())
}
