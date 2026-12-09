//! decisions/playmaking.py, bit for bit: the ball owner picks a spot and sends people to it (find_signal_target) and
//! calls runners forward (choose_attack_runners -> the JoinPlan of `_choose_joiners`).
//!
//! Port notes (porter F):
//! * signals.JOIN is on in both configurations: `choose_attack_runners` is `_choose_joiners` (a `JoinPlan`). LEFT OUT:
//!   the old call (`FB_JOIN=0`: carrier-judged runs with `best_pass_safety` and the "runner_call" dice).
//! * `find_signal_target` is ported and checked, but under runs.RUNNER_CALLS (on) `build_candidates` never calls it.
//! * `_mind.of(team)` is the side's mind (ball = `GameState.mind_ball`), `_mind.of(team, mate)` the mate's: looked up
//!   (and cached per tick on the holder) at the places Python looks them up.

use crate::ball_physics::{nominal_pass_speed, nominal_pass_speeds, travel_ticks};
use crate::consts::constants as C;
use crate::geometry::distance;
use crate::interception::{route_survival, route_survival_many, SurvOpts};
use crate::kinematics;
use crate::mind;
use crate::models::{GameState, Player, Position};
use crate::num::{crt, py_hypot, py_max, py_min, py_pow, radians, V2};
use crate::offside::{is_offside_position, onside_limit, opponents_of};
use crate::signals::JoinPlan;
use crate::tunables::{attack_call_bias, ci};
use crate::value::{position_value, threat};
use pyo3::prelude::*;

const I_JOIN_RACE_TAU: usize = ci("JOIN_RACE_TAU");
const I_JOIN_MIN_GAIN: usize = ci("JOIN_MIN_GAIN");
const I_JOIN_RISK_EXPONENT: usize = ci("JOIN_RISK_EXPONENT");
const I_JOIN_LENGTH_SCALE: usize = ci("JOIN_LENGTH_SCALE");
const I_JOIN_REST_DEFENCE: usize = ci("JOIN_REST_DEFENCE");

// temporary copy of pursuit.space_quality: replace at merge
/// How free `point` is of opponents. 1.0 = nobody near, 0.0 = crowded.
pub fn space_quality(point: V2, opponents: &[&Player], radius: f64) -> f64 {
    if opponents.is_empty() {
        return 1.0;
    }
    let mut nearest = py_hypot(point[0] - opponents[0].pos[0], point[1] - opponents[0].pos[1]);
    for o in &opponents[1..] {
        let d = py_hypot(point[0] - o.pos[0], point[1] - o.pos[1]);
        if d < nearest {
            nearest = d;
        }
    }
    py_min(1.0, nearest / radius)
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

/// _times(players, spot): ticks for each player to reach `spot`, from their actual motion (INERTIA is on).
pub fn times(players: &[&Player], spot: V2) -> Vec<f64> {
    if players.is_empty() {
        return Vec::new();
    }
    let fs = kinematics::faces_if(players, kinematics::foresight(None, None));
    players
        .iter()
        .enumerate()
        .map(|(j, p)| kinematics::reach_ticks(p.pos, p.velocity, p.speed, spot, 0.0, fs.as_ref().map(|f| f[j])))
        .collect()
}

/// _inside_playable_area(point)
pub fn inside_playable_area(point: V2) -> bool {
    C::TOUCHLINE_MARGIN <= point[0]
        && point[0] <= C::PITCH_LENGTH - C::TOUCHLINE_MARGIN
        && C::TOUCHLINE_MARGIN <= point[1]
        && point[1] <= C::PITCH_WIDTH - C::TOUCHLINE_MARGIN
}

/// _candidate_spots(player, attacking_goal_x): arcs of space ahead of the carrier, fanned toward the opponent goal.
pub fn candidate_spots(player: &Player, attacking_goal_x: f64) -> Vec<V2> {
    let forward = if attacking_goal_x > C::PITCH_LENGTH / 2.0 { 1.0 } else { -1.0 };
    let mut spots = Vec::new();
    for radius in C::SIGNAL_RADII {
        for i in 0..C::SIGNAL_ARC_COUNT {
            let frac = (i as f64 / (C::SIGNAL_ARC_COUNT - 1) as f64) * 2.0 - 1.0;
            let angle = frac * radians(70.0);
            let dx = forward * crt::cos(angle) * radius;
            let dy = crt::sin(angle) * radius;
            let spot = [player.pos[0] + dx, player.pos[1] + dy];
            if inside_playable_area(spot) {
                spots.push(spot);
            }
        }
    }
    spots
}

/// find_signal_target(player, state): best spot to play into, plus the teammates who should run onto it.
pub fn find_signal_target(st: &GameState, pi: usize) -> Option<(V2, Vec<i64>)> {
    let player = &st.players[pi];
    let team = st.team(player.team_id);
    let attacking_goal_x = if team.direction == 1 { C::PITCH_LENGTH } else { 0.0 };
    let opponents: Vec<&Player> = opponents_of(st, player.team_id).iter().map(|&i| &st.players[i]).collect();
    let teammates: Vec<&Player> = team
        .players
        .iter()
        .copied()
        .filter(|&q| q != pi)
        .filter(|&q| st.players[q].position != Position::GK && !is_offside_position(q, st, team, Some(player.pos[0])))
        .map(|q| &st.players[q])
        .collect();
    if teammates.is_empty() {
        return None;
    }
    let mut best_spot: Option<V2> = None;
    let mut best_utility = C::SIGNAL_MIN_UTILITY;
    let mut best_runners: Vec<i64> = Vec::new();
    for spot in candidate_spots(player, attacking_goal_x) {
        let ball_dist = distance(player.pos, spot);
        let t_ball = travel_ticks(nominal_pass_speed(C::BALL_FRICTION_COEFF, ball_dist), C::BALL_FRICTION_COEFF, ball_dist);
        if t_ball == f64::INFINITY {
            continue;
        }
        let mut runners: Vec<(f64, i64)> = times(&teammates, spot).into_iter().zip(teammates.iter().map(|t| t.player_id)).collect();
        runners.sort_by(|a, b| {
            if a.0 != b.0 {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            } else {
                a.1.cmp(&b.1)
            }
        });
        let arriving: Vec<i64> = runners.iter().filter(|r| r.0 <= t_ball * C::ARRIVAL_TOLERANCE).map(|r| r.1).collect();
        if arriving.is_empty() {
            continue;
        }
        let best_run_time = runners[0].0;
        // min(_times(opponents, spot), default=inf): the first smallest wins
        let opp_times = times(&opponents, spot);
        let mut best_opp_time = f64::INFINITY;
        if !opp_times.is_empty() {
            best_opp_time = opp_times[0];
            for &t in &opp_times {
                if t < best_opp_time {
                    best_opp_time = t;
                }
            }
        }
        if best_run_time + C::SIGNAL_RACE_MARGIN_TICKS as f64 >= best_opp_time {
            continue;
        }
        let promptness = 1.0 / (1.0 + py_max(0.0, best_run_time - t_ball) / C::PROMPTNESS_TAU);
        let superiority = local_superiority(spot, &teammates, &opponents);
        let p_arrives = route_survival(
            player.pos,
            spot,
            nominal_pass_speed(C::BALL_FRICTION_COEFF, ball_dist),
            C::BALL_FRICTION_COEFF,
            &opponents,
            &SurvOpts::default(),
        );
        let value = position_value(spot, attacking_goal_x);
        let space = space_quality(spot, &opponents, C::SPACE_RADIUS);
        let utility = p_arrives * value * space * promptness * superiority;
        if utility > best_utility {
            best_utility = utility;
            best_spot = Some(spot);
            best_runners = arriving.iter().copied().take(C::SIGNAL_MAX_RECIPIENTS as usize).collect();
        }
    }
    best_spot.map(|s| (s, best_runners))
}

/// _local_superiority(spot, teammates, opponents): numerical advantage around `spot`, as a multiplier near 1.0.
pub fn local_superiority(spot: V2, teammates: &[&Player], opponents: &[&Player]) -> f64 {
    let mine = teammates.iter().filter(|t| distance(t.pos, spot) <= C::SUPERIORITY_RADIUS).count() as i64;
    let theirs = opponents.iter().filter(|o| distance(o.pos, spot) <= C::SUPERIORITY_RADIUS).count() as i64;
    let advantage = mine - theirs;
    py_min(C::SUPERIORITY_MAX, py_max(C::SUPERIORITY_MIN, 1.0 + C::SUPERIORITY_WEIGHT * advantage as f64))
}

/// choose_attack_runners(carrier, state): the carrier's call for runners (JOIN is on: a JoinPlan).
pub fn choose_attack_runners(st: &mut GameState, carrier: usize) -> JoinPlan {
    if !crate::consts::signals::JOIN {
        unimplemented!("FB_JOIN=0 (the old attack call) is not ported");
    }
    choose_joiners(st, carrier)
}

/// np.allclose(a, b) of two 2-vectors (rtol 1e-5, atol 1e-8; finite values)
fn allclose2(a: V2, b: V2) -> bool {
    (0..2).all(|k| (a[k] - b[k]).abs() <= 1e-8 + 1e-5 * b[k].abs())
}

/// Python's tuple ordering for max(key=(total, -pid)): is (a0, a1) > (b0, b1)?
fn tuple_gt(a: (f64, i64), b: (f64, i64)) -> bool {
    if a.0 != b.0 {
        a.0 > b.0
    } else {
        a.1 > b.1
    }
}

/// _choose_joiners(carrier, state): the carrier judges his teammates' runs and sends the best.
pub fn choose_joiners(st: &mut GameState, carrier: usize) -> JoinPlan {
    if st.tick % C::JOIN_REJUDGE_TICKS != 0 {
        return JoinPlan { runs: None };
    }
    let team_id = st.players[carrier].team_id;
    let direction = st.team(team_id).direction;
    let setting = attack_call_bias(&st.players[carrier], st.team(team_id));
    let wanted = (C::JOIN_PER_SETTING * setting + 0.5).trunc() as i64;
    let goal_x = if direction == 1 { C::PITCH_LENGTH } else { 0.0 };
    let opp_idx: Vec<usize> = opponents_of(st, team_id).to_vec();
    let ball = st.ball.pos;
    let mates: Vec<usize> = st.team(team_id).players.iter().copied().filter(|&q| q != carrier && st.players[q].position != Position::GK).collect();
    if mates.is_empty() || wanted <= 0 {
        return JoinPlan { runs: Some(Vec::new()) };
    }

    let outfield_idx: Vec<usize> = opp_idx.iter().copied().filter(|&o| st.players[o].speed > 1e-9).collect();
    struct Row {
        m: usize,
        pts: Vec<V2>,
        ticks: Vec<f64>,
        first: Vec<f64>,
    }
    let mut rows: Vec<Row> = Vec::new();
    for &mi in &mates {
        if st.tick < st.players[mi].join_cooldown_until {
            continue;
        }
        let mut spots = run_spots(st, mi, team_id);
        let cur_spot = st.players[mi].attack_call.as_ref().and_then(|c| c.spot);
        let running = cur_spot.is_some();
        if let Some(s) = cur_spot {
            spots.push(s);
        }
        if spots.is_empty() {
            continue;
        }
        let tau = mind::of(st, team_id, None, None, false).get(I_JOIN_RACE_TAU);
        let s: &GameState = st;
        let m = &s.players[mi];
        let outfield: Vec<&Player> = outfield_idx.iter().map(|&o| &s.players[o]).collect();
        let fo = kinematics::faces_if(&outfield, kinematics::foresight(None, None));
        let face_m = kinematics::face_if(m, kinematics::foresight(None, None));
        let ticks: Vec<f64> = spots.iter().map(|&p| kinematics::reach_ticks(m.pos, m.velocity, py_max(m.speed, 1e-9), p, 0.0, face_m)).collect();
        let t_opp: Vec<f64> = spots
            .iter()
            .map(|&p| {
                if outfield.is_empty() {
                    f64::INFINITY
                } else {
                    let v: Vec<f64> = outfield
                        .iter()
                        .enumerate()
                        .map(|(j, o)| kinematics::reach_ticks(o.pos, o.velocity, o.speed, p, 0.0, fo.as_ref().map(|f| f[j])))
                        .collect();
                    np_min_all(&v)
                }
            })
            .collect();
        let first: Vec<f64> = (0..spots.len())
            .map(|i| 1.0 / (1.0 + crt::exp(crate::num::np_clip((ticks[i] - t_opp[i]) / tau, -50.0, 50.0))))
            .collect();
        let mut ours: Vec<bool> = first.iter().map(|&f| f >= C::JOIN_MIN_RACE).collect();
        if running {
            let n = ours.len();
            ours[n - 1] = true;
        }
        if !ours.iter().any(|&b| b) {
            continue;
        }
        let sel = |v: &Vec<f64>| -> Vec<f64> { (0..v.len()).filter(|&i| ours[i]).map(|i| v[i]).collect() };
        let pts: Vec<V2> = (0..spots.len()).filter(|&i| ours[i]).map(|i| spots[i]).collect();
        rows.push(Row { m: mi, pts, ticks: sel(&ticks), first: sel(&first) });
    }
    if rows.is_empty() {
        return JoinPlan { runs: Some(Vec::new()) };
    }
    let tm = mind::of(st, team_id, None, None, false);
    let min_gain = tm.get(I_JOIN_MIN_GAIN);
    let s: &GameState = st;
    let opponents: Vec<&Player> = opp_idx.iter().map(|&o| &s.players[o]).collect();
    let mut allpts: Vec<V2> = rows.iter().map(|r| s.players[r.m].pos).collect();
    for r in &rows {
        allpts.extend(r.pts.iter().copied());
    }
    let gaps: Vec<f64> = allpts.iter().map(|p| crt::c_hypot(p[0] - ball[0], p[1] - ball[1])).collect();
    let paces = nominal_pass_speeds(C::BALL_FRICTION_COEFF, &gaps);
    let lanes = route_survival_many(ball, &allpts, &paces, C::BALL_FRICTION_COEFF, &opponents, None, false);
    let worth: Vec<f64> = (0..allpts.len())
        .map(|i| lanes[i] * (position_value(allpts[i], goal_x) * space_quality(allpts[i], &opponents, C::SPACE_RADIUS)))
        .collect();

    // player id -> (score before risk, spot, mate index), in insertion order
    let mut best: Vec<(i64, f64, V2, usize)> = Vec::new();
    let mut at = rows.len();
    for (r, row) in rows.iter().enumerate() {
        let m = &s.players[row.m];
        let now = worth[r];
        let n = row.pts.len();
        let there: Vec<f64> = (0..n).map(|i| worth[at + i] * row.first[i]).collect();
        let gain: Vec<f64> = there.iter().map(|&t| t - now).collect();
        let mut score: Vec<f64> = (0..n)
            .map(|i| (if gain[i] > min_gain { there[i] } else { -1.0 }) / (1.0 + row.ticks[i] / C::JOIN_REACH_TAU))
            .collect();
        let running = m.attack_call.as_ref().map_or(false, |c| c.spot.is_some());
        if running && allclose2(row.pts[n - 1], m.attack_call.as_ref().unwrap().spot.unwrap()) {
            score[n - 1] *= 1.0 + C::JOIN_STICKY;
        }
        let k = crate::candidates::np_argmax(&score);
        if gain[k] > min_gain {
            let sc = score[k] * (if running { 1.0 + C::JOIN_STICKY } else { 1.0 });
            best.push((m.player_id, sc, row.pts[k], row.m));
        }
        at += n;
    }

    // Send the best, one at a time: each man who goes leaves less cover.
    let mut behind: Vec<i64> = mates.iter().map(|&q| s.players[q].player_id).collect();
    let mut chosen: Vec<(i64, V2)> = Vec::new();
    let exponent = tm.get(I_JOIN_RISK_EXPONENT) / setting;
    let rest_defence = tm.get(I_JOIN_REST_DEFENCE);
    while !best.is_empty() && (chosen.len() as i64) < wanted {
        let total = |item: &(i64, f64, V2, usize), behind: &[i64]| -> f64 {
            item.1 * py_pow(1.0 - risk(s, item.3, behind, team_id, rest_defence), exponent)
        };
        // max(best, key=lambda p: (total(best[p]), -p)): the first greatest wins
        let mut bi = 0;
        let mut bkey = (total(&best[0], &behind), -best[0].0);
        for (i, it) in best.iter().enumerate().skip(1) {
            let key = (total(it, &behind), -it.0);
            if tuple_gt(key, bkey) {
                bi = i;
                bkey = key;
            }
        }
        if total(&best[bi], &behind) <= 0.0 {
            break;
        }
        let pid = best[bi].0;
        chosen.push((pid, best[bi].2));
        behind.retain(|&x| x != pid);
        best.remove(bi);
    }
    JoinPlan { runs: Some(chosen) }
}

/// _risk(mate, behind, state, team): what calling him costs at the back, 0 to 1: danger x shortage.
pub fn risk(st: &GameState, mi: usize, behind: &[i64], team_id: i64, rest_defence: f64) -> f64 {
    let direction = st.team(team_id).direction;
    let mate = &st.players[mi];
    let own_goal_x = if direction == 1 { 0.0 } else { C::PITCH_LENGTH };
    let r = threat([own_goal_x + direction as f64 * C::JOIN_DANGER_REF_M, C::PITCH_WIDTH / 2.0], own_goal_x);
    let danger = py_min(1.0, threat(mate.pos, own_goal_x) / py_max(r, 1e-9));
    let mine = (mate.pos[0] - own_goal_x) * direction as f64;
    let others: Vec<&Player> = behind
        .iter()
        .filter(|&&pid| pid != mate.player_id)
        .map(|&pid| st.get_player(pid).expect("player"))
        .filter(|o| (o.pos[0] - own_goal_x) * (direction as f64) < mine)
        .collect();
    let mut shortage = py_max(0.0, 1.0 - others.len() as f64 / rest_defence);
    if mine < C::PITCH_LENGTH / 2.0 {
        let near = others.iter().filter(|o| distance(o.pos, mate.pos) <= C::JOIN_COVER_RADIUS).count();
        shortage = py_max(shortage, 1.0 - near as f64 / C::JOIN_LOCAL_COVER as f64);
    }
    danger * shortage
}

/// _run_spots(mate, state, team): where a teammate could run.
pub fn run_spots(st: &mut GameState, mi: usize, team_id: i64) -> Vec<V2> {
    let line = onside_limit(st, st.team(team_id), None);
    let d = st.team(team_id).direction;
    let scale = mind::of(st, team_id, Some(mi), None, false).get(I_JOIN_LENGTH_SCALE);
    let mate_pos = st.players[mi].pos;
    let mut out: Vec<V2> = Vec::new();
    let mut keep = |x: f64, y: f64| {
        let mut x = x;
        if (x - line) * d as f64 > 0.0 {
            x = line;
        }
        x = py_min(py_max(x, C::TOUCHLINE_MARGIN), C::PITCH_LENGTH - C::TOUCHLINE_MARGIN);
        let y = py_min(py_max(y, C::TOUCHLINE_MARGIN), C::PITCH_WIDTH - C::TOUCHLINE_MARGIN);
        if (x - mate_pos[0]) * d as f64 >= 2.0 {
            out.push([x, y]);
        }
    };
    for angle in C::JOIN_RUN_ANGLES {
        let a = radians(angle);
        for length in C::JOIN_RUN_LENGTHS {
            let length = length * scale;
            keep(mate_pos[0] + d as f64 * length * crt::cos(a), mate_pos[1] + length * crt::sin(a));
        }
    }
    if (line - mate_pos[0]) * d as f64 >= 5.0 {
        keep(line, mate_pos[1]);
    }
    out
}

// ── Python-callable twins ─────────────────────────────────────────────────────

use crate::wstate::WState;

fn ps<'a>(s: &'a GameState, idx: &[usize]) -> Vec<&'a Player> {
    idx.iter().map(|&i| &s.players[i]).collect()
}

#[pyfunction]
fn pm_space_quality(w: &WState, point: V2, opponents: Vec<usize>, radius: f64) -> f64 {
    space_quality(point, &ps(&w.st, &opponents), radius)
}
#[pyfunction]
fn pm_times(w: &WState, players: Vec<usize>, spot: V2) -> Vec<f64> {
    times(&ps(&w.st, &players), spot)
}
#[pyfunction]
fn pm_inside_playable_area(point: V2) -> bool {
    inside_playable_area(point)
}
#[pyfunction]
fn pm_candidate_spots(w: &WState, pi: usize, goal_x: f64) -> Vec<V2> {
    candidate_spots(&w.st.players[pi], goal_x)
}
#[pyfunction]
fn pm_find_signal_target(w: &WState, pi: usize) -> Option<(V2, Vec<i64>)> {
    find_signal_target(&w.st, pi)
}
#[pyfunction]
fn pm_local_superiority(w: &WState, spot: V2, teammates: Vec<usize>, opponents: Vec<usize>) -> f64 {
    local_superiority(spot, &ps(&w.st, &teammates), &ps(&w.st, &opponents))
}
/// The runs of the JoinPlan (None: not judged this tick); the state is changed only by the mind caches.
#[pyfunction]
#[pyo3(signature = (w, pi, mind_ball=None))]
fn pm_choose_attack_runners(mut w: PyRefMut<'_, WState>, pi: usize, mind_ball: Option<V2>) -> Option<Vec<(i64, V2)>> {
    w.st.mind_ball = Some(mind_ball.unwrap_or(w.st.ball.pos));
    choose_attack_runners(&mut w.st, pi).runs
}
#[pyfunction]
#[pyo3(signature = (w, mi, mind_ball=None))]
fn pm_run_spots(mut w: PyRefMut<'_, WState>, mi: usize, mind_ball: Option<V2>) -> Vec<V2> {
    w.st.mind_ball = Some(mind_ball.unwrap_or(w.st.ball.pos));
    let t = w.st.players[mi].team_id;
    run_spots(&mut w.st, mi, t)
}
#[pyfunction]
#[pyo3(signature = (w, mi, behind, mind_ball=None))]
fn pm_risk(mut w: PyRefMut<'_, WState>, mi: usize, behind: Vec<i64>, mind_ball: Option<V2>) -> f64 {
    w.st.mind_ball = Some(mind_ball.unwrap_or(w.st.ball.pos));
    let t = w.st.players[mi].team_id;
    let rd = mind::of(&mut w.st, t, None, None, false).get(I_JOIN_REST_DEFENCE);
    risk(&w.st, mi, &behind, t, rd)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pm_space_quality, m)?)?;
    m.add_function(wrap_pyfunction!(pm_times, m)?)?;
    m.add_function(wrap_pyfunction!(pm_inside_playable_area, m)?)?;
    m.add_function(wrap_pyfunction!(pm_candidate_spots, m)?)?;
    m.add_function(wrap_pyfunction!(pm_find_signal_target, m)?)?;
    m.add_function(wrap_pyfunction!(pm_local_superiority, m)?)?;
    m.add_function(wrap_pyfunction!(pm_choose_attack_runners, m)?)?;
    m.add_function(wrap_pyfunction!(pm_run_spots, m)?)?;
    m.add_function(wrap_pyfunction!(pm_risk, m)?)?;
    Ok(())
}
