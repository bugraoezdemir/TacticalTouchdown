//! decisions/scoring.py: route scoring via interception-time triangles.

use crate::ball_physics::travel_ticks;
use crate::consts::constants::*;
use crate::geometry::{distance, normalize, perp_distance_unsigned};
use crate::models::Player;
use crate::num::{self, crt, dot2, np_norm2, py_max, py_min, V2};
use pyo3::prelude::*;

/// _ball_travel_ticks: ticks for a decelerating ball to travel `dist` metres, or inf if it stops short.
pub fn ball_travel_ticks(speed: f64, friction: f64, dist: f64) -> f64 {
    travel_ticks(speed, friction, dist)
}

/// _opponent_risk: risk contribution from one opponent who must cover `perp_dist` metres while the ball needs
/// `t_ball_to_point` ticks to reach the interception point.
pub fn opponent_risk(perp_dist: f64, opp_speed: f64, t_ball_to_point: f64) -> f64 {
    if t_ball_to_point <= 0.0 || t_ball_to_point == f64::INFINITY {
        return 0.0;
    }
    let t_opp = if opp_speed > 1e-9 { perp_dist / opp_speed } else { f64::INFINITY };
    if t_opp >= t_ball_to_point {
        return 0.0;
    }
    1.0 - t_opp / t_ball_to_point
}

/// score_shot_route.
pub fn score_shot_route(shooter: &Player, goal_corner: V2, opponents: &[&Player], gk: Option<&Player>, shot_speed: f64) -> f64 {
    let shot_dir = normalize(num::sub(goal_corner, shooter.pos));
    if np_norm2(shot_dir) < 1e-9 {
        return 0.0;
    }
    let target_dist = distance(shooter.pos, goal_corner);
    let t_total = ball_travel_ticks(shot_speed, SHOT_FRICTION_COEFF, target_dist);
    if t_total == f64::INFINITY {
        return 0.0;
    }
    let mut clear_prob = 1.0;
    for opp in opponents {
        if let Some(g) = gk {
            if opp.player_id == g.player_id {
                continue;
            }
        }
        let proj = dot2(num::sub(opp.pos, shooter.pos), shot_dir);
        if proj <= 0.0 || proj >= target_dist {
            continue;
        }
        let perp = perp_distance_unsigned(opp.pos, shooter.pos, shot_dir);
        let t_ball_here = ball_travel_ticks(shot_speed, SHOT_FRICTION_COEFF, proj);
        let r = opponent_risk(perp, opp.speed, t_ball_here);
        clear_prob *= 1.0 - r;
    }
    if let Some(g) = gk {
        let crossing_y = if shot_dir[0].abs() > 1e-9 {
            shooter.pos[1] + shot_dir[1] / shot_dir[0] * (goal_corner[0] - shooter.pos[0])
        } else {
            shooter.pos[1]
        };
        let gk_perp = (crossing_y - g.pos[1]).abs();
        let r = opponent_risk(gk_perp, GK_SPEED, t_total);
        clear_prob *= 1.0 - r;
    }
    let mut score = clear_prob;
    if target_dist < CLOSE_SHOT_DISTANCE {
        score = py_min(1.0, score + 0.2 * (1.0 - target_dist / CLOSE_SHOT_DISTANCE));
    }
    score
}

/// score_pass_route.
pub fn score_pass_route(passer: &Player, target_pos: V2, opponents: &[&Player], pass_speed: f64) -> f64 {
    let pass_dir = normalize(num::sub(target_pos, passer.pos));
    if np_norm2(pass_dir) < 1e-9 {
        return 0.0;
    }
    let target_dist = distance(passer.pos, target_pos);
    let mut clear_prob = 1.0;
    for opp in opponents {
        let proj = dot2(num::sub(opp.pos, passer.pos), pass_dir);
        if proj <= 0.0 || proj >= target_dist {
            continue;
        }
        let perp = perp_distance_unsigned(opp.pos, passer.pos, pass_dir);
        let t_ball_here = ball_travel_ticks(pass_speed, BALL_FRICTION_COEFF, proj);
        let r = opponent_risk(perp, opp.speed, t_ball_here);
        clear_prob *= 1.0 - r;
    }
    clear_prob
}

/// score_dribble_route.
pub fn score_dribble_route(player: &Player, dribble_dir: V2, opponents: &[&Player], dribble_speed: f64, attacking_dir: V2) -> f64 {
    let target_dist = DRIBBLE_LOOKAHEAD_DIST;
    let mut clear_prob = 1.0;
    for opp in opponents {
        let proj = dot2(num::sub(opp.pos, player.pos), dribble_dir);
        if proj <= 0.0 || proj >= target_dist {
            continue;
        }
        let perp = perp_distance_unsigned(opp.pos, player.pos, dribble_dir);
        let t_ball_here = ball_travel_ticks(dribble_speed, DRIBBLE_FRICTION_COEFF, proj);
        let r = opponent_risk(perp, opp.speed, t_ball_here);
        clear_prob *= 1.0 - r;
    }
    let mut score = clear_prob;
    let dot = dot2(dribble_dir, attacking_dir);
    let angle = crt::acos(py_max(-1.0, py_min(1.0, dot)));
    if angle > num::radians(120.0) {
        score *= BACK_DRIBBLE_PENALTY;
    }
    score
}

use crate::wstate::WState;

fn ps<'a>(w: &'a WState, idx: &[usize]) -> Vec<&'a Player> {
    idx.iter().map(|&i| &w.st.players[i]).collect()
}

#[pyfunction]
fn s_opponent_risk(perp_dist: f64, opp_speed: f64, t_ball_to_point: f64) -> f64 {
    opponent_risk(perp_dist, opp_speed, t_ball_to_point)
}
#[pyfunction]
fn s_score_shot_route(w: &WState, shooter: usize, goal_corner: V2, opponents: Vec<usize>, gk: Option<usize>, shot_speed: f64) -> f64 {
    score_shot_route(&w.st.players[shooter], goal_corner, &ps(w, &opponents), gk.map(|g| &w.st.players[g]), shot_speed)
}
#[pyfunction]
fn s_score_pass_route(w: &WState, passer: usize, target_pos: V2, opponents: Vec<usize>, pass_speed: f64) -> f64 {
    score_pass_route(&w.st.players[passer], target_pos, &ps(w, &opponents), pass_speed)
}
#[pyfunction]
fn s_score_dribble_route(w: &WState, player: usize, dribble_dir: V2, opponents: Vec<usize>, dribble_speed: f64, attacking_dir: V2) -> f64 {
    score_dribble_route(&w.st.players[player], dribble_dir, &ps(w, &opponents), dribble_speed, attacking_dir)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(s_opponent_risk, m)?)?;
    m.add_function(wrap_pyfunction!(s_score_shot_route, m)?)?;
    m.add_function(wrap_pyfunction!(s_score_pass_route, m)?)?;
    m.add_function(wrap_pyfunction!(s_score_dribble_route, m)?)?;
    Ok(())
}
