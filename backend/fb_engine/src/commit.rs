//! decisions/commit.py (phase 3; for now start and expire, which the tick calls outside the decisions).

use crate::consts::constants::TICK_RATE;
use crate::consts::decisions_commit::{COMMIT, COMMIT_BACK_M, COMMIT_REST_S, COMMIT_TICKS};
use crate::models::GameState;
use crate::num::{py_max, py_min, py_round};

pub fn start(st: &mut GameState, team_id: i64, x: f64) {
    let t = st.team_mut(team_id);
    t.commit_ticks = COMMIT_TICKS;
    t.commit_from_x = x;
}

/// expire: end a commit whose attack is over; called before anyone decides.
pub fn expire(st: &mut GameState) {
    if !COMMIT {
        return;
    }
    let holder = match st.ball.owner_id.and_then(|o| st.get_player(o)) {
        Some(p) => Some(p.team_id),
        None => st.ball.last_toucher_team_id,
    };
    let bx = st.ball.pos[0];
    for t in [&mut st.home, &mut st.away] {
        if t.commit_ticks <= 0 {
            if t.commit_rest > 0 && holder == Some(t.team_id) {
                t.commit_rest -= 1;
            }
            continue;
        }
        t.commit_ticks -= 1;
        let back = (t.commit_from_x - bx) * t.direction as f64;
        if holder != Some(t.team_id) || back > COMMIT_BACK_M {
            t.commit_ticks = 0;
        }
        if t.commit_ticks == 0 {
            let tempo = py_min(1.0, py_max(0.05, t.tactics.get("tempo")));
            t.commit_rest = py_round((1.0 / tempo - 1.0) * COMMIT_REST_S * TICK_RATE as f64) as i64;
        }
    }
}

// ── the commit moment: should_commit and what it reads (porter I) ────────────

use crate::candidates::Candidate;
use crate::candidates::Kind;
use crate::consts::constants::PITCH_LENGTH;
use crate::consts::decisions_commit::{COMMIT_BEATEN, COMMIT_FREE_M, COMMIT_P, FINAL_THIRD_M};
use crate::models::{Player, Position, Team};
use crate::on_ball::{score_candidate, Cx};

/// committed(team, override): COMMIT and (team.commit_ticks > 0 or _override == team.team_id); `ovr` is the team id
/// the carrier who spots the gap plays for (the `with override(team_id)` context: it is passed as an argument).
pub fn committed(team: &Team, ovr: Option<i64>) -> bool {
    COMMIT && (team.commit_ticks > 0 || ovr == Some(team.team_id))
}

fn outfield<'a>(players: impl Iterator<Item = &'a Player>) -> Vec<&'a Player> {
    players.filter(|p| p.position != Position::GK).collect()
}

/// numbers_up(state, team): more of our outfield players in their half than theirs.
pub fn numbers_up(st: &GameState, team: &Team) -> bool {
    let half = PITCH_LENGTH / 2.0;
    let ours = outfield(team.players.iter().map(|&i| &st.players[i]))
        .iter()
        .filter(|p| (p.pos[0] - half) * team.direction as f64 > 0.0)
        .count();
    let theirs = outfield(crate::offside::opponents_of(st, team.team_id).iter().map(|&i| &st.players[i]))
        .iter()
        .filter(|o| (o.pos[0] - half) * team.direction as f64 > 0.0)
        .count();
    ours > theirs
}

/// _goal_side(x, opponents, direction): outfield opponents between x and their goal.
fn goal_side(x: f64, opponents: &[&Player], direction: i64) -> i64 {
    opponents.iter().filter(|o| (o.pos[0] - x) * direction as f64 > 0.0).count() as i64
}

/// _clearly_on(candidates, player, state, team): a forward option clearly on (scores the shortlist, in place).
pub fn clearly_on(cx: &Cx, cs: &mut [Candidate]) -> bool {
    let st = cx.st;
    let player = cx.player();
    let team = cx.team();
    let opponents = outfield(crate::offside::opponents_of(st, player.team_id).iter().map(|&i| &st.players[i]));
    let goal_x = if team.direction == 1 { PITCH_LENGTH } else { 0.0 };
    let before = goal_side(player.pos[0], &opponents, team.direction);
    let mut shortlist: Vec<(i64, usize)> = Vec::new();
    for (i, c) in cs.iter().enumerate() {
        if !(c.kind == Kind::Pass || c.kind == Kind::Dribble) || c.is_clearance {
            continue;
        }
        let x = c.target[0];
        if (x - player.pos[0]) * team.direction as f64 <= 0.0 {
            continue;
        }
        let mut beaten = before - goal_side(x, &opponents, team.direction);
        if (x - PITCH_LENGTH / 2.0) * team.direction as f64 <= 0.0 {
            beaten = 0;
        }
        let free = c.kind == Kind::Pass
            && (goal_x - x).abs() <= FINAL_THIRD_M
            && opponents
                .iter()
                .map(|o| crate::num::crt::c_hypot(o.pos[0] - c.target[0], o.pos[1] - c.target[1]))
                .fold(f64::INFINITY, |a, b| if b < a { b } else { a })
                >= COMMIT_FREE_M;
        if beaten >= COMMIT_BEATEN || free {
            shortlist.push((beaten, i));
        }
    }
    // sorted(key=-beaten): stable
    shortlist.sort_by_key(|&(b, _)| -b);
    for (_, i) in shortlist {
        if cs[i].kind == Kind::Pass && cs[i].reception.is_none() && cs[i].race_info.is_none()
            && crate::on_ball::race_pass(&cs[i], cx)
        {
            // a race pass whose chance cannot reach COMMIT_P even at its bound (on_ball::race_p_hi; p does not depend
            // on v) is not raced here (speed, 2026-12-06: the same answer)
            let p_hi = crate::on_ball::race_p_hi(&crate::on_ball::race_points(&cs[i], cx));
            cs[i].reception = Some(p_hi);
            cs[i].worth_bound = Some(0.0);
            score_candidate(&mut cs[i], cx);
            cs[i].reception = None;
            cs[i].worth_bound = None;
            if cs[i].p < COMMIT_P {
                continue;
            }
        }
        score_candidate(&mut cs[i], cx);
        if cs[i].p >= COMMIT_P {
            return true;
        }
    }
    false
}

/// should_commit(candidates, player, state): a patient side's carrier sees the gap.  `cx` has no override.
pub fn should_commit(cx: &Cx, cs: &mut [Candidate]) -> bool {
    let player = cx.player();
    if !COMMIT || player.position == Position::GK {
        return false;
    }
    let team = cx.team();
    if crate::tunables::tempo_bias_with(player, team, cx.ovr) >= 1.0 {
        return false;
    }
    if team.commit_rest > 0 {
        return false;
    }
    numbers_up(cx.st, team) || clearly_on(cx, cs)
}
