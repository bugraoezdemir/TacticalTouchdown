"""Runner calls: the off-ball players make the runs and call for the ball.

The user's design (2026-11-08): "Instead of giving this task to the passer, the
off ball players make the runs and signal the ball carrier to pass to them. In
the team tactics, higher the attack run slider, the more players make such
runs. In the detailed team tactics page, we can add arrows to specify where
individual players can run to. They are not strict but players will "mostly"
run in those routes. Without arrows, they automatically run into areas with
minimal opponents and best scoring chances."

So, every JOIN_REJUDGE_TICKS while his side has the ball, each outfield player
(not the carrier, not the man a pass in flight is for) judges his own runs --
the same spots and the same score the carrier used to judge for him
(playmaking._choose_joiners):

    P(first) = 1 / (1 + exp((his ticks - first opponent's ticks) / JOIN_RACE_TAU))
    worth    = lane from the ball x position value x space     (at the spot, and where he is)
    score    = worth(spot) x P(first) x arrow x claim / (1 + ticks / JOIN_REACH_TAU)
               x (1 - risk) ** (JOIN_RISK_EXPONENT / his Attack runs)
    only if worth(spot) x P(first) x arrow - worth(here) > JOIN_MIN_GAIN / his Attack runs,
    or the spot is on his arrow (within RUN_ARROW_SIGMA of it)

  * his Attack runs: his own override, else the team slider -- how eager HE is.
  * arrow: 1 + RUN_ARROW_WEIGHT x exp(-d^2 / 2 RUN_ARROW_SIGMA^2), d = the spot's
    distance from his arrow (the Team page), drawn from his station as it is
    now; 1 without an arrow. Points on the arrow are offered as spots
    too (with a third and two thirds along it). A preference, never an order: the race and the lane still decide
    whether the run is on.
  * claim: RUN_CLAIM_FACTOR within RUN_CLAIM_RADIUS of a spot a teammate has
    already claimed -- two men do not run into the same space.
  * risk: playmaking._risk, counted against the teammates still staying back.

The team slider sets how many may be out at once: int(JOIN_PER_SETTING x
Attack runs + 0.5). The best run goes first; everyone else then sees that claim
and that one fewer is staying back, and judges again. A run in progress keeps
(1 + JOIN_STICKY) on its score.

A runner's call names his spot (AttackCall.spot, sender = himself). The carrier
reads it two ways (candidates): his runway balls are aimed along the route to
that spot rather than along the runner's current velocity, and a pass to a
calling runner gets CALL_PASS_BONUS. The carrier no longer picks spots and
sends people to them (playmaking.find_signal_target is off).

FB_RUNNER_CALLS=0 restores the carrier-judged runs (D-14).
"""
from __future__ import annotations
from ..ball_physics import nominal_pass_speeds as _nps

import math
import os

import numpy as np

from . import mind as _mind
from .. import kinematics
from ..ball_physics import nominal_pass_speed
from ..constants import (
    BALL_FRICTION_COEFF,
    JOIN_MIN_GAIN,
    JOIN_MIN_RACE,
    JOIN_PER_SETTING,
    JOIN_RACE_TAU,
    JOIN_REACH_TAU,
    JOIN_REJUDGE_TICKS,
    JOIN_RISK_EXPONENT,
    JOIN_STICKY,
    PITCH_LENGTH,
    PITCH_WIDTH,
    RUN_ARROW_SIGMA,
    RUN_ARROW_WEIGHT,
    RUN_CLAIM_FACTOR,
    RUN_CLAIM_RADIUS,
    TOUCHLINE_MARGIN,
)
from ..kinematics import reach_ticks
from ..offside import onside_limit
from .interception import route_survival_many
from .pursuit import space_quality, values_spaces
from .tunables import TACTIC_BIAS_MAX, TACTIC_BIAS_MIN, attack_call_bias
from .value import position_value

RUNNER_CALLS = os.environ.get("FB_RUNNER_CALLS", "1") != "0"


def team_in_possession(state):
    """The team whose move it is: the owner's, else whoever last played it."""
    owner = state.get_ball_owner()
    team_id = owner.team_id if owner is not None else state.ball.last_toucher_team_id
    if team_id is None:
        return None, owner
    return state.get_team(team_id), owner


def arrows_of(team) -> dict:
    """{player id: (dx, dy)} from the team's custom_runs, in pitch metres with
    the team's own direction: an arrow is drawn attacking right, so it turns
    round with the team at half time, as custom stations do."""
    runs = getattr(team.tactics, "custom_runs", ()) or ()
    if not runs:
        return {}
    d = team.direction
    out = {}
    for slot, dx, dy in runs:
        slot = int(slot)
        if 0 <= slot < len(team.players):
            out[team.players[slot].player_id] = (d * float(dx), d * float(dy))
    return out


def arrow_segment(player, team, state, arrow) -> tuple[np.ndarray, np.ndarray]:
    """His arrow on the pitch now: from his station as the shape has it at
    this moment (off_ball._shape_anchor), so it moves with the team."""
    from .off_ball import _shape_anchor
    start = np.asarray(_shape_anchor(player, state.ball, team, state), dtype=float)
    end = start + np.array(arrow, dtype=float)
    end[0] = min(max(float(end[0]), TOUCHLINE_MARGIN), PITCH_LENGTH - TOUCHLINE_MARGIN)
    end[1] = min(max(float(end[1]), TOUCHLINE_MARGIN), PITCH_WIDTH - TOUCHLINE_MARGIN)
    return start, end


def _segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    n = float(ab @ ab)
    if n < 1e-9:
        return np.hypot(points[:, 0] - a[0], points[:, 1] - a[1])
    t = np.clip(((points - a) @ ab) / n, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.hypot(points[:, 0] - proj[:, 0], points[:, 1] - proj[:, 1])


def _arrow_spots(player, team, state, start, end) -> list:
    """Points along the arrow (a third, two thirds, the end), held onside and
    inside the lines."""
    line = onside_limit(state, team)
    out = []
    for p in (end, start + (end - start) * (2.0 / 3.0), start + (end - start) / 3.0):
        x, y = float(p[0]), float(p[1])
        if (x - line) * team.direction > 0.0:
            x = line
        if math.hypot(x - float(player.pos[0]), y - float(player.pos[1])) >= 3.0:
            out.append(np.array([x, y]))
    return out


def _run_shape(mate, pts, team, state, mm) -> np.ndarray:
    """His mind's taste in runs, a multiplier per spot (all 1.0 with the
    engine's mind): angled against straight (JOIN_DIAGONAL), toward the middle
    against toward the touchline (JOIN_INSIDE), and the run to the offside
    line (JOIN_BEHIND). Judged from the run's geometry, so it holds for any
    spot: a fresh one, one on his arrow, the one he is on."""
    if mm.JOIN_DIAGONAL == 1.0 and mm.JOIN_INSIDE == 1.0 and mm.JOIN_BEHIND == 1.0:
        return np.ones(len(pts))
    dx = (pts[:, 0] - float(mate.pos[0])) * team.direction
    dy = pts[:, 1] - float(mate.pos[1])
    share = np.minimum(np.degrees(np.arctan2(np.abs(dy), np.maximum(dx, 1e-9))), 60.0) / 60.0
    mid = PITCH_WIDTH / 2.0
    inward = np.sign(abs(float(mate.pos[1]) - mid) - np.abs(pts[:, 1] - mid))       # +1: the run ends nearer the middle
    out = mm.JOIN_DIAGONAL ** share * mm.JOIN_INSIDE ** (inward * share)
    if mm.JOIN_BEHIND != 1.0:
        line = onside_limit(state, team)
        behind = (np.abs(pts[:, 0] - line) <= 0.5) & (np.abs(dy) <= 0.5) & (dx >= 5.0)
        out = np.where(behind, out * mm.JOIN_BEHIND, out)
    return out


def _bend_point(player, spot, team):
    """The middle point of a bent run to `spot`, or None for a straight one
    (JOIN_BEND, 0 in the engine): the run's middle moved sideways by that share
    of its length, out toward the touchline when positive."""
    from ..constants import JOIN_BEND_MIN_M
    bend = _mind.of(team, player).JOIN_BEND
    if bend == 0.0:
        return None
    start = np.asarray(player.pos, dtype=float)
    run = np.asarray(spot, dtype=float) - start
    length = float(np.hypot(run[0], run[1]))
    if length < JOIN_BEND_MIN_M:
        return None
    side = np.array([-run[1], run[0]]) / length
    middle = start + run / 2.0
    if side[1] * (1.0 if middle[1] >= PITCH_WIDTH / 2.0 else -1.0) < 0.0:
        side = -side                                    # `side` points to the nearer touchline
    via = middle + side * bend * length
    via[0] = min(max(float(via[0]), TOUCHLINE_MARGIN), PITCH_LENGTH - TOUCHLINE_MARGIN)
    via[1] = min(max(float(via[1]), TOUCHLINE_MARGIN), PITCH_WIDTH - TOUCHLINE_MARGIN)
    return via


def _on_cross_ground(point, team, mm) -> bool:
    """The flank (CROSS_WIDE from the middle) within CROSS_GROUND_DEPTH_M of their goal line; nothing without the
    credit."""
    if mm.JOIN_CROSS_CREDIT <= 0.0:
        return False
    from ..constants import CROSS_GROUND_DEPTH_M, CROSS_WIDE
    up = float(point[0]) if team.direction == 1 else PITCH_LENGTH - float(point[0])
    return up >= PITCH_LENGTH - CROSS_GROUND_DEPTH_M and abs(float(point[1]) - PITCH_WIDTH / 2.0) >= CROSS_WIDE


def _beyond(m, pts, team, state, mm, outfield, OP, OV, OS):
    """For his spots on the offside line: the point JOIN_BEHIND_DEPTH_M beyond the line in the same channel, and
    his chance of being first there (from where he is now, against every opponent who can move, the keeper too).
    (points, P(first)) with NaN and 0 for the other spots; (None, None) when no spot is on the line or there
    is too little room behind it."""
    from ..constants import JOIN_BEHIND_MIN_M
    d = team.direction
    line = onside_limit(state, team)
    far = min(max(line + d * mm.JOIN_BEHIND_DEPTH_M, TOUCHLINE_MARGIN), PITCH_LENGTH - TOUCHLINE_MARGIN)
    if (far - line) * d < JOIN_BEHIND_MIN_M:
        return None, None
    on = np.abs(pts[:, 0] - line) <= 0.5
    if not on.any():
        return None, None
    B = np.full((len(pts), 2), np.nan)
    B[on, 0] = far
    B[on, 1] = pts[on, 1]
    b = B[on]
    if kinematics.INERTIA:
        FO = kinematics.faces_if(outfield)
        mine = np.asarray(reach_ticks(m.pos, m.velocity, max(m.speed, 1e-9), b, facing=kinematics.face_if(m)), dtype=float)
        theirs = (np.asarray(reach_ticks(OP[None], OV[None], OS[None], b[:, None],
                                         facing=None if FO is None else FO[None]), dtype=float).min(axis=1)
                  if len(outfield) else np.full(len(b), np.inf))
    else:
        mine = np.hypot(b[:, 0] - m.pos[0], b[:, 1] - m.pos[1]) / max(m.speed, 1e-9)
        theirs = (np.min(np.hypot(b[:, None, 0] - OP[None, :, 0], b[:, None, 1] - OP[None, :, 1]) / OS[None, :], axis=1)
                  if len(outfield) else np.full(len(b), np.inf))
    first = np.zeros(len(pts))
    first[on] = 1.0 / (1.0 + np.exp(np.clip((mine - theirs) / _mind.of(team).JOIN_RACE_TAU, -50.0, 50.0)))
    return B, first


def decide_runs(state):
    """(team id, ((player id, spot), ...)) for the side in possession, or None
    when no runs are judged this tick."""
    if state.tick % JOIN_REJUDGE_TICKS:
        return None
    team, owner = team_in_possession(state)
    if team is None:
        return None
    return team.team_id, _judge(team, owner, state)


def _judge(team, owner, state) -> tuple:
    from .playmaking import _risk, _run_spots

    _mind.enter(team)

    budget = int(JOIN_PER_SETTING * min(TACTIC_BIAS_MAX, max(TACTIC_BIAS_MIN, team.tactics.attack_call)) + 0.5)
    if budget <= 0:
        return ()
    ball = state.ball
    goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
    opponents = state.opponents_of(team.team_id)
    busy = set()
    if owner is not None:
        busy.add(owner.player_id)
    if ball.owner_id is None and ball.state == "in_pass" and ball.intended_receiver_id is not None:
        busy.add(ball.intended_receiver_id)
    mates = [m for m in team.players if m.position != "GK"]
    arrows = arrows_of(team)

    outfield = [o for o in opponents if o.speed > 1e-9]
    OP = np.array([o.pos for o in outfield]); OV = np.array([o.velocity for o in outfield])
    OS = np.array([o.speed for o in outfield])

    rows = []        # (mate, spots, ticks, P(first), arrow factor, willingness)
    for m in mates:
        if m.player_id in busy or state.tick < m.join_cooldown_until:
            continue
        spots = _run_spots(m, state, team)
        seg = None
        if m.player_id in arrows:
            seg = arrow_segment(m, team, state, arrows[m.player_id])
            spots.extend(_arrow_spots(m, team, state, *seg))
        running = m.attack_call is not None and m.attack_call.spot is not None
        if running:
            spots.append(m.attack_call.spot.copy())
        if not spots:
            continue
        pts = np.array(spots)
        if kinematics.INERTIA:
            # Foresight: his facing and theirs (kinematics.FORESIGHT).
            FO = kinematics.faces_if(outfield)
            ticks = np.asarray(reach_ticks(m.pos, m.velocity, max(m.speed, 1e-9), pts,
                                           facing=kinematics.face_if(m)), dtype=float)
            t_opp = (np.asarray(reach_ticks(OP[None], OV[None], OS[None], pts[:, None],
                                            facing=None if FO is None else FO[None]), dtype=float).min(axis=1)
                     if len(outfield) else np.full(len(pts), np.inf))
        else:
            ticks = np.hypot(pts[:, 0] - m.pos[0], pts[:, 1] - m.pos[1]) / max(m.speed, 1e-9)
            t_opp = (np.min(np.hypot(pts[:, None, 0] - OP[None, :, 0], pts[:, None, 1] - OP[None, :, 1])
                            / OS[None, :], axis=1) if len(outfield) else np.full(len(pts), np.inf))
        first = 1.0 / (1.0 + np.exp(np.clip((ticks - t_opp) / _mind.of(team).JOIN_RACE_TAU, -50.0, 50.0)))
        ours = first >= JOIN_MIN_RACE
        mm = _mind.of(team, m)                           # the runner's own mind, where he stands
        bpts = bfirst = None
        if mm.JOIN_BEHIND_CREDIT > 0.0:
            # The run in behind: a spot on the offside line is also judged by the space beyond it.
            bpts, bfirst = _beyond(m, pts, team, state, mm, outfield, OP, OV, OS)
            if bpts is not None:
                ours = ours | (bfirst >= JOIN_MIN_RACE)
        if running:
            ours[-1] = True
        if not ours.any():
            continue
        if seg is not None:
            d = _segment_distance(pts, *seg)
            arrow = 1.0 + RUN_ARROW_WEIGHT * np.exp(-0.5 * (d / RUN_ARROW_SIGMA) ** 2)
        else:
            arrow = np.ones(len(pts))
        rows.append((m, pts[ours], ticks[ours], first[ours], arrow[ours], attack_call_bias(m, team),
                     mm, _run_shape(m, pts[ours], team, state, mm),
                     None if bpts is None else bpts[ours], None if bfirst is None else bfirst[ours]))
    if not rows:
        return ()

    here = np.array([m.pos for m, *_ in rows])
    allpts = np.concatenate([here] + [r[1] for r in rows])
    gaps = np.hypot(allpts[:, 0] - ball.pos[0], allpts[:, 1] - ball.pos[1])
    paces = _nps(BALL_FRICTION_COEFF, gaps)
    lanes = route_survival_many(ball.pos, allpts, paces, BALL_FRICTION_COEFF, opponents)
    vals, spaces = values_spaces(allpts, goal_x, opponents)     # one call, bit for bit
    cross_ref = None
    if any(row[6].JOIN_CROSS_CREDIT > 0.0 for row in rows):
        # Crossing ground: a spot on the flank near their goal line is worth the cross from there (cross_ground).
        from ..constants import CROSS_SETUP_SPOT_M
        cross_ref = float(position_value(np.array([goal_x - team.direction * CROSS_SETUP_SPOT_M, PITCH_WIDTH / 2.0]), goal_x))
        vals = np.array(vals, dtype=float)
        whose_pt = list(range(len(rows))) + [r for r, row in enumerate(rows) for _ in range(len(row[1]))]
        for i, r in enumerate(whose_pt):
            if _on_cross_ground(allpts[i], team, rows[r][6]):
                vals[i] = max(float(vals[i]), rows[r][6].JOIN_CROSS_CREDIT * cross_ref)
    if any(row[6].JOIN_SPACE_EXP != 1.0 or row[6].JOIN_LANE_EXP != 1.0 for row in rows):
        # Each runner weighs the lane and the space as his mind does.
        whose = list(range(len(rows))) + [r for r, row in enumerate(rows) for _ in range(len(row[1]))]
        lane_exp = np.array([rows[r][6].JOIN_LANE_EXP for r in whose])
        space_exp = [rows[r][6].JOIN_SPACE_EXP for r in whose]
        worth = np.maximum(lanes, 0.0) ** lane_exp * np.array(
            [float(v) * max(float(s), 0.0) ** e for v, s, e in zip(vals, spaces, space_exp)])
    else:
        worth = lanes * np.array([float(v) * float(s) for v, s in zip(vals, spaces)])

    # The space behind the line, for the spots on it (JOIN_BEHIND_CREDIT): lane x value x space x P(first) there.
    behind_worth = {}
    who = [(r, int(k)) for r, row in enumerate(rows) if row[8] is not None
           for k in np.nonzero(np.isfinite(row[8][:, 0]))[0]]
    if who:
        B = np.array([rows[r][8][k] for r, k in who])
        gB = np.hypot(B[:, 0] - ball.pos[0], B[:, 1] - ball.pos[1])
        lB = route_survival_many(ball.pos, B, _nps(BALL_FRICTION_COEFF, gB), BALL_FRICTION_COEFF, opponents)
        vB, sB = values_spaces(B, goal_x, opponents)
        for (r, k), l, v, s in zip(who, lB, vB, sB):
            if cross_ref is not None and _on_cross_ground(rows[r][8][k], team, rows[r][6]):
                v = max(float(v), rows[r][6].JOIN_CROSS_CREDIT * cross_ref)
            behind_worth[(r, k)] = max(float(l), 0.0) * float(v) * max(float(s), 0.0) * float(rows[r][9][k])

    # Per runner: his spots with their score before claims and risk.
    options = {}
    at = len(rows)
    for r, (m, pts, ticks, first, arrow, will, mm, shape, bpts, _bfirst) in enumerate(rows):
        now = float(worth[r])
        there = worth[at:at + len(pts)] * first * arrow * shape
        at += len(pts)
        for_behind = np.zeros(len(pts), dtype=bool)
        for k in range(len(pts)):
            w = behind_worth.get((r, k))
            if w is not None:
                w *= mm.JOIN_BEHIND_CREDIT * float(arrow[k]) * float(shape[k])
                if w > there[k]:
                    there[k] = w
                    for_behind[k] = True
        # A spot on his arrow is his instruction: it need not beat where he
        # stands, only be his to reach (the race above). Without this a run out
        # wide -- worth less than the middle he leaves -- was never made.
        on_arrow = arrow > 1.0 + RUN_ARROW_WEIGHT * math.exp(-0.5)
        keep = ((there - now) > _mind.of(team).JOIN_MIN_GAIN / max(will, 1e-9)) | on_arrow
        if not keep.any():
            continue
        score = there / (1.0 + ticks / mm.JOIN_REACH_TAU)
        running = m.attack_call is not None and m.attack_call.spot is not None
        if running:
            score = score * (1.0 + mm.JOIN_STICKY)
            if np.allclose(pts[-1], m.attack_call.spot):
                score[-1] *= 1.0 + mm.JOIN_STICKY
        options[m.player_id] = (m, pts[keep], score[keep], will,
                                None if not for_behind.any() else np.where(for_behind[:, None], bpts, np.nan)[keep])

    behind = {m.player_id for m in mates}
    claimed: list[np.ndarray] = []
    chosen = []
    while options and len(chosen) < budget:
        best = None
        for pid, (m, pts, score, will, bp) in options.items():
            s = score.copy()
            for c in claimed:
                near = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) <= _mind.of(team, m).RUN_CLAIM_RADIUS
                s[near] *= RUN_CLAIM_FACTOR
            k = int(np.argmax(s))
            total = float(s[k]) * (1.0 - _risk(m, behind, state, team)) ** (_mind.of(team).JOIN_RISK_EXPONENT / max(will, 1e-9))
            if total > 0.0 and (best is None or (total, -pid) > (best[0], -best[1])):
                best = (total, pid, pts[k].copy(),
                        None if bp is None or not np.isfinite(bp[k, 0]) else bp[k].copy())
        if best is None:
            break
        _, pid, spot, behind_pt = best
        chosen.append((pid, spot) if behind_pt is None else (pid, spot, behind_pt))
        claimed.append(spot)
        behind.discard(pid)
        del options[pid]
    return tuple(chosen)


def set_runner_runs(state, team_id: int, runs) -> None:
    """Apply the runs judged this tick: each runner calls for the ball on his
    own run (the call's sender is himself), a kept run gets its new spot if it
    moved, and a run no longer chosen is dropped."""
    from ..constants import JOIN_ARRIVE_M
    from ..signals import emit_attack_call

    wanted = {run[0]: run[1] for run in runs}
    beyond = {run[0]: run[2] for run in runs if len(run) > 2}      # runs in behind: the point beyond the line
    team = state.get_team(team_id)
    for player in team.players:
        call = player.attack_call
        if player.player_id in wanted:
            spot = np.asarray(wanted[player.player_id], dtype=float)
            if call is None or call.spot is None:
                emit_attack_call(state, player.player_id, player.player_id, spot=spot)
                state.stats.side(state, team_id).runs += 1
                if player.attack_call is not None:
                    player.attack_call.via = _bend_point(player, spot, team)
                    player.attack_call.behind = beyond.get(player.player_id)
            elif math.hypot(float(spot[0] - call.spot[0]), float(spot[1] - call.spot[1])) > JOIN_ARRIVE_M:
                call.spot = spot.copy(); call.arrived_tick = None
                call.best_gap, call.best_tick = float("inf"), state.tick
                call.via = _bend_point(player, spot, team)
                call.behind = beyond.get(player.player_id)
            else:
                call.behind = beyond.get(player.player_id)
        elif call is not None and call.spot is not None:
            player.attack_call = None


def calling_spot(mate, state):
    """Where a calling runner is going right now, or None if he is not on a
    called run."""
    call = mate.attack_call
    if not RUNNER_CALLS or call is None or call.spot is None or call.sender_id != mate.player_id:
        return None
    from ..signals import join_spot_now
    return join_spot_now(call, state)
