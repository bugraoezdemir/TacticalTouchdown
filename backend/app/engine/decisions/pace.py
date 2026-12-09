"""
Pace with the ball, and Tempo (workplan 2.9, decision D-12 (a)).

Every dribble direction is offered at a walk, a run and a sprint
(candidates._paced_slow, _solve_sprint); the scorer picks the pace by the same argmax as
everything else. Two terms here make the choice a real one:

- tempo_factor: the Tempo slider's tilt, a context multiplier per pace.
- wait_value: what walking buys -- the best pass a second from now, from
  where teammates' runs will have taken them. Without it the slow pace only
  ever wins on safety, and Tempo would do all the work.

Idling is the walk winning; there is no separate idle rule. FB_PACE=0 turns
it all off and restores the solved touch plus the idle rule (needs grip).
"""
from __future__ import annotations
from ..ball_physics import nominal_pass_speeds as _nps

import math
import os

import numpy as np

from . import mind as _mind
from .. import kinematics
from ..constants import (
    BALL_FRICTION_COEFF,
    MIN_PASS_DIST,
    PACE_WAIT_TICKS,
    PASS_CONTINUATION_DISCOUNT,
    PITCH_LENGTH,
    PITCH_WIDTH,
    TEMPO_EXPONENT,
    TEMPO_PIVOT_SHARE,
)

PACE = kinematics.GRIP and os.environ.get("FB_PACE", "1") != "0"


def tempo_factor(share: float, tempo: float) -> float:
    """Context multiplier for a dribble at this pace share.

    The same reciprocal trade as Pass range: a pace above TEMPO_PIVOT_SHARE
    scales with `tempo`, a slower one with its reciprocal, and at tempo 1.0
    every pace scores 1.0.
    """
    if tempo == 1.0 or share <= 1e-9 or tempo <= 0.0:
        return 1.0
    return float(tempo ** (TEMPO_EXPONENT * math.log(share / TEMPO_PIVOT_SHARE)))


_WAIT: dict = {}


def wait_value(player, state, opponents) -> float:
    """The best pass a second from now: max over teammates of
    lane(here -> where his run takes him in PACE_WAIT_TICKS)
    x position_value(that spot) x PASS_CONTINUATION_DISCOUNT x penetration.

    Opponents are moved along their own motion for the same second, so a
    defender tracking the runner closes the lane he would open. Once per
    decision (cached on the tick and the carrier).
    """
    from types import SimpleNamespace
    from ..ball_physics import nominal_pass_speed
    from .interception import route_survival_many
    from .value import penetration_value, position_value

    key = (id(state), state.tick, player.player_id, float(player.pos[0]), float(player.pos[1]))
    if _WAIT.get("key") == key:
        return _WAIT["value"]
    team = state.get_team(player.team_id)
    goal_x = PITCH_LENGTH if team.direction == 1 else 0.0

    def later(p):
        pos = p.pos + p.velocity * PACE_WAIT_TICKS
        return np.array([min(max(float(pos[0]), 1.0), PITCH_LENGTH - 1.0),
                         min(max(float(pos[1]), 1.0), PITCH_WIDTH - 1.0)])

    mates = [m for m in state.teammates_of(player.player_id) if m.position != "GK"]
    best = 0.0
    if mates:
        pts = np.array([later(m) for m in mates])
        gaps = np.hypot(pts[:, 0] - player.pos[0], pts[:, 1] - player.pos[1])
        keep = gaps >= MIN_PASS_DIST
        if keep.any():
            pts = pts[keep]
            moved = [SimpleNamespace(pos=later(o), velocity=o.velocity, speed=o.speed,
                                     position=o.position, goalkeeping=o.goalkeeping,
                                     player_id=o.player_id) for o in opponents]
            paces = _nps(BALL_FRICTION_COEFF, gaps[keep])
            # The passer's reading of the defenders, as for the pass he could
            # play now (interception.LANE_READ).
            from .interception import LANE_READ
            lanes = route_survival_many(player.pos, pts, paces, BALL_FRICTION_COEFF, moved,
                                        read=LANE_READ)
            for pt, lane in zip(pts, lanes):
                from .. import value_map as _vm
                if _vm.on(player.team_id):
                    from ..constants import VALUE_GAMMA_PASS
                    v = (_vm.map_value(pt, goal_x)
                         * _vm.kind_scale(player.pos, pt, team.direction, False)
                         * penetration_value(player.pos, pt, moved, goal_x) ** VALUE_GAMMA_PASS)
                else:
                    v = (position_value(pt, goal_x) * _mind.cur.PASS_CONTINUATION_DISCOUNT
                         * penetration_value(player.pos, pt, moved, goal_x))
                best = max(best, float(lane) * v)
    _WAIT.update(key=key, value=best)
    return best


def wait_gain(player, state, opponents) -> float:
    """The walk's V multiplier: max(1, PACE_WAIT_DISCOUNT ** Tempo x wait_value / V_stay),
    V_stay = position_value(where he stands) x PASS_CONTINUATION_DISCOUNT x
    DRIBBLE_CONTINUATION_DISCOUNT -- the ball kept where it is. The same
    factor for every walk direction, so it decides walk against run and pass,
    and the direction is still chosen on its own V."""
    from ..constants import DRIBBLE_CONTINUATION_DISCOUNT, PACE_WAIT_DISCOUNT
    from .tunables import tempo_bias
    from .value import position_value

    team = state.get_team(player.team_id)
    goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
    from .. import value_map as _vm
    if _vm.on(player.team_id) and _vm.NET_MODE:
        # On the net map V can be <= 0: the walk keeps no ratio there.
        stay = _vm.net_value(player.pos, goal_x)
        if stay <= 0.005:
            return 1.0
        discount = _mind.of(team, player).PACE_WAIT_DISCOUNT ** tempo_bias(player, team)
        return max(1.0, discount * wait_value(player, state, opponents) / stay)
    if _vm.on(player.team_id):
        stay = _vm.map_value(player.pos, goal_x)
        discount = _mind.of(team, player).PACE_WAIT_DISCOUNT ** tempo_bias(player, team)
        return max(1.0, discount * wait_value(player, state, opponents) / max(stay, 1e-9))
    stay = (position_value(player.pos, goal_x) * _mind.of(team, player).PASS_CONTINUATION_DISCOUNT
            * _mind.of(team, player).DRIBBLE_CONTINUATION_DISCOUNT)
    discount = _mind.of(team, player).PACE_WAIT_DISCOUNT ** tempo_bias(player, team)
    return max(1.0, discount * wait_value(player, state, opponents) / max(stay, 1e-9))


def progress_factor(forward: float, tempo: float) -> float:
    """Tempo in pass choices: Tempo ** (TEMPO_PASS_EXPONENT x clamp(forward /
    TEMPO_PROGRESS_M, -1, 1)), `forward` the metres the pass moves the ball
    toward goal. A forward ball gains with Tempo, a back pass by the
    reciprocal, a square ball not at all; 1.0 for every pass at Tempo 1."""
    from ..constants import TEMPO_PASS_EXPONENT, TEMPO_PROGRESS_M
    if tempo == 1.0 or tempo <= 0.0:
        return 1.0
    x = min(1.0, max(-1.0, forward / TEMPO_PROGRESS_M))
    return float(tempo ** (TEMPO_PASS_EXPONENT * x))



# ── Readiness (FB_READY): what each pace leaves him ready to do next ────────
# A pace is not only where the touch takes the ball; it is the speed he
# arrives with, and that decides what he can do a moment later. Slower, he
# turns sharply (kinematics.TURN_LAW): the pass behind him is on sooner and a
# cut away from a defender who is still carried on by his own momentum wins
# the race. Flat out he gets further but can only go on. Every pace (walk,
# run, sprint) is valued, from the end of its own touch, by the best of
#   - the next pass: lanes from where the touch ends, the turn it needs from
#     the speed he will have (kinematics.kick_turn_ticks), mates and
#     opponents carried on along their runs;
#   - the next cut: a touch READY_CUT_M away at READY_CUT_ANGLES off the way
#     he will face, raced (candidates._touch_race) from his end speed and
#     facing against opponents carried on with their momentum.
# The factor is max(1, PACE_WAIT_DISCOUNT ** Tempo x readiness / the ball
# where the touch ends) -- wait_gain, for every pace and with the physics of
# the turn. Off: the walk alone gets wait_gain.
READY = PACE and kinematics.FACING and os.environ.get("FB_READY", "0") != "0"
# How the opponents are moved on for the next moment (FB_READY_MODE):
# "chase" (default): the READY_CHASERS nearest within READY_CHASE_M run at
# where his touch ends, with their own momentum and grip -- a presser who comes
# in fast cannot brake or turn in time, which is what a cut beats; the rest go
# on along their runs; the next pass is the walk's only (as wait_gain), now
# with the turn priced. "carry": everyone goes on along his run and every
# pace weighs the next pass too.
READY_MODE = os.environ.get("FB_READY_MODE", "chase")
READY_CHASERS = 3
READY_CHASE_M = 10.0
READY_CUT_M = 3.5
READY_CUT_ANGLES = np.radians([60.0, 90.0, 120.0, 180.0, -120.0, -90.0, -60.0])


def _end_state(cand, player):
    """His velocity and facing when the touch's cadence is over (the planner's
    own motion: candidates._paced_slow; the sprint at full pace)."""
    from ..constants import DRIBBLE_TOUCH_INTERVAL
    from .candidates import dribble_top_speed
    d = np.asarray(cand.target, dtype=float) - player.pos
    n = float(np.hypot(d[0], d[1]))
    if n < 1e-9:
        return np.asarray(player.velocity, dtype=float), player.facing
    d = d / n
    desired = d * (cand.pace_share * dribble_top_speed(player))
    v = np.asarray(player.velocity, dtype=float)
    for _ in range(int(DRIBBLE_TOUCH_INTERVAL)):
        v = kinematics.step_velocity(v, desired, player.speed)
    sp = float(np.hypot(v[0], v[1]))
    face = v / sp if sp > 0.05 * player.speed else d
    return v, face


def _carried(opponents, ticks):
    """Opponents `ticks` on along their runs (copies; facing kept)."""
    import copy
    out = []
    for o in opponents:
        c = copy.copy(o)
        c.pos = np.array([min(max(float(o.pos[0] + o.velocity[0] * ticks), 1.0), PITCH_LENGTH - 1.0),
                          min(max(float(o.pos[1] + o.velocity[1] * ticks), 1.0), PITCH_WIDTH - 1.0)])
        out.append(c)
    return out


def _chased(opponents, here, ticks):
    """Opponents `ticks` on: the READY_CHASERS nearest `here` (within
    READY_CHASE_M) run at it flat out under their momentum and grip
    (kinematics.step_velocity), facing their run; the rest along their runs."""
    out = _carried(opponents, ticks)
    near = sorted((float(np.hypot(*(o.pos - here))), i) for i, o in enumerate(opponents)
                  if o.position != "GK" and o.speed > 1e-9)
    near = [i for d, i in near[:READY_CHASERS] if d <= READY_CHASE_M]
    for i in near:
        o = opponents[i]
        pos = np.asarray(o.pos, dtype=float).copy()
        v = np.asarray(o.velocity, dtype=float).copy()
        for _ in range(int(ticks)):
            gap = here - pos
            g = float(np.hypot(gap[0], gap[1]))
            desired = gap / g * min(o.speed, g) if g > 1e-9 else np.zeros(2)
            v = kinematics.step_velocity(v, desired, o.speed)
            pos = pos + v
        c = out[i]
        c.pos, c.velocity = pos, v
        sp = float(np.hypot(v[0], v[1]))
        if sp > 1e-9 and getattr(c, "facing", None) is not None:
            c.facing = v / sp
    return out


def readiness(cand, player, state, opponents) -> float:
    """The best next pass or cut from the end of this paced touch (see READY)."""
    import copy
    from ..ball_physics import nominal_pass_speed
    from ..constants import DRIBBLE_CONTINUATION_DISCOUNT, DRIBBLE_TOUCH_INTERVAL
    from .. import value_map as _vm
    from .candidates import _touch_race
    from .interception import LANE_READ, route_survival_many
    from .value import penetration_value, position_value

    team = state.get_team(player.team_id)
    goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
    here = np.asarray(cand.target, dtype=float)
    v_end, face = _end_state(cand, player)
    T = float(DRIBBLE_TOUCH_INTERVAL)
    moved = _chased(opponents, here, T) if READY_MODE == "chase" else _carried(opponents, T)
    best = 0.0

    # the next pass
    mates = [m for m in state.teammates_of(player.player_id) if m.position != "GK"]
    if mates and (READY_MODE != "chase" or cand.pace == "walk"):
        sp = float(np.hypot(v_end[0], v_end[1]))
        pts, turns = [], []
        for m in mates:
            at = m.pos + m.velocity * T
            turn = kinematics.kick_turn_ticks(face, at - here, sp, player.speed)
            at = m.pos + m.velocity * (T + turn)
            pts.append([min(max(float(at[0]), 1.0), PITCH_LENGTH - 1.0),
                        min(max(float(at[1]), 1.0), PITCH_WIDTH - 1.0)])
            turns.append(turn)
        pts = np.array(pts)
        turns = np.array(turns)
        gaps = np.hypot(pts[:, 0] - here[0], pts[:, 1] - here[1])
        keep = gaps >= MIN_PASS_DIST
        if keep.any():
            pts, turns, gaps = pts[keep], turns[keep], gaps[keep]
            paces = _nps(BALL_FRICTION_COEFF, gaps)
            lanes = route_survival_many(here, pts, paces, BALL_FRICTION_COEFF, moved,
                                        delays=turns, read=LANE_READ)
            for pt, lane in zip(pts, lanes):
                if _vm.on(player.team_id):
                    from ..constants import VALUE_GAMMA_PASS
                    v = (_vm.map_value(pt, goal_x) * _vm.kind_scale(here, pt, team.direction, False)
                         * penetration_value(here, pt, moved, goal_x) ** VALUE_GAMMA_PASS)
                else:
                    v = (position_value(pt, goal_x) * _mind.of(team, player).PASS_CONTINUATION_DISCOUNT
                         * penetration_value(here, pt, moved, goal_x))
                best = max(best, float(lane) * v)

    # the next cut
    c, s = np.cos(READY_CUT_ANGLES), np.sin(READY_CUT_ANGLES)
    dirs = np.stack([c * face[0] - s * face[1], s * face[0] + c * face[1]], axis=1)
    spots = here[None, :] + READY_CUT_M * dirs
    inside = ((spots[:, 0] > 1.0) & (spots[:, 0] < PITCH_LENGTH - 1.0)
              & (spots[:, 1] > 1.0) & (spots[:, 1] < PITCH_WIDTH - 1.0))
    if inside.any():
        me = copy.copy(player)
        me.pos, me.velocity, me.facing = here, v_end, face
        spots = spots[inside]
        p_win = _touch_race(me, np.full(len(spots), READY_CUT_M), spots, moved)
        for pt, p in zip(spots, p_win):
            if _vm.on(player.team_id):
                v = _vm.map_value(pt, goal_x) * _vm.kind_scale(here, pt, team.direction, False, dribble=True)
            else:
                v = position_value(pt, goal_x) * _mind.of(team, player).DRIBBLE_CONTINUATION_DISCOUNT
            best = max(best, float(p) * v)
    return best


def readiness_gain(cand, player, state, opponents) -> float:
    """The paced dribble's V multiplier under READY (wait_gain's form, for
    every pace, against the ball where its touch ends)."""
    from ..constants import DRIBBLE_CONTINUATION_DISCOUNT, PACE_WAIT_DISCOUNT
    from .tunables import tempo_bias
    from .value import position_value
    from .. import value_map as _vm

    team = state.get_team(player.team_id)
    goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
    here = np.asarray(cand.target, dtype=float)
    discount = _mind.of(team, player).PACE_WAIT_DISCOUNT ** tempo_bias(player, team)
    if _vm.on(player.team_id) and _vm.NET_MODE:
        stay = _vm.net_value(here, goal_x)
        if stay <= 0.005:
            return 1.0
    elif _vm.on(player.team_id):
        stay = _vm.map_value(here, goal_x)
    else:
        stay = position_value(here, goal_x) * _mind.of(team, player).PASS_CONTINUATION_DISCOUNT * _mind.of(team, player).DRIBBLE_CONTINUATION_DISCOUNT
    return max(1.0, discount * readiness(cand, player, state, opponents) / max(stay, 1e-9))
