"""Dice version 2 (workplan 10.11; the user's decisions on the Match Dice page, 2026-11-26). Switch: FB_DICE2=1 (off by
default: then nothing changes and old matches replay exactly).

  touch_jump   no dice: the jump off a taming touch depends only on the incoming ball (game_loop._jump_now).
  block        modelled as a touch. The blocker chooses where the ball goes (to a free teammate in reach, else clear:
               away from his own goal and toward the nearer touchline), limited by his body: within BODY_CONE of where
               he faces, a target outside it clamped to the nearest edge. He cannot choose the pace: a fixed share of
               the incoming pace (BLOCK_RESTITUTION), no dice. His aim error grows with the incoming pace: none at his
               easy speed, BLOCK_AIM_SD_MAX at the hard speed. A ball at or below his easy speed is not deflected at
               all: he takes it (the block becomes a tame).
  parry        the same model for the keeper: he chooses the direction, wide of the post on the side the ball came,
               away from the middle of the goal (PARRY_WIDE from straight out), limited by the same body cone; the pace
               stays GK_PARRY_RESTITUTION of the shot; aim error growing with the shot's pace up to PARRY_AIM_SD_MAX.
               (Below GK_GATHER_SPEED, 25.5 m/s, he already catches it.)
  contest      a loose ball reached by both sides in the same tick with equal summed strength (every one-against-one
               between the test players): the player nearer the ball's path wins it, no coin; only a truly level
               distance falls back to the per-match tie-break order.
The remaining dice (kick direction and length, shot lift and curl, trap, miscontrol, touch aim) are unchanged; scaled
by FB_LUCK_SCALE as before.
"""
import math
import os

import numpy as np

ON = os.environ.get("FB_DICE2", "0") == "1"
BODY_CONE = math.radians(90.0)
BLOCK_AIM_SD_MAX = 0.5          # rad sd at the hard speed (the old uniform +-0.6 rad had an sd of 0.35)
PARRY_AIM_SD_MAX = 0.5
PARRY_WIDE = math.radians(60.0)  # from straight out of goal, toward the side the shot came
FREE_TEAMMATE_M = 3.0           # a teammate counts as free with no opponent this close
TEAMMATE_REACH_M = 25.0         # ...and within this distance


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.hypot(v[0], v[1]))
    return None if n < 1e-9 else v / n


def _angle(v):
    return math.atan2(float(v[1]), float(v[0]))


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def clamp_to_cone(direction, facing):
    """The direction, turned to the nearest edge of the body cone around `facing` if it lies outside."""
    f = _unit(facing) if facing is not None else None
    d = _unit(direction)
    if f is None or d is None:
        return d
    off = _wrap(_angle(d) - _angle(f))
    if abs(off) <= BODY_CONE:
        return d
    a = _angle(f) + math.copysign(BODY_CONE, off)
    return np.array([math.cos(a), math.sin(a)])


def _rotate(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _own_goal_x(state, player):
    from .constants import PITCH_LENGTH
    team = state.get_team(player.team_id)
    return 0.0 if team.direction == 1 else PITCH_LENGTH


def block_target(state, blocker):
    """Where the blocker wants the ball: a free teammate in reach, else a clearance wide and away from goal."""
    from .constants import PITCH_WIDTH
    mates = [p for p in state.all_players() if p.team_id == blocker.team_id and p is not blocker and p.position != "GK"]
    opps = [p for p in state.all_players() if p.team_id != blocker.team_id]
    best, best_free = None, FREE_TEAMMATE_M
    for m in mates:
        gap = m.pos - blocker.pos
        if float(np.hypot(gap[0], gap[1])) > TEAMMATE_REACH_M:
            continue
        free = min(float(np.hypot(*(o.pos - m.pos))) for o in opps) if opps else 99.0
        if free > best_free:
            best, best_free = m, free
    if best is not None:
        return best.pos - blocker.pos
    goal_x = _own_goal_x(state, blocker)
    out = 1.0 if goal_x == 0.0 else -1.0                      # away from his own goal along x
    side = -1.0 if blocker.pos[1] < PITCH_WIDTH / 2.0 else 1.0  # toward the nearer touchline
    return np.array([out * math.cos(math.radians(45.0)), side * math.sin(math.radians(45.0))])


def aim_error_sd(speed, player, sd_max):
    from .decisions.control import hardness
    return sd_max * hardness(speed, player)


def block_direction(state, blocker, speed):
    from . import luck as _luck
    d = clamp_to_cone(block_target(state, blocker), getattr(blocker, "facing", None))
    if d is None:
        return None
    sd = aim_error_sd(speed, blocker, BLOCK_AIM_SD_MAX)
    if sd > 0.0:
        d = _rotate(d, float(_luck.rng(state, "block_angle", blocker).normal(0.0, sd)))
    return d


def parry_direction(state, keeper, own_goal_x, speed):
    from . import luck as _luck
    from .constants import PITCH_WIDTH
    out = 1.0 if own_goal_x < 50.0 else -1.0
    side = 1.0 if float(state.ball.pos[1]) >= PITCH_WIDTH / 2.0 else -1.0   # the side the shot came, away from the middle
    target = np.array([out * math.cos(PARRY_WIDE), side * math.sin(PARRY_WIDE)])
    d = clamp_to_cone(target, getattr(keeper, "facing", None))
    sd = aim_error_sd(speed, keeper, PARRY_AIM_SD_MAX)
    if sd > 0.0:
        d = _rotate(d, float(_luck.rng(state, "parry", keeper).normal(0.0, sd)))
    return d


def contest_winner_team(on_ball, tied, rank):
    """Of the tied sides, the one whose player is nearest the ball (path); level distances by the tie-break rank."""
    cands = [(d, rank.get(p.player_id, 0), p) for p, d in on_ball if p.team_id in tied]
    if not cands:
        return tied[0]
    cands.sort(key=lambda t: (t[0], t[1]))
    return cands[0][2].team_id
