"""Defensive depth and Attacking depth: two team sliders for how high the team
plays, one for each phase (the user, 2026-11-10, "build two depth sliders").

Depth (`offensiveness`) moved every station by the same amount with the ball
and without it. These two split it by phase, at team level; a player's own
Depth stays the per-player exception. Neutral (1.0) on both is the game as it
was.

Attacking depth (`offensive_depth`), with the ball: every outfield player's
resting point (off_ball._shape_anchor) is moved up (above 1) or back (below)
the way Depth moves a station -- by his distance from our goal line, so the
deep men move least -- whenever his team has the ball.

Defensive depth (`defensive_depth`), without it:
  * the block. The back caller's line (shape_call.make_call: where the deepest
    slot stands, the whole shape built on it) is raised or dropped by
    DEF_LINE_GAIN x (depth - 1) of its distance from our goal, never below
    BLOCK_LINE_MIN and, raised, never past the ball's recovery depth. The
    resting point without the call moves like Attacking depth's.
  * where they are met. Below 1 nobody steps out to the carrier (or a
    dribbler) until the ball is within ENGAGE_GAIN-scaled reach of our goal:
    at 0.5 it is 37 m out, at 0.75 71 m, at 1 anywhere. Loose balls are still
    raced for. Above 1 the block is simply higher; how many go is Press numbers.
"""
from __future__ import annotations

from .decisions import mind as _mind
from .constants import (
    BLOCK_LINE_MIN,
    GK_DEPTH_LIMIT,
    LEFT_GOAL_X,
    PITCH_LENGTH,
    RECOVER_DEPTH,
    RIGHT_GOAL_X,
    STATION_DEPTH_GAIN,
    STATION_DEPTH_MARGIN,
    TACTIC_BIAS_MAX,
    TACTIC_BIAS_MIN,
)

DEF_LINE_GAIN = 0.6    # the called line moves this share of its depth per unit
ENGAGE_GAIN   = 1.3    # below 1: engage within (1 - this x (1 - depth)) of the pitch


def _clamp(v: float) -> float:
    return min(TACTIC_BIAS_MAX, max(TACTIC_BIAS_MIN, float(v)))


def defensive(team) -> float:
    return _clamp(getattr(team.tactics, "defensive_depth", 1.0))


def offensive(team) -> float:
    return _clamp(getattr(team.tactics, "offensive_depth", 1.0))


def _own_goal_x(team) -> float:
    return LEFT_GOAL_X if team.direction == 1 else RIGHT_GOAL_X


def station_shift(player, team, depth: float) -> float:
    """How far (pitch x, signed) his resting point moves for this depth: his
    station's distance from our goal line scaled as Depth scales it."""
    if abs(depth - 1.0) < 1e-9:
        return 0.0
    s = (float(player.assigned_pos[0]) - _own_goal_x(team)) * team.direction
    if s <= GK_DEPTH_LIMIT:
        return 0.0                       # the keeper stays on his line
    moved = s + (s - GK_DEPTH_LIMIT) * (depth - 1.0) * STATION_DEPTH_GAIN
    moved = min(PITCH_LENGTH - STATION_DEPTH_MARGIN, max(GK_DEPTH_LIMIT, moved))
    return (moved - s) * team.direction


def called_line(line: float, ball_depth: float, team) -> float:
    """The back caller's line (m from our goal) under Defensive depth."""
    d = defensive(team)
    if abs(d - 1.0) < 1e-9:
        return line
    new = max(BLOCK_LINE_MIN, line * (1.0 + (d - 1.0) * DEF_LINE_GAIN))
    if d > 1.0:
        new = min(new, max(line, ball_depth - _mind.of(team).RECOVER_DEPTH))
    return new


def engage_soft(state, team, ball_pos) -> bool:
    """engage_here with a soft line (soft.SOFT_BRANCH): the chance rises over soft.GATE_BAND m around the line, drawn
    once per side and tick, so every man of the side hears the same answer."""
    from . import soft as _soft
    d = defensive(team)
    if d >= 1.0:
        return True
    cache = getattr(state, "_soft_gate", None)
    if cache is None or cache[0] != state.tick:
        cache = (state.tick, {})
        state._soft_gate = cache
    if team.team_id not in cache[1]:
        reach = PITCH_LENGTH * (1.0 - ENGAGE_GAIN * (1.0 - d))
        inside = reach - (float(ball_pos[0]) - _own_goal_x(team)) * team.direction
        cache[1][team.team_id] = _soft.chance(state, "depth_gate", 1000 + team.team_id,
                                              _soft.ramp(inside, 0.0, _soft.GATE_BAND))
    return cache[1][team.team_id]


def engage_here(team, ball_pos) -> bool:
    """May anyone step out to the carrier with the ball where it is?"""
    d = defensive(team)
    if d >= 1.0:
        return True
    reach = PITCH_LENGTH * (1.0 - ENGAGE_GAIN * (1.0 - d))
    return (float(ball_pos[0]) - _own_goal_x(team)) * team.direction <= reach
