"""The commit moment: a patient (low-Tempo) side keeps the ball and draws the
opponents out, then goes when a gap appears (the user's note, 2026-11-05).

Below Tempo 1.0 every brake the slider puts on (forward passes scored down,
the walk scored up, waiting worth more, midfielders and forwards deeper,
support runs a jog) used to hold for the whole match: low Tempo never
attacked. Now a gap lifts them for a few seconds -- the side plays at 1 / Tempo
(0.5 -> 2.0) until the attack is over.

The gap (should_commit), checked on the carrier's decision:
- numbers: more of our outfield players in their half than theirs, or
- a forward option that is clearly on: P >= COMMIT_P (scored without the
  Tempo brakes, which only touch C) and it either lands in their half having
  taken the ball past COMMIT_BEATEN or more opponents goal-side of it, or is
  a pass into the final third to a spot with no opponent within
  COMMIT_FREE_M. (Counted anywhere, the first test fired on balls past two
  pressing forwards in our own half: 11 of 15 commits.)

The commit ends (expire) when the ball is lost, when it goes COMMIT_BACK_M
back from where the commit began, or after COMMIT_TICKS. Then the side waits:
(1 / Tempo - 1) x COMMIT_REST_S seconds on the ball before the next one (6 s at
0.5, 2 s at 0.75). Without it a commit restarted the tick it ended and a 0.5
side was committed 58% of the time it had the ball.

The carrier's own decision on the tick it fires already plays at the commit
tempo (override); the team's state is set in the loop's APPLY phase, so his
teammates read it from the next tick, as for every other signal.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import numpy as np

from ..constants import PITCH_LENGTH, TICK_RATE

# A/B switch (on). Off: Tempo below 1.0 brakes the whole match, as before.
COMMIT = os.environ.get("FB_COMMIT", "1") != "0"

COMMIT_P = 0.75          # a forward option this likely to work is "on"
COMMIT_BEATEN = 2        # ...if it takes the ball past this many opponents
COMMIT_FREE_M = 5.0      # ...or reaches a spot in the final third this free
FINAL_THIRD_M = PITCH_LENGTH / 3.0
COMMIT_TICKS = 8 * TICK_RATE   # how long the brakes stay off, at most
COMMIT_BACK_M = 10.0     # the ball this far back from the start ends it
COMMIT_REST_S = 6.0      # x (1 / Tempo - 1): seconds on the ball before the next

_override: int | None = None   # a team committed for the decision being made


def committed(team) -> bool:
    return COMMIT and (team.commit_ticks > 0 or _override == team.team_id)


@contextmanager
def override(team_id: int):
    """The carrier who spots the gap plays it at the commit tempo now."""
    global _override
    previous, _override = _override, team_id
    try:
        yield
    finally:
        _override = previous


def _outfield(players):
    return [p for p in players if p.position != "GK"]


def numbers_up(state, team) -> bool:
    """More of our outfield players in their half than theirs."""
    half = PITCH_LENGTH / 2.0
    ours = sum((float(p.pos[0]) - half) * team.direction > 0.0 for p in _outfield(team.players))
    theirs = sum((float(o.pos[0]) - half) * team.direction > 0.0
                 for o in _outfield(state.opponents_of(team.team_id)))
    return ours > theirs


def _goal_side(x: float, opponents, direction: int) -> int:
    """Outfield opponents between x and their goal."""
    return sum((float(o.pos[0]) - x) * direction > 0.0 for o in opponents)


def _clearly_on(candidates, player, state, team) -> bool:
    from .on_ball import score_candidate

    opponents = _outfield(state.opponents_of(player.team_id))
    goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
    before = _goal_side(float(player.pos[0]), opponents, team.direction)
    shortlist = []
    for c in candidates:
        if c.kind not in ("pass", "dribble") or c.is_clearance:
            continue
        x = float(c.target[0])
        if (x - float(player.pos[0])) * team.direction <= 0.0:
            continue
        beaten = before - _goal_side(x, opponents, team.direction)
        if (x - PITCH_LENGTH / 2.0) * team.direction <= 0.0:
            beaten = 0                      # only a ball into their half
        free = (
            c.kind == "pass" and abs(goal_x - x) <= FINAL_THIRD_M
            and min(float(np.hypot(*(o.pos - c.target))) for o in opponents) >= COMMIT_FREE_M
        )
        if beaten >= COMMIT_BEATEN or free:
            shortlist.append((beaten, c))
    # The most promising first: the first one on is enough.
    for _, c in sorted(shortlist, key=lambda t: -t[0]):
        if score_candidate(c, player, state).p >= COMMIT_P:
            return True
    return False


def should_commit(candidates, player, state) -> bool:
    """A patient side's carrier sees the gap (see the module docstring)."""
    if not COMMIT or player.position == "GK":
        return False
    from .tunables import tempo_bias

    team = state.get_team(player.team_id)
    if tempo_bias(player, team) >= 1.0:      # not patient, or already committed
        return False
    if team.commit_rest > 0:                 # still drawing them out
        return False
    return numbers_up(state, team) or _clearly_on(candidates, player, state, team)


def start(state, team, x: float) -> None:
    team.commit_ticks = COMMIT_TICKS
    team.commit_from_x = x


def expire(state) -> None:
    """End a commit whose attack is over; called before anyone decides."""
    if not COMMIT:
        return
    owner = state.get_ball_owner()
    holder = owner.team_id if owner is not None else state.ball.last_toucher_team_id
    for team in (state.home_team, state.away_team):
        if team.commit_ticks <= 0:
            if team.commit_rest > 0 and holder == team.team_id:
                team.commit_rest -= 1
            continue
        team.commit_ticks -= 1
        back = (team.commit_from_x - float(state.ball.pos[0])) * team.direction
        if holder != team.team_id or back > COMMIT_BACK_M:
            team.commit_ticks = 0
        if team.commit_ticks == 0:
            tempo = min(1.0, max(0.05, float(team.tactics.tempo)))
            team.commit_rest = int(round((1.0 / tempo - 1.0) * COMMIT_REST_S * TICK_RATE))
