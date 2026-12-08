"""Shot outcomes, counted from what happened to the ball rather than from where
it was aimed.

The user, 2026-11-07: "the match statistics are not always accurate, especially
shots and shots on target." They were judged at the strike, on the ball's
predicted path, and never looked at again. Two matches, 19 shots: 3 shots a
defender blocked were counted on target, one goal came from a shot counted off
target, and one save was credited for a ball going wide -- so on target did not
add up to goals plus saves.

Now each shot is followed (GameState.shot_watch) until it is settled:

  * ON TARGET -- it goes in, or a keeper stops a ball that was heading in (a
    save). A keeper gathering a ball that was going wide is neither.
  * BLOCKED   -- an outfield defender takes it, or deflects it and it does not
    go in afterwards.
  * OFF TARGET -- everything else: wide, over, out of play, picked up by his
    own side, a keeper claiming a ball going wide, or still loose after
    WATCH_TICKS.

so shots = on target + blocked + off target, and on target = goals from shots +
saves (a parried shot that then goes in counts once, as the save).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import GameState, Player

# A shot still unsettled this long after the strike is off target.
WATCH_TICKS = 150


@dataclass(slots=True)
class ShotWatch:
    shooter_id: int
    team_id: int
    tick: int
    # heading_in() at the strike: used only when a keeper takes the ball some
    # way that does not look at the ball's path at that moment.
    predicted_on: bool
    score: tuple[int, int]
    deflected: bool = False


def heading_in(state: GameState, team_id: int) -> bool:
    """Would the ball, as it moves now, cross the goal line inside the posts
    and under the bar of the goal `team_id` attacks?"""
    from .ball_flight import air_ticks, airborne, crossing, height_after
    from .constants import CROSSBAR_HEIGHT, GOAL_BOTTOM_Y, GOAL_TOP_Y, LEFT_GOAL_X, RIGHT_GOAL_X

    team = state.get_team(team_id)
    goal_x = RIGHT_GOAL_X if team.direction == 1 else LEFT_GOAL_X
    ball = state.ball
    if ball.curl != 0.0:
        where = crossing(ball.pos, ball.velocity, ball.height, ball.vz, ball.curl, goal_x)
        return where is not None and GOAL_TOP_Y <= where[0] <= GOAL_BOTTOM_Y and where[1] <= CROSSBAR_HEIGHT
    vx = float(ball.velocity[0])
    if abs(vx) < 1e-9:
        return False
    ticks = (goal_x - float(ball.pos[0])) / vx
    if ticks <= 0.0:
        return False  # going away from the goal
    y = float(ball.pos[1]) + float(ball.velocity[1]) * ticks
    if airborne(ball.height, ball.vz):
        # Slowed by the air (ball_flight.AIR_DRAG): it gets there later.
        pace = float(np.hypot(ball.velocity[0], ball.velocity[1]))
        ticks = air_ticks(pace, pace * ticks)
        if not np.isfinite(ticks):
            return False                     # it comes down long before the line
    if not GOAL_TOP_Y <= y <= GOAL_BOTTOM_Y:
        return False
    return height_after(ball.height, ball.vz, ticks) <= CROSSBAR_HEIGHT


def start(state: GameState, shooter: Player) -> None:
    """A shot has just been struck (game_loop): count it and follow it."""
    if state.shot_watch is not None:
        _settle(state, "blocked" if state.shot_watch.deflected else "off")
    state.stats.side(state, shooter.team_id).shots += 1
    state.stats.player(state, shooter).shots += 1
    from .constants import CROSS_SHOT_TICKS
    ball = state.ball
    ball.shot_from_cross = ball.cross_team_id == shooter.team_id and 0 <= state.tick - ball.cross_tick <= CROSS_SHOT_TICKS
    if ball.shot_from_cross:
        state.stats.side(state, shooter.team_id).cross_shots += 1
    state.shot_watch = ShotWatch(
        shooter_id=shooter.player_id,
        team_id=shooter.team_id,
        tick=state.tick,
        predicted_on=heading_in(state, shooter.team_id),
        score=(state.home_score, state.away_score),
    )


def keeper_stopped(state: GameState, keeper: Player) -> None:
    """A keeper has got to a loose ball (physics: gathered or parried). A save
    only when it is a shot he stopped from going in."""
    watch = state.shot_watch
    if watch is None or keeper.team_id == watch.team_id:
        return
    if heading_in(state, watch.team_id):
        state.stats.side(state, keeper.team_id).saves += 1
        _settle(state, "on")
    else:
        _settle(state, "blocked" if watch.deflected else "off")


def resolve(state: GameState) -> None:
    """Once a tick, after possession and goals are resolved: settle the shot
    being followed if what happened to it is now known."""
    watch = state.shot_watch
    if watch is None:
        return
    ball = state.ball
    if (state.home_score, state.away_score) != watch.score:
        scored_by_home = state.home_score != watch.score[0]
        scorer = state.home_team.team_id if scored_by_home else state.away_team.team_id
        _settle(state, "on" if scorer == watch.team_id else "off")
        return
    if ball.owner_id is not None:
        owner = state.get_player(ball.owner_id)
        if owner.team_id == watch.team_id:
            _settle(state, "blocked" if watch.deflected else "off")
        elif owner.position == "GK":
            # Taken by a keeper some way physics did not report: judge it on
            # the path it had when struck.
            if watch.predicted_on:
                state.stats.side(state, owner.team_id).saves += 1
                _settle(state, "on")
            else:
                _settle(state, "blocked" if watch.deflected else "off")
        else:
            _settle(state, "blocked")
        return
    if ball.last_toucher_team_id is not None and ball.last_toucher_team_id != watch.team_id:
        watch.deflected = True       # off a defender; settled when it goes in or dies
    if state.restart_pause > 0 or state.tick - watch.tick > WATCH_TICKS:
        _settle(state, "blocked" if watch.deflected else "off")


def finish(state: GameState) -> None:
    """Full time with a shot still loose."""
    if state.shot_watch is not None:
        _settle(state, "blocked" if state.shot_watch.deflected else "off")


def _settle(state: GameState, outcome: str) -> None:
    watch = state.shot_watch
    state.shot_watch = None
    if watch is None:
        return
    side = state.stats.side(state, watch.team_id)
    try:
        shooter = state.get_player(watch.shooter_id)
    except KeyError:
        shooter = None
    if outcome == "on":
        side.shots_on_target += 1
        if shooter is not None:
            state.stats.player(state, shooter).shots_on_target += 1
    elif outcome == "blocked":
        side.shots_blocked += 1
    else:
        side.shots_off_target += 1
