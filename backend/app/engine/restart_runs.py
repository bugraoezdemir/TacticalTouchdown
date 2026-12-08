"""Goal kicks and throw-ins taken on the run (FB_RESTART_RUNS, default on).

The user, 2026-11-08: "when game stops via goal kick, all players must rush
to their positions while gk rushes to start the game. But gk only does the
kick when there is no danger - nobody is too close to him to interrupt. So he
can wait. With touch in it is the same principle. It of course takes some
time for a player to go and get the ball to use touch in. In that period, all
players rush to their locations."

Before: at the whistle everyone was teleported (both teams to their stations
at a goal kick, the taker onto the ball at a throw-in) and play resumed after
a fixed pause. Now, once the dead-ball beat is over, nobody is moved: the
taker runs to the ball while everyone else runs to where he belongs, and play
starts when the taker is on the ball and it is safe to take:

  goal kick  the keeper's places (formation stations, attackers held onside
             and out of his box); he takes it once he is on the ball and no
             opponent is inside his penalty area -- the law's own distance,
             and what "nobody too close to interrupt" means at a goal kick.
  throw-in   everyone's shape position around the ball (off_ball._shape_anchor,
             the place he takes up in open play); the nearest outfielder goes
             to the ball and throws as soon as he has it.

The run is real movement (game_loop._restart_setup_tick moves everyone with the
same kinematics as open play) and the clock runs, as it does in a match.
Corners, kick-offs and free kicks still lay out as before.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

RESTART_RUNS = os.environ.get("FB_RESTART_RUNS", "1") != "0"

# At a throw-in the side NOT throwing defends as in open play
# (FB_THROW_DEFEND, game_loop._throw_in_defence): the user, 2026-11-13, "near
# the opponent's goal they keep their normal formation as in the kickoff while
# the ball is so close to their goal. They should behave the same as they are
# under attack in that moment." Off: everyone runs to his shape spot
# (targets below). THROW_DISTANCE_M: the law's 2 m from the thrower.
THROW_DEFEND = os.environ.get("FB_THROW_DEFEND", "1") != "0"
THROW_DISTANCE_M = 2.0

# Throw-ins taken like throw-ins (FB_THROW_OFFER, default on; 2026-11-22).
# Traced with the restart law on (scratch/personal/luck/throwins.py, 50
# throw-ins in 24 matches): 38% went to the other side (68% in the final
# third). He threw the moment he reached the ball; no teammate was within 15 m
# of him at 70% of throw-ins (the others stood at their shape spots); and the
# throw was a kick -- median 30 m, half of them over 30 m. Now:
#   - two teammates come to offer (THROW_OFFER_SPOTS: along the line upfield,
#     and infield), the nearest man to each spot; the rest as before;
#   - he throws once one of them is within THROW_MAX_M and has no opponent
#     within THROW_FREE_M, or once he has waited THROW_WAIT_TICKS on the ball;
#   - a throw goes at most THROW_MAX_M (on_ball: the restart taker's options).
# Off: as before (shape spots, throw at once, any pass).
THROW_OFFER = os.environ.get("FB_THROW_OFFER", "1") != "0"
THROW_MAX_M = 25.0
THROW_FREE_M = 3.0
THROW_WAIT_TICKS = 90              # 3 s on the ball at most
# (along the line toward their goal, in from the line): one short up the line,
# one square infield.
THROW_OFFER_SPOTS = ((10.0, 3.0), (0.0, 11.0))

# The taker is "on the ball" within this; he is then set on it exactly.
RESTART_ARRIVE_M = 1.0
# On the ball and safe for this long before he plays it: picking it up, placing it.
RESTART_SETTLE_TICKS = 15          # 0.5 s
# A safety valve, never the rule: past this the restart is forced (opponents
# still in the box are moved out, the taker is put on the ball).
RESTART_MAX_WAIT_TICKS = 450       # 15 s

# The rules of 2026-12-02 (state.rules_restart; the user: "opponents need to stay with more distance before the
# ball owner uses the ball ... There should be a time interval between the offside whistle and the teams'
# preparation. Also opponents have to leave distance to the ball and the kicker. This is a general rule for all free
# balls."): offside free kicks (kind "offside") and corners are set up on the run as throw-ins are; the opponents
# keep keep_m(kind) from the ball -- they defend as in open play outside it (game_loop._throw_in_defence) -- and the
# taker plays it only once none is inside and, at a free kick or a corner, RESTART_PREP_TICKS after the whistle; if
# the safety valve forces it, anyone still inside is moved out.
FREE_KICK_KEEP_M = 9.15            # the laws' distance at free kicks and corners
THROW_KEEP_M = 3.0                 # at a throw-in (the laws' 2 m; the user asked for more room)
RESTART_PREP_TICKS = 60            # 2 s from the whistle before a free kick or a corner is taken
SET_KINDS = ("throw_in", "offside", "corner")     # set up like a throw-in (corner and offside under rules_restart)


def keep_m(state, kind: str) -> float:
    """How far the opponents keep from the ball at a restart of this kind."""
    if not getattr(state, "rules_restart", False):
        return THROW_DISTANCE_M
    return THROW_KEEP_M if kind == "throw_in" else FREE_KICK_KEEP_M


def too_close(state, setup) -> list:
    """The opponents inside keep_m of the ball (rules_restart only)."""
    r = keep_m(state, setup.kind)
    return [o for o in state.all_players()
            if o.team_id != setup.team_id and float(np.hypot(*(o.pos - setup.spot))) < r]


def move_out(state, setup) -> None:
    """The safety valve: everyone still inside keep_m is set just outside it, straight away from the ball."""
    from .constants import PITCH_LENGTH, PITCH_WIDTH
    r = keep_m(state, setup.kind) + 0.1
    for o in too_close(state, setup):
        way = o.pos - setup.spot
        d = float(np.hypot(way[0], way[1]))
        u = way / d if d > 1e-9 else np.array([-float(state.get_team(setup.team_id).direction), 0.0])
        o.pos = np.clip(setup.spot + u * r, 0.0, [PITCH_LENGTH, PITCH_WIDTH])
        o.velocity = np.zeros(2)


@dataclass
class RestartSetup:
    kind: str                  # "goal_kick" | "throw_in"
    team_id: int
    taker_id: int
    spot: np.ndarray
    started_tick: int
    goal_x: float | None = None        # goal kick: the keeper's own goal line
    ready_tick: int | None = None      # on the ball and safe since
    arrived_tick: int | None = None    # throw-in: the taker on the ball since


def begin(state, kind: str, team_id: int, taker, spot: np.ndarray,
          goal_x: float | None = None) -> None:
    """The whistle: the ball is dead at `spot`, nobody has it, and from the end
    of the dead-ball beat everyone runs (game_loop)."""
    ball = state.ball
    for p in state.all_players():
        p.has_ball = False
        # A run he was on before the whistle is over; so is the sticky pull
        # back to his last open-play target.
        p.attack_call = None
        p.last_off_ball_target = None
    ball.owner_id = None
    ball.pos = np.asarray(spot, dtype=float).copy()
    ball.velocity = np.zeros(2)
    ball.state = "stationary"
    ball.ground()
    ball.is_cross = False
    ball.restart_taker_id, ball.restart_kind = None, None
    state.restart_setup = RestartSetup(kind=kind, team_id=team_id, taker_id=taker.player_id,
                                       spot=np.asarray(spot, dtype=float).copy(),
                                       started_tick=state.tick, goal_x=goal_x)


def targets(state, setup: RestartSetup) -> dict[int, np.ndarray]:
    """Where everyone runs to this tick."""
    from .decisions.off_ball import _shape_anchor
    from .offside import offside_line

    out: dict[int, np.ndarray] = {}
    offers = offer_targets(state, setup) if setup.kind == "throw_in" and THROW_OFFER else {}
    for team in (state.home_team, state.away_team):
        line = offside_line(state, team) if setup.kind == "goal_kick" else None
        for p in team.players:
            if p.player_id == setup.taker_id:
                out[p.player_id] = setup.spot.copy()
                continue
            if p.player_id in offers:
                out[p.player_id] = offers[p.player_id]
                continue
            if setup.kind in SET_KINDS:
                out[p.player_id] = _shape_anchor(p, state.ball, team, state)
                continue
            # Goal kick: the stations the old teleport used, held onside
            # against the other side's line as it is now (it moves up as they
            # run out)...
            t = p.assigned_pos.copy()
            if (float(t[0]) - line) * team.direction > 0.0:
                t[0] = line
            # ...and the attackers out of the keeper's box.
            if team.team_id != setup.team_id:
                t = out_of_box(t, setup.goal_x)
            out[p.player_id] = t
    return out


def offer_targets(state, setup: RestartSetup) -> dict[int, np.ndarray]:
    """Throw-in: the teammates who come to offer and where (THROW_OFFER_SPOTS),
    the nearest outfielder to each spot."""
    from .constants import PITCH_LENGTH, PITCH_WIDTH

    team = state.get_team(setup.team_id)
    up = float(team.direction)
    inward = 1.0 if setup.spot[1] < PITCH_WIDTH / 2.0 else -1.0
    free = [p for p in team.players if p.player_id != setup.taker_id and p.position != "GK"]
    out: dict[int, np.ndarray] = {}
    for along, inn in THROW_OFFER_SPOTS:
        spot = np.array([float(setup.spot[0]) + along * up, float(setup.spot[1]) + inn * inward])
        spot = np.clip(spot, [1.0, 1.0], [PITCH_LENGTH - 1.0, PITCH_WIDTH - 1.0])
        if not free:
            break
        p = min(free, key=lambda q: float(np.hypot(*(q.pos - spot))))
        free.remove(p)
        out[p.player_id] = spot
    return out


def throw_option(state, setup: RestartSetup) -> bool:
    """Is a teammate within THROW_MAX_M of the throw with no opponent within THROW_FREE_M of him?"""
    opps = [o for o in state.all_players() if o.team_id != setup.team_id]
    for p in state.get_team(setup.team_id).players:
        if p.player_id == setup.taker_id or p.position == "GK":
            continue
        if float(np.hypot(*(p.pos - setup.spot))) > THROW_MAX_M:
            continue
        if all(float(np.hypot(*(o.pos - p.pos))) >= THROW_FREE_M for o in opps):
            return True
    return False


def safe(state, setup: RestartSetup) -> bool:
    """May the taker play it? A goal kick waits until no opponent is inside the
    keeper's penalty area; a throw-in goes as soon as he has the ball -- or,
    under THROW_OFFER, once a teammate is free within reach of a throw or he
    has waited THROW_WAIT_TICKS."""
    if getattr(state, "rules_restart", False) and setup.kind in SET_KINDS:
        # nobody inside the distance; a free kick or a corner also waits for its preparation time
        if too_close(state, setup):
            return False
        if setup.kind != "throw_in" and state.tick - setup.started_tick < RESTART_PREP_TICKS:
            return False
    if setup.kind == "throw_in" and THROW_OFFER:
        if setup.arrived_tick is None:
            setup.arrived_tick = state.tick
        return throw_option(state, setup) or state.tick - setup.arrived_tick >= THROW_WAIT_TICKS
    if setup.kind != "goal_kick":
        return True
    from .physics import in_penalty_area

    return not any(in_penalty_area(p.pos, setup.goal_x)
                   for p in state.all_players() if p.team_id != setup.team_id)


def go_live(state, setup: RestartSetup, forced: bool = False) -> None:
    """He plays it: on the ball, facing into the pitch, and play is on."""
    from . import kinematics
    from .constants import PITCH_WIDTH
    from .physics import _give_possession, clear_opponents_from_box, mark_restart_taker

    taker = state.get_player(setup.taker_id)
    if forced and setup.kind == "goal_kick":
        clear_opponents_from_box(state, setup.team_id, setup.goal_x)
    if forced and getattr(state, "rules_restart", False) and setup.kind in SET_KINDS:
        move_out(state, setup)
    taker.pos = setup.spot.copy()
    taker.velocity = np.zeros(2)
    taker.prev_move_target = None
    if kinematics.FACING:
        if setup.kind in ("goal_kick", "offside"):
            taker.facing = np.array([float(state.get_team(setup.team_id).direction), 0.0])
        else:
            taker.facing = np.array([0.0, 1.0 if setup.spot[1] < PITCH_WIDTH / 2.0 else -1.0])
    _give_possession(state, state.ball, taker)
    mark_restart_taker(state, taker, setup.kind)
    state.ball.pos = setup.spot.copy()
    state.restart_setup = None
    state.restart_waits.append((setup.kind, state.tick - setup.started_tick, forced))


def out_of_box(pos: np.ndarray, goal_x: float) -> np.ndarray:
    """`pos` moved just outside the penalty area of the goal at `goal_x`, the
    shortest way (physics.clear_opponents_from_box's rule); unchanged if it is
    outside already."""
    from .constants import (BOX_CLEARANCE, PENALTY_AREA_BOTTOM, PENALTY_AREA_DEPTH,
                            PENALTY_AREA_TOP, PITCH_LENGTH, PITCH_WIDTH)

    depth = abs(float(pos[0]) - goal_x)
    inside = (depth <= PENALTY_AREA_DEPTH + BOX_CLEARANCE
              and PENALTY_AREA_TOP - BOX_CLEARANCE <= float(pos[1])
              <= PENALTY_AREA_BOTTOM + BOX_CLEARANCE)
    if not inside:
        return pos
    edge_x = (goal_x + PENALTY_AREA_DEPTH + BOX_CLEARANCE if goal_x < PITCH_LENGTH / 2.0
              else goal_x - PENALTY_AREA_DEPTH - BOX_CLEARANCE)
    out_x = abs(float(pos[0]) - edge_x)
    top_gap = abs(float(pos[1]) - (PENALTY_AREA_TOP - BOX_CLEARANCE))
    bottom_gap = abs(float(pos[1]) - (PENALTY_AREA_BOTTOM + BOX_CLEARANCE))
    if out_x <= min(top_gap, bottom_gap):
        moved = np.array([edge_x, float(pos[1])])
    elif top_gap <= bottom_gap:
        moved = np.array([float(pos[0]), PENALTY_AREA_TOP - BOX_CLEARANCE])
    else:
        moved = np.array([float(pos[0]), PENALTY_AREA_BOTTOM + BOX_CLEARANCE])
    return np.clip(moved, 0.0, [PITCH_LENGTH, PITCH_WIDTH])
