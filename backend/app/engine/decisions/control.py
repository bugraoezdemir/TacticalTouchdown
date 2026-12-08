"""
Receiving the ball: how pace affects a first touch.

Two numbers, both in [0, 1], both 1 for anything slower than a player's easy
speed and falling linearly to the hard speed (see CONTROL_* in constants):

  control_probability -- a clean trap: the ball is his, at his feet
  first_time_quality  -- how well he can pass or shoot it without trapping

Relative speed is what the receiver feels: the ball's velocity minus his own,
so a runner taking a ball along his run feels it slower than a man standing
still. Pure functions; physics sets the pending first touch at capture, the
on-ball decision reads it, the game loop applies the outcome.
"""
from __future__ import annotations

import numpy as np

from ..constants import (
    AERIAL_CONTROL_FACTOR,
    CONTROL_COMFORT,
    CONTROL_HEIGHT,
    CONTROL_EASY_SPEED,
    CONTROL_HARD_SPEED,
    CONTROL_MIN_P,
    CONTROL_SKILL_SPAN,
    FIRST_TIME_MIN_Q,
)


import os as _os

# The first-time strike knows where the ball comes from (FB_STRIKE_DIRECTION):
# its error by the angle (strike_weight) and a ground shot's pace by the
# rebound (strike_speed). Off: the error by the incoming pace only.
STRIKE_DIRECTION = _os.environ.get("FB_STRIKE_DIRECTION", "1") != "0"


def strike_weight(came_from, kick, in_air: bool) -> float:
    """The share of FIRST_TIME_ERROR_GAIN for a ball that comes from
    `came_from` (a direction, relative to him) struck along `kick`:
    STRIKE_HEAD_ON played back the way it came, STRIKE_BEHIND(_AIR) from
    straight behind, by (1 - cos) / 2 between. 1 when either is unknown."""
    from ..constants import STRIKE_BEHIND, STRIKE_BEHIND_AIR, STRIKE_HEAD_ON

    if not STRIKE_DIRECTION or came_from is None or kick is None:
        return 1.0
    a, b = np.asarray(came_from, float), np.asarray(kick, float)
    na, nb = float(np.hypot(a[0], a[1])), float(np.hypot(b[0], b[1]))
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    cos = float(a @ b) / (na * nb)
    behind = STRIKE_BEHIND_AIR if in_air else STRIKE_BEHIND
    return STRIKE_HEAD_ON + (behind - STRIKE_HEAD_ON) * (1.0 - cos) / 2.0


# A ball from behind is hard whatever its pace (FB_STRIKE_BLIND, on; constants
# STRIKE_BLIND_*). FB_STRIKE_BLIND=0: the angle counts only through the ball's
# pace, the play of before 2026-11-16.
STRIKE_BLIND = _os.environ.get("FB_STRIKE_BLIND", "1") != "0"


def blind_share(came_from, kick, in_air: bool, air: "float | None" = None, ground: "float | None" = None) -> float:
    """How much of a first-time strike along `kick` is lost because the ball
    comes from where he cannot see it: 0 from in front or from the side,
    rising with the angle to STRIKE_BLIND_AIR (GROUND) from straight behind.
    It does not depend on the ball's pace. 0 when either is unknown."""
    from ..constants import STRIKE_BLIND_AIR, STRIKE_BLIND_GROUND

    if not (STRIKE_DIRECTION and STRIKE_BLIND) or came_from is None or kick is None:
        return 0.0
    a, b = np.asarray(came_from, float), np.asarray(kick, float)
    na, nb = float(np.hypot(a[0], a[1])), float(np.hypot(b[0], b[1]))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    cos = float(a @ b) / (na * nb)
    # `air`, `ground`: a player's own estimate of the two (his mind) in place of the real ones.
    full = (STRIKE_BLIND_AIR if air is None else air) if in_air else (STRIKE_BLIND_GROUND if ground is None else ground)
    return full * max(0.0, -cos)


def strike_error_factor(player, kick=None) -> float:
    """What his pending first touch does to his strike's angle error along
    `kick`: x(1 + FIRST_TIME_ERROR_GAIN x hardness x strike_weight), a header
    counted at least half hard. 1 with no first touch pending."""
    from ..constants import FIRST_TIME_ERROR_GAIN

    if player.first_touch_speed <= 0.0:
        return 1.0
    hard = hardness(player.first_touch_speed, player)
    if player.first_touch_height > CONTROL_HEIGHT:
        hard = max(hard, 0.5)
    factor = 1.0 + FIRST_TIME_ERROR_GAIN * hard * strike_weight(
        came_from(player), kick, player.first_touch_height > 0.0)
    if STRIKE_BLIND:
        from ..constants import STRIKE_BLIND_ERROR
        factor += STRIKE_BLIND_ERROR * blind_share(came_from(player), kick, player.first_touch_height > 0.0)
    return factor


def came_from(player):
    """Where his pending first-time ball comes from, relative to his run;
    None with nothing pending."""
    v = getattr(player, "first_touch_velocity", None)
    if v is None or player.first_touch_speed <= 0.0:
        return None
    return -(np.asarray(v, float) - np.asarray(player.velocity, float))


def planned_first_time_quality(receiver, incoming, kick, in_air: bool, doubt: float = 1.0, blind: float = 1.0) -> float:
    """first_time_quality for a ball he has not got yet: arriving at
    velocity `incoming` while he moves as now, to be struck along `kick`.
    `doubt`, `blind`: how much the one who judges it (the crosser) makes of the
    ball's pace and of its coming from behind, as multiples of the engine's."""
    rel = np.asarray(incoming, float) - np.asarray(receiver.velocity, float)
    speed = float(np.hypot(rel[0], rel[1]))
    return (first_time_quality(speed, receiver, strike_weight(-rel, kick, in_air), doubt)
            * (1.0 - min(0.95, blind * blind_share(-rel, kick, in_air))))


def strike_speed(player, kick, speed: float) -> float:
    """A ground shot's pace struck first time along `kick`: `speed` plus
    STRIKE_REBOUND of the incoming ball's pace against that line (relative to
    him), within STRIKE_SPEED_RANGE of it. `speed` with nothing pending."""
    from ..constants import STRIKE_REBOUND, STRIKE_SPEED_RANGE

    if not STRIKE_DIRECTION:
        return speed
    came = came_from(player)
    k = np.asarray(kick, float)
    nk = float(np.hypot(k[0], k[1]))
    if came is None or nk < 1e-9:
        return speed
    toward = float(came @ k) / nk          # its pace at him along the shot's line, back
    lo, hi = STRIKE_SPEED_RANGE
    return min(hi * speed, max(lo * speed, speed + STRIKE_REBOUND * toward))


def easy_speed(player) -> float:
    """The pace this player still takes cleanly; better dribblers take more."""
    skill = min(1.0, max(0.0, float(player.dribbling) / 100.0))
    return CONTROL_EASY_SPEED * (1.0 - CONTROL_SKILL_SPAN / 2.0 + CONTROL_SKILL_SPAN * skill)


def hardness(speed: float, player) -> float:
    """0 at or below his easy speed, 1 at the hard speed and beyond."""
    easy = easy_speed(player)
    if speed <= easy:
        return 0.0
    return min(1.0, (speed - easy) / max(CONTROL_HARD_SPEED - easy, 1e-9))


def control_probability(speed: float, player) -> float:
    """Chance a ball arriving at `speed` (relative, m/tick) is trapped cleanly."""
    return 1.0 - (1.0 - CONTROL_MIN_P) * hardness(speed, player)


def first_time_quality(speed: float, player, weight: float = 1.0, doubt: float = 1.0) -> float:
    """How well a ball arriving at `speed` can be played on without a trap;
    `weight` (strike_weight) for where it comes from against the kick, `doubt`
    for how much the one who judges makes of the pace (1: the engine)."""
    return max(0.05, 1.0 - (1.0 - FIRST_TIME_MIN_Q) * doubt * min(1.0, hardness(speed, player) * weight))


def trap_probability(player) -> float:
    """His chance of controlling the first touch he has pending.

    A header cannot be trapped at all; a ball still in the air below the
    chest can, but less surely than one along the ground.
    """
    if player.first_touch_height > CONTROL_HEIGHT:
        return 0.0
    p = control_probability(player.first_touch_speed, player)
    if player.first_touch_height > 0.0:
        p *= AERIAL_CONTROL_FACTOR
    return p


# The first touch as a choice: a fast ball taken on with one touch
# (constants.FIRST_TOUCH_*). 0 restores first time or a dead stop only.
FIRST_TOUCH = _os.environ.get("FB_FIRST_TOUCH", "1") != "0"
# For head-to-head tests: None = both sides, else the team ids that have the
# first touch as a choice and the time cost of a touch (candidates.TOUCH_TIME).
TOUCH_TEAMS = None


def touch_side(team_id) -> bool:
    return TOUCH_TEAMS is None or team_id in TOUCH_TEAMS


# What fast balls were used for, counted for measurements (scratch/touch_probe.py).
TOUCH_COUNTS = {"first_time": 0, "touch": 0, "stop": 0, "touch_lost": 0, "stop_lost": 0}


def touch_probability(player, way) -> float:
    """His chance of taking the fast ball he has pending on with one touch
    along `way`: trap_probability ** weight, the weight by the angle between
    the way the ball travels (relative to his run) and the touch."""
    from ..constants import FIRST_TOUCH_ALONG, FIRST_TOUCH_TURNED

    p = trap_probability(player)
    v = getattr(player, "first_touch_velocity", None)
    if p <= 0.0 or v is None:
        return p
    rel = np.asarray(v, float) - np.asarray(player.velocity, float)
    w = np.asarray(way, float)
    nr, nw = float(np.hypot(rel[0], rel[1])), float(np.hypot(w[0], w[1]))
    if nr < 1e-9 or nw < 1e-9:
        return p
    cos = float(rel @ w) / (nr * nw)
    weight = FIRST_TOUCH_ALONG + (FIRST_TOUCH_TURNED - FIRST_TOUCH_ALONG) * (1.0 - cos) / 2.0
    return float(p ** weight)


def comfortable_strike(dist: float, receiver, friction: float) -> float:
    """The strike that reaches `dist` at just under the receiver's easy speed.

    The judged pace: as firm as it can be while still a clean first touch.
    Friction takes `friction` off every tick, so a ball arriving at a after t
    ticks left at a + friction*t, having covered a*t + friction*t*(t-1)/2;
    solve that for t.
    """
    a = CONTROL_COMFORT * easy_speed(receiver)
    if friction <= 0.0:
        return a
    b = a - friction / 2.0
    t = (-b + np.sqrt(b * b + 2.0 * friction * dist)) / friction
    return a + friction * t


def relative_speed(ball_velocity: np.ndarray, player_velocity: np.ndarray) -> float:
    d = np.asarray(ball_velocity, float) - np.asarray(player_velocity, float)
    return float(np.hypot(d[0], d[1]))


# ── The physics of the first touch (workplan 8.11; the user, 2026-11-17) ────────
# constants TOUCH_* and REDIRECT_CARRY. Off (the default for now): the dice of
# before -- a clean trap or a ball squirming loose (FB_TOUCH_PHYSICS=0). On (the default): control TAMES the ball
# (it jumps on by what he cannot cushion), a first-time strike REDIRECTS it
# (the incoming ball pulls it and sets a floor on its pace).
TOUCH_PHYSICS = _os.environ.get("FB_TOUCH_PHYSICS", "1") != "0"   # on by default from 2026-11-17 (training and game on it)
# For head-to-head tests: None = both sides, else the team ids that play with it (FB_TOUCH_TEAMS="1" or "1+2").
PHYSICS_TEAMS = (None if not _os.environ.get("FB_TOUCH_TEAMS")
                 else frozenset(int(t) for t in _os.environ["FB_TOUCH_TEAMS"].split("+")))


def physics_for(team_id) -> bool:
    """The physics of the first touch holds for this side's touches."""
    return TOUCH_PHYSICS and (PHYSICS_TEAMS is None or team_id in PHYSICS_TEAMS)


def roll_distance(speed: float) -> float:
    """How far a ball he has touched rolls at `speed` (m/tick) before it stops."""
    from ..ball_physics import carry_distance
    from ..constants import DRIBBLE_FRICTION_COEFF

    return float(carry_distance(max(0.0, float(speed)), DRIBBLE_FRICTION_COEFF)) if speed > 0.0 else 0.0


def jump_share(speed: float, player, aerial: bool = False, graded_on: bool = False, cap: float = 1.0) -> float:
    """The share of a ball's pace (relative to him, m/tick) he cannot cushion:
    0 up to his easy speed, TOUCH_JUMP_HARD at the hard speed and beyond; a
    ball off the chest or thigh is harder (/ AERIAL_CONTROL_FACTOR). Under the
    graded touch (`graded_on`) graded_share, at most `cap` (turn_back_cap)."""
    from ..constants import TOUCH_JUMP_HARD

    if graded_on:
        return min(cap, graded_share(speed, player, aerial))
    e = TOUCH_JUMP_HARD * hardness(speed, player)
    return e / AERIAL_CONTROL_FACTOR if aerial else e


def jump_speed(speed: float, player, aerial: bool = False, read: float = 1.0, graded_on: bool = False,
               cap: float = 1.0) -> float:
    """How fast a ball tamed at `speed` jumps on, m/tick; `read`: the judge's
    estimate as a multiple of the truth (mind: touch_jump)."""
    return read * jump_share(speed, player, aerial, graded_on, cap) * float(speed)


def pending_jump(player, read: float = 1.0, graded_on: bool = False, way=None) -> float:
    """jump_speed for the first touch he has pending; 0 with none pending or
    for a header, which cannot be tamed. Under the graded touch, sent along
    `way` (turn_back_cap; None: sent on)."""
    if player.first_touch_speed <= 0.0 or player.first_touch_height > CONTROL_HEIGHT:
        return 0.0
    cap = turn_back_cap(incoming_relative(player), way) if graded_on and way is not None else 1.0
    return jump_speed(player.first_touch_speed, player, player.first_touch_height > 0.0, read, graded_on, cap)


def touch_jump_extra(player, touch: float, speed: float, jump: float) -> float:
    """How much further than he meant a one-touch take runs when the ball
    jumps by `jump` (m/tick) on a touch of `touch` metres launched at `speed`:
    both balls slow alike, so the jump puts it jump x t ahead by the time he
    meant to meet it -- no more than the extra roll it has."""
    from ..constants import DRIBBLE_TOUCH_INTERVAL
    from .candidates import dribble_top_speed

    if jump <= 0.0:
        return 0.0
    t = max(DRIBBLE_TOUCH_INTERVAL, touch / max(dribble_top_speed(player), 1e-9))
    return max(0.0, min(jump * t, roll_distance(speed + jump) - roll_distance(speed)))


def incoming_relative(player):
    """His pending ball's velocity relative to his run, along the ground;
    None with nothing pending."""
    v = getattr(player, "first_touch_velocity", None)
    if v is None or player.first_touch_speed <= 0.0:
        return None
    return np.asarray(v, float)[:2] - np.asarray(player.velocity, float)[:2]


def redirect(incoming_rel, kick, rebound: float | None = None) -> np.ndarray:
    """The ball off a first-time strike given as `kick` (the velocity it would
    have off a still ball), with the incoming ball `incoming_rel` (relative to
    him) in it. Along the kick's line: at least `rebound` (STRIKE_REBOUND for
    the foot, HEAD_REBOUND for a header) of the pace that comes at him, at
    least the pace already going the kick's way.
    Across it: REDIRECT_CARRY of the incoming pace stays in the ball."""
    from ..constants import REDIRECT_CARRY, STRIKE_REBOUND

    if rebound is None:
        rebound = STRIKE_REBOUND
    k = np.asarray(kick, float)
    s = float(np.hypot(k[0], k[1]))
    if incoming_rel is None or s < 1e-9:
        return k.copy()
    n = k / s
    u = np.asarray(incoming_rel, float)[:2]
    un = float(u @ n)
    across = u - un * n
    floor = rebound * -un if un < 0.0 else un
    return n * max(s, floor) + REDIRECT_CARRY * across


def aim_off(incoming_rel, wanted, read: float = 1.0) -> np.ndarray:
    """The kick he gives so that the ball leaves as `wanted`, by his estimate
    of the pull (read x REDIRECT_CARRY; mind: aim_off). read 1: the true pull,
    and redirect() then gives `wanted` wherever its floor allows."""
    from ..constants import REDIRECT_CARRY

    w = np.asarray(wanted, float)
    if incoming_rel is None:
        return w.copy()
    u = np.asarray(incoming_rel, float)[:2]
    carry = REDIRECT_CARRY * read
    k = w.copy()
    for _ in range(6):
        nk = float(np.hypot(k[0], k[1]))
        if nk < 1e-9:
            return w.copy()
        n = k / nk
        k = w - carry * (u - float(u @ n) * n)
    return k


def redirect_floor(incoming_rel, way, rebound: float | None = None) -> float:
    """The slowest the ball can leave along `way` off a first-time strike
    (`rebound`: as redirect)."""
    from ..constants import STRIKE_REBOUND

    if rebound is None:
        rebound = STRIKE_REBOUND
    if incoming_rel is None:
        return 0.0
    w = np.asarray(way, float)
    nw = float(np.hypot(w[0], w[1]))
    if nw < 1e-9:
        return 0.0
    un = float(np.asarray(incoming_rel, float)[:2] @ (w / nw))
    return rebound * -un if un < 0.0 else un


# Ticks a header's reach is followed for (head_reach): 5 s, past any header's roll.
HEAD_REACH_TICKS = 150


def head_reach(pace: float, height: float, friction: float) -> float:
    """How far a ball headed flat at `pace` from `height` goes before it stops:
    it falls, bounces and then rolls (ball_flight.trajectory)."""
    from ..ball_flight import trajectory

    pts, _ = trajectory(np.zeros(2), np.array([pace, 0.0]), height, 0.0, friction, HEAD_REACH_TICKS)
    return float(pts[-1, 0])


def graded(state) -> bool:
    """The graded touch is on (GameState.aerial; constants.TOUCH_NO_CONTROL_SPEED)."""
    return bool(getattr(state, "aerial", False))


def graded_fraction(speed: float, player, in_air: bool) -> float:
    """How far a ball at `speed` (relative, m/tick) is from his easy speed to TOUCH_NO_CONTROL_SPEED, 0..1;
    off the chest or thigh / AERIAL_CONTROL_FACTOR."""
    from ..constants import TOUCH_NO_CONTROL_SPEED

    easy = easy_speed(player)
    f = min(1.0, max(0.0, (float(speed) - easy) / max(TOUCH_NO_CONTROL_SPEED - easy, 1e-9)))
    return min(1.0, f / AERIAL_CONTROL_FACTOR) if in_air else f


def graded_share(speed: float, player, in_air: bool) -> float:
    """The share of the pace he cannot cushion under the graded touch: f^2 (graded_fraction on the ground; in the
    air the ground's f^2 / AERIAL_CONTROL_FACTOR), at most 1."""
    from ..constants import TOUCH_NO_CONTROL_SPEED

    easy = easy_speed(player)
    f = min(1.0, max(0.0, (float(speed) - easy) / max(TOUCH_NO_CONTROL_SPEED - easy, 1e-9)))
    e = f * f
    return min(1.0, e / AERIAL_CONTROL_FACTOR) if in_air else e


def graded_aim_sd(speed: float, player, in_air: bool) -> float:
    """His aim error (rad sd) on a touch of a ball at `speed` under the graded touch."""
    from ..constants import TOUCH_AIM_ERROR, TOUCH_AIM_ERROR_MAX

    return TOUCH_AIM_ERROR + (TOUCH_AIM_ERROR_MAX - TOUCH_AIM_ERROR) * graded_fraction(speed, player, in_air)


def turn_back_cap(incoming_rel, way) -> float:
    """The most of its pace a ball sent along `way` keeps when it came as `incoming_rel`: all of it sent on or
    across, down to BLOCK_RESTITUTION turned straight back (linear in the cosine)."""
    from ..constants import BLOCK_RESTITUTION

    if incoming_rel is None or way is None:
        return 1.0
    a, b = np.asarray(incoming_rel, float)[:2], np.asarray(way, float)[:2]
    na, nb = float(np.hypot(a[0], a[1])), float(np.hypot(b[0], b[1]))
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    cos = float(a[0] * b[0] + a[1] * b[1]) / (na * nb)
    return 1.0 if cos >= 0.0 else 1.0 + (1.0 - BLOCK_RESTITUTION) * cos


def strike_floor(player, kick, graded_on: bool) -> float:
    """Under the graded touch the least angle error (rad sd) of a first-time strike along `kick` off his pending
    ball: the touch's aim error at its pace x min(1, 1 - cos) of the turn -- a ball played on as it comes stays as
    precise as before, one turned across him or back is no more precise than the touch. 0 for a header."""
    if not graded_on or kick is None or player.first_touch_speed <= 0.0 or player.first_touch_height > CONTROL_HEIGHT:
        return 0.0
    u = incoming_relative(player)
    if u is None:
        return 0.0
    b = np.asarray(kick, float)[:2]
    na, nb = float(np.hypot(u[0], u[1])), float(np.hypot(b[0], b[1]))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    cos = float(u[0] * b[0] + u[1] * b[1]) / (na * nb)
    w = min(1.0, 1.0 - cos)
    return graded_aim_sd(player.first_touch_speed, player, player.first_touch_height > 0.0) * w


def heads_it(player, state) -> bool:
    """His pending ball is a header under the aerial physics (GameState.aerial)."""
    return bool(getattr(state, "aerial", False)) and player.first_touch_height > CONTROL_HEIGHT


def chest_high(player, state) -> bool:
    """His pending ball is above the waist and below a header (GameState.aerial):
    it can only be brought down, not struck first time."""
    from ..constants import VOLLEY_HEIGHT

    return (bool(getattr(state, "aerial", False))
            and VOLLEY_HEIGHT < player.first_touch_height <= CONTROL_HEIGHT)


def planned_header_pace(incoming, runner_velocity, way) -> float:
    """header_pace for a ball he has not got yet: arriving at velocity
    `incoming` while he runs at `runner_velocity`, headed along `way`."""
    from ..constants import HEAD_DRIVE, HEAD_MIN_PACE, HEAD_REBOUND

    w = np.asarray(way, float)[:2]
    nw = float(np.hypot(w[0], w[1]))
    if nw < 1e-9:
        return HEAD_DRIVE
    n = w / nw
    vr = np.asarray(runner_velocity, float)[:2]
    run = float(vr @ n)
    un = float((np.asarray(incoming, float)[:2] - vr) @ n)
    off = HEAD_DRIVE + HEAD_REBOUND * -un if un < 0.0 else max(HEAD_DRIVE, un)
    return max(HEAD_MIN_PACE, off + run)


def header_pace(player, way) -> float:
    """The hardest a header goes along `way` (constants HEAD_*). Off his head:
    HEAD_DRIVE plus HEAD_REBOUND of the pace coming at it along that line, or
    the ball's own pace along it when it already goes that way (a glance) --
    plus his own run along the line, since the head moves with him."""
    from ..constants import HEAD_DRIVE, HEAD_MIN_PACE, HEAD_REBOUND

    w = np.asarray(way, float)[:2]
    nw = float(np.hypot(w[0], w[1]))
    if nw < 1e-9:
        return HEAD_DRIVE
    n = w / nw
    run = float(np.asarray(player.velocity, float)[:2] @ n)
    u = incoming_relative(player)
    if u is None:
        off = HEAD_DRIVE
    else:
        un = float(u @ n)
        off = HEAD_DRIVE + HEAD_REBOUND * -un if un < 0.0 else max(HEAD_DRIVE, un)
    return max(HEAD_MIN_PACE, off + run)
