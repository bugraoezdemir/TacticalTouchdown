"""
Player inertia: one law for how a player's velocity can change, and the exact
answer it gives to "how soon can he get there".

The law. Each tick a player's velocity closes a fixed share K of the gap to
the velocity he WANTS (direction and pace, at most his top speed):

    v <- v + K * (desired - v),      K = 1 - exp(-1 / PLAYER_TAU)
    pos <- pos + v

so his velocity relaxes toward what he wants with time constant PLAYER_TAU.
Speeding up, braking and turning are all the same thing -- closing a gap in
velocity -- so each costs time in proportion to how big a change it is: a
strong first step that fades near top speed, a reversal that has to stop him
first, and a defender who must pay the same price to follow a cut.

The prediction. Wanting a constant velocity w for n ticks takes him to

    pos + v0 * S(n) + w * (n - S(n)),      S(n) = r * (1 - r^n) / K,  r = 1 - K

i.e. his momentum carries him to the centre pos + v0 * S(n), and from there he
can reach anything within top * (n - S(n)) by choosing w. So the earliest he
can be within `reach` of a point q is the first n with

    |q - pos - v0 * S(n)| <= top * (n - S(n)) + reach

which reach_ticks solves. It is exact for the movement in game_loop when the
player runs flat out at a constant aim -- and pursuit_velocity is that aim --
so what the decisions assume and what players do cannot drift apart.

Pure functions on numbers; game_loop owns when they are applied.
"""
from __future__ import annotations

import bisect
import math
import os

import numpy as np

from .constants import (
    ARRIVE_TAUS, BRAKE_TAU, CORNER_MIN_SHARE, FACE_BACK_SHARE, FACE_FREE_RAD, FACE_RUN_SHARE,
    FACE_TURN_MIN_SHARE, FACE_TURN_PER_S, GRIP_TOP_PER_S, KICK_CONE_RAD, PLAYER_TAU,
    TICK_RATE,
)

_EPS = 1e-9

# The A/B switch. Lives here, not in game_loop, so the decision modules can
# ask it without importing the loop. Off: movement is the old instant
# velocity and every reach estimate keeps its old formula. On: both follow the
# law above -- they must switch TOGETHER, or decisions plan for movement the
# players cannot make.
INERTIA = os.environ.get("FB_INERTIA", "0") != "0"
# Grip (needs INERTIA): turning and braking are limited by how hard a player
# can push against the ground, so a cut or a stop at a sprint costs far more
# than at a jog. Off: the plain law above.
GRIP = INERTIA and os.environ.get("FB_GRIP", "0") != "0"
# Facing (needs INERTIA): a player faces a way of his own, runs at full pace
# only around it and kicks only within KICK_CONE_RAD of it; turning it takes
# time (constants: FACE_*). Off: he faces nowhere and plays any way at once.
FACING = INERTIA and os.environ.get("FB_FACING", "1") != "0"
# How his turn rate falls with speed (FB_TURN_LAW). "inverse" (default): like
# the run itself under grip, the turn a body can make is limited by its
# momentum, so the rate goes as 1 / speed -- FACE_TURN_MIN_SHARE of the
# standing rate at top speed, twice that at half pace, the full standing rate
# from FACE_TURN_MIN_SHARE of top down. Slowing down is how a man turns
# sharply. "linear": the old straight line from standing to top.
TURN_LAW = os.environ.get("FB_TURN_LAW", "inverse")
# A pass or a shot inside his cone is struck in stride (FB_KICK_RUN): he runs
# on through the kick and keeps facing his run -- the hip turn. Off: he
# stands for the tick he strikes and turns his body toward the kick.
KICK_RUN = FACING and os.environ.get("FB_KICK_RUN", "1") != "0"
# Brake and turn (FB_TURN_BRAKE, with the inverse law): turning with the ball
# to play it, he brakes to FACE_TURN_MIN_SHARE of his top -- the speed from
# which he turns at his full rate; slower buys nothing -- and the ticks a turn
# costs come from a table simulated with this very movement (turn_ticks), not
# from his rate at the speed he has now.
TURN_BRAKE = FACING and TURN_LAW != "linear" and os.environ.get("FB_TURN_BRAKE", "1") != "0"
# Kicks game_loop refused because they were outside the cone (should stay 0).
CONE_REFUSALS = 0
# Bodies (needs INERTIA): players are discs that cannot overlap, and a body in
# the way stops a reach for a low ball (physics.resolve_bodies, _reach_blocked).
BODIES = INERTIA and os.environ.get("FB_BODIES", "1") != "0"
# Contacts physics resolved (pairs pushed apart), for measurement.
BODY_CONTACTS = 0
# Gather: a ball taken is brought to his feet over a few ticks, and a carrier
# turning or trapping it keeps moving (game_loop, physics; constants BALL_GATHER_*).
GATHER = INERTIA and os.environ.get("FB_GATHER", "1") != "0"
# Facing in the plan (needs FACING and GRIP): the reach table is run with his
# facing as the game moves it -- full pace only around it, turned at
# turn_rate -- so every race knows a sharp turn costs time. Off: the table
# knows grip only and a turn looks as cheap as before facing.
FACE_PLAN = FACING and os.environ.get("FB_FACE_PLAN", "1") != "0"
# Physical foresight, hard-coded (workplan 8.5; the user, 2026-11-13: "we can
# add foresight already to the current engine"). Every race a decision prices
# runs with each man's facing as well as his momentum and grip: the lanes of
# passes and shots, the room and contest of a dribble, the races of runs into
# space, a defender's cover. Before it only some races knew the facing (the
# receiver's, the through ball's, the chasers'), so a defender who faced the
# wrong way counted as if he faced the ball. FORESIGHT_TEAMS: None = both
# sides; a set of team ids = only their decisions (head-to-head runs).
# DECIDER: the side deciding now (set by on_ball/off_ball_decision).
FORESIGHT = FACE_PLAN and GRIP and os.environ.get("FB_FORESIGHT", "1") != "0"
FORESIGHT_TEAMS = None
DECIDER = None

_R = math.exp(-1.0 / PLAYER_TAU)     # share of a velocity gap left after a tick
_K = 1.0 - _R                        # share closed per tick
_S_INF = _R / _K                     # S(n) as n -> infinity
# Under grip, braking and turning close their part of the gap at BRAKE_TAU.
_KB_OVER_K = (1.0 - math.exp(-1.0 / BRAKE_TAU)) / _K


def _unit(x: float, y: float) -> tuple[float, float] | None:
    n = math.hypot(x, y)
    return (x / n, y / n) if n > _EPS else None


def angle_off(facing: np.ndarray, direction: np.ndarray) -> float:
    """The angle (0..pi) between where he faces and `direction`."""
    f = _unit(float(facing[0]), float(facing[1]))
    d = _unit(float(direction[0]), float(direction[1]))
    if f is None or d is None:
        return 0.0
    return math.acos(max(-1.0, min(1.0, f[0] * d[0] + f[1] * d[1])))


def turn_rate(speed: float, top: float) -> float:
    """How far he can turn his facing in one tick (rad): FACE_TURN_PER_S
    standing, falling to FACE_TURN_MIN_SHARE of it at his top speed."""
    share = min(1.0, speed / top) if top > _EPS else 0.0
    return FACE_TURN_PER_S / TICK_RATE * turn_share(share)


def turn_share(share):
    """His turn rate as a share of the standing rate, at `share` of his top
    speed (a float or an array); see TURN_LAW."""
    if TURN_LAW == "linear":
        return 1.0 - (1.0 - FACE_TURN_MIN_SHARE) * np.minimum(share, 1.0)
    return np.minimum(1.0, FACE_TURN_MIN_SHARE / np.maximum(np.minimum(share, 1.0), _EPS))


def turn_toward(facing: np.ndarray, look: np.ndarray, rate: float) -> np.ndarray:
    """His facing turned toward `look` by at most `rate` rad (a unit vector)."""
    f = _unit(float(facing[0]), float(facing[1]))
    d = _unit(float(look[0]), float(look[1]))
    if d is None:
        return facing if f is None else np.array(f)
    if f is None:
        return np.array(d)
    cross = f[0] * d[1] - f[1] * d[0]
    gap = math.acos(max(-1.0, min(1.0, f[0] * d[0] + f[1] * d[1])))
    if gap <= rate:
        return np.array(d)
    a = rate if cross >= 0.0 else -rate
    c, s = math.cos(a), math.sin(a)
    return np.array([c * f[0] - s * f[1], s * f[0] + c * f[1]])


def facing_share(facing: np.ndarray | None, direction: np.ndarray) -> float:
    """The share of his top he can run at toward `direction`: 1 within
    FACE_FREE_RAD of his facing, falling linearly to FACE_BACK_SHARE straight
    behind him."""
    if facing is None:
        return 1.0
    off = angle_off(facing, direction)
    if off <= FACE_FREE_RAD:
        return 1.0
    return 1.0 - (1.0 - FACE_BACK_SHARE) * (off - FACE_FREE_RAD) / (math.pi - FACE_FREE_RAD)


def facing_cap(desired: np.ndarray, facing: np.ndarray | None, top: float) -> np.ndarray:
    """`desired` held to the pace his facing lets him run that way."""
    n = math.hypot(float(desired[0]), float(desired[1]))
    if n < _EPS:
        return desired
    cap = top * facing_share(facing, desired)
    return desired * (cap / n) if n > cap else desired


def kick_turn_ticks(facing: np.ndarray | None, direction: np.ndarray, speed: float,
                    top: float) -> float:
    """Ticks he needs to turn before he can kick toward `direction`: 0 inside
    his cone, else (TURN_BRAKE) the braked turn from turn_ticks, or the rest
    of the angle at his turn rate now."""
    if not FACING or facing is None:
        return 0.0
    rest = angle_off(facing, direction) - KICK_CONE_RAD
    if rest <= 1e-6:
        return 0.0
    if TURN_BRAKE:
        return float(turn_ticks(speed / top if top > _EPS else 0.0, rest))
    return math.ceil(rest / turn_rate(speed, top))


def turn_brake_desired(facing: np.ndarray, velocity: np.ndarray, top: float) -> np.ndarray:
    """The run while he turns with the ball (TURN_BRAKE): along his facing at
    his pace, braked to FACE_TURN_MIN_SHARE of his top."""
    return facing * min(math.hypot(float(velocity[0]), float(velocity[1])), FACE_TURN_MIN_SHARE * top)


_TT_S = np.linspace(0.0, 1.0, 21)                      # speed share
_TT_A = np.radians(np.arange(0.0, 182.5, 2.5))         # rest of the angle beyond the cone
_turn_table = None


def turn_ticks(share, rest):
    """Ticks for a braked turn (turn_brake_desired + turn_rate, as the game
    moves him) through `rest` rad beyond his cone, from `share` of his top
    speed; interpolated in a table built once (scale-free: shares of top)."""
    global _turn_table
    if _turn_table is None:
        _turn_table = _build_turn_table()
    i = min(max(float(share), 0.0), 1.0) / (_TT_S[1] - _TT_S[0])
    j = min(max(float(rest), 0.0), float(_TT_A[-1])) / (_TT_A[1] - _TT_A[0])
    i0, j0 = min(int(i), _TT_S.size - 2), min(int(j), _TT_A.size - 2)
    fi, fj = i - i0, j - j0
    t = _turn_table
    return ((1 - fi) * ((1 - fj) * t[i0, j0] + fj * t[i0, j0 + 1])
            + fi * ((1 - fj) * t[i0 + 1, j0] + fj * t[i0 + 1, j0 + 1]))


def _build_turn_table() -> np.ndarray:
    out = np.zeros((_TT_S.size, _TT_A.size))
    for i, s0 in enumerate(_TT_S):
        for j, rest in enumerate(_TT_A):
            if rest <= 0.0:
                continue
            v = np.array([float(s0), 0.0])
            f = np.array([1.0, 0.0])
            gap = float(rest)
            n = 0
            while gap > 1e-6 and n < 120:
                v = step_velocity(v, turn_brake_desired(f, v, 1.0), 1.0)
                rate = turn_rate(math.hypot(float(v[0]), float(v[1])), 1.0)
                c, s_ = math.cos(min(rate, gap)), math.sin(min(rate, gap))
                f = np.array([c * f[0] - s_ * f[1], s_ * f[0] + c * f[1]])
                fn = math.hypot(float(f[0]), float(f[1]))
                f = f / fn
                gap -= rate
                n += 1
            out[i, j] = n - 1 + (gap + rate) / rate if n else 0.0
    return out


def drift(n):
    """S(n): how many ticks' worth of his current velocity his momentum still
    carries him over the next n ticks (n may be fractional or an array)."""
    return _R * (1.0 - np.exp(-np.asarray(n, dtype=float) / PLAYER_TAU)) / _K


def _drift(n: float) -> float:
    return _R * (1.0 - math.exp(-n / PLAYER_TAU)) / _K


def step_velocity(velocity: np.ndarray, desired: np.ndarray, top_speed: float) -> np.ndarray:
    """One tick of `velocity` relaxing toward `desired` (capped at top speed),
    and under GRIP with the turning and braking part of the change held to
    what his grip allows."""
    n = math.hypot(float(desired[0]), float(desired[1]))
    if n > top_speed > 0.0:
        desired = desired * (top_speed / n)
    dv = (desired - velocity) * _K
    if not GRIP:
        return velocity + dv
    return velocity + _grip_limited(velocity, dv, top_speed)


def step_velocity_rows(velocity: np.ndarray, desired: np.ndarray, top_speed: float) -> np.ndarray:
    """step_velocity over rows of (N, 2) arrays (desired already within top)."""
    dv = (desired - velocity) * _K
    if not GRIP:
        return velocity + dv
    return velocity + _grip_limited_arrays(velocity, dv, top_speed)


def _grip(top: float):
    """The most his grip can brake or turn him by in one tick (m/tick)."""
    return top * GRIP_TOP_PER_S / TICK_RATE


def _grip_limited(velocity: np.ndarray, dv: np.ndarray, top: float) -> np.ndarray:
    """`dv` (the plain law's change) with its braking and sideways part made
    quicker -- time constant BRAKE_TAU -- and then held within his grip.
    Pushing on in the direction he runs stays the plain law, which matches
    real sprint starts."""
    vx, vy = float(velocity[0]), float(velocity[1])
    speed = math.hypot(vx, vy)
    if speed < _EPS:
        return dv
    ux, uy = vx / speed, vy / speed
    dx, dy = float(dv[0]), float(dv[1])
    par = dx * ux + dy * uy
    px, py = (dx - par * ux) * _KB_OVER_K, (dy - par * uy) * _KB_OVER_K   # sideways
    brake = min(par, 0.0) * _KB_OVER_K
    push = max(par, 0.0)                         # unlimited
    c = math.sqrt(brake * brake + px * px + py * py)
    limit = _grip(top)
    if c > limit:
        f = limit / c
        brake, px, py = brake * f, px * f, py * f
    along = push + brake
    return np.array([along * ux + px, along * uy + py])


def _grip_limited_arrays(v: np.ndarray, dv: np.ndarray, top: float) -> np.ndarray:
    """_grip_limited over rows of (N, 2) arrays, for the table below."""
    speed = np.hypot(v[:, 0], v[:, 1])
    safe = np.where(speed > _EPS, speed, 1.0)
    u = v / safe[:, None]
    par = (dv * u).sum(axis=1)
    perp = (dv - par[:, None] * u) * _KB_OVER_K
    brake = np.minimum(par, 0.0) * _KB_OVER_K
    push = np.maximum(par, 0.0)
    c = np.sqrt(brake * brake + (perp * perp).sum(axis=1))
    limit = _grip(top)
    f = np.where(c > limit, limit / np.where(c > _EPS, c, 1.0), 1.0)
    out = (push + brake * f)[:, None] * u + perp * f[:, None]
    return np.where((speed > _EPS)[:, None], out, dv)


def desired_velocity(
    pos: np.ndarray,
    target: np.ndarray,
    cap: float,
    arrive: bool = True,
    target_velocity: np.ndarray | None = None,
    arrive_taus: float = ARRIVE_TAUS,
) -> np.ndarray:
    """Head for `target` at up to `cap`; if `arrive`, settle ON it.

    Arriving aims at gap / (arrive_taus x tau): it eases off as the gap
    closes, damped enough at the default that he stops on the spot instead of
    circling it; a presser uses a smaller value and brakes later.
    `target_velocity` is how the target itself is moving -- a marker's spot
    moves with his man -- so he matches that and only arrives on what is left.
    """
    offset = target - pos
    dist = math.hypot(float(offset[0]), float(offset[1]))
    base = np.zeros(2) if target_velocity is None else target_velocity
    if dist < _EPS:
        out = base.copy()
    else:
        speed = min(cap, dist / (arrive_taus * PLAYER_TAU)) if arrive else cap
        out = base + offset / dist * speed
    n = math.hypot(float(out[0]), float(out[1]))
    return out / n * cap if n > cap else out


def pursuit_velocity(
    pos: np.ndarray, vel: np.ndarray, target: np.ndarray, cap: float,
    reach: float = 0.0,
) -> np.ndarray:
    """Flat out for `target`, aimed so as to get there SOONEST: allow for where
    his momentum is already carrying him (the constant aim reach_ticks
    assumes). Aiming straight at the target from a sideways run instead
    curves him round and arrives late -- the gap between what a pass was
    planned on and what the receiver did. `reach`: he only has to get within
    it (it sets how hard he must corner under grip)."""
    n = float(_reach_ticks_linear(pos, vel, cap, target))
    aim = target - (pos + vel * _drift(n))
    d = math.hypot(float(aim[0]), float(aim[1]))
    if d < _EPS:
        aim = target - pos
        d = math.hypot(float(aim[0]), float(aim[1]))
        if d < _EPS:
            return np.zeros(2)
    if GRIP:
        # (Aiming straight at a point ahead, to spend the grip on turning
        # rather than on the braking this aim asks for, was tried: receivers
        # then came late to 34% of passes instead of 20%.)
        cap = min(cap, corner_speed(float(vel[0]), float(vel[1]),
                                    float(target[0] - pos[0]), float(target[1] - pos[1]),
                                    cap, reach))
    return aim / d * cap


def corner_speed(vx: float, vy: float, ox: float, oy: float, top: float,
                 reach: float = 0.0) -> float:
    """Under grip, the fastest he should run at a point `o` ahead of him and
    off to one side, to come within `reach` of it: the speed at which his
    grip can still bend his run round onto it. With the point `ahead` along
    his run and `side` off it (less his reach), the circle that leaves along
    his run and passes through it has radius (ahead^2 + side^2) / (2 side);
    his grip turns him on a circle of radius speed^2 / grip. Any faster and
    he sails past and has to come back -- so he eases off, the way a player
    slows into a turn. A point he will pass within reach of, or one behind
    him (he has to brake anyway), sets no limit."""
    sp = math.hypot(vx, vy)
    if sp < _EPS:
        return top
    ahead = (vx * ox + vy * oy) / sp
    side = abs(vx * oy - vy * ox) / sp - reach
    if ahead <= 0.0 or side <= 0.0:
        return top
    radius = (ahead * ahead + side * side) / (2.0 * side)
    return min(top, max(CORNER_MIN_SHARE * top, math.sqrt(_grip(top) * radius)))


def _corner_speed_arrays(v: np.ndarray, o: np.ndarray, top: float,
                         reach: np.ndarray) -> np.ndarray:
    """corner_speed over rows of (N, 2) arrays, for the table below."""
    sp = np.hypot(v[:, 0], v[:, 1])
    safe = np.maximum(sp, _EPS)
    ahead = (v * o).sum(axis=1) / safe
    side = np.abs(v[:, 0] * o[:, 1] - v[:, 1] * o[:, 0]) / safe - reach
    radius = (ahead * ahead + side * side) / (2.0 * np.maximum(side, _EPS))
    limit = np.clip(np.sqrt(_grip(top) * radius), CORNER_MIN_SHARE * top, top)
    free = (sp < _EPS) | (ahead <= 0.0) | (side <= 0.0)
    return np.where(free, top, limit)


def reach_distance(top: float, ticks: float, v0: float = 0.0) -> float:
    """How far along a line a player moving at `v0` along it covers in `ticks`,
    flat out: momentum v0 * S(n) plus what his effort adds, top * (n - S(n))."""
    s = _drift(max(0.0, ticks))
    return float(v0 * s + max(top, 0.0) * (ticks - s))


# Where the first-crossing search looks: every tick early on, then wider steps.
_GRID = np.unique(np.concatenate([
    np.arange(0.0, 16.0, 1.0),
    np.round(16.0 * 1.2 ** np.arange(0, 25)),
]))
_GRID = _GRID[_GRID <= 600.0]
_GRID_S = drift(_GRID)
_GRID_L = _GRID.tolist()
_GRID_SL = _GRID_S.tolist()

# The solver in Rust (backend/fb_core): the same arithmetic as the Python below,
# which stays as the reference and the fallback. FB_RUST unset: used if built;
# 1: required; 0: off.
_rust = None
if os.environ.get("FB_RUST", "") != "0":
    try:
        # By name: run from backend/, an unbuilt backend/fb_core folder still
        # imports (as an empty namespace package), and must count as not built.
        from fb_core import Reach
    except ImportError:
        if os.environ.get("FB_RUST") == "1":
            raise
    else:
        _rust = Reach(_R, _K, float(PLAYER_TAU), _GRID_L, _GRID_SL)
        from .constants import BLOCK_RADIUS, rust_constants
        _consts = rust_constants()
        _consts["FOOT_BLOCK_RADIUS"] = BLOCK_RADIUS if FACING else 0.0   # interception._on_foot
        _rust.set_constants(_consts)
# Halvings of the bracket: within 1/256 tick early on, ~0.1 tick at 100 ticks.
# (An Illinois secant search was tried in their place, 2026-10-27: three steps
# matched this to 1e-5 tick but cost the same -- each step's np.where calls on
# small arrays outweigh the arithmetic -- so this stays.)
_BISECT = 8


def _reach_ticks_linear(
    pos: np.ndarray,
    vel: np.ndarray,
    top: np.ndarray | float,
    point: np.ndarray,
    reach: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Ticks until a player at `pos` moving at `vel` can be within `reach` of
    `point`, flat out at up to `top`. Exact under the law above.

    The FIRST such moment: a player running through the point counts as
    reaching it, even if he would be carried past it. Broadcasts over any
    leading shape -- callers pass (M, 1, 2) points against (1, N, 2) players
    for an (M, N) table.
    """
    if (
        np.ndim(point) == 1 and np.ndim(pos) == 1 and np.ndim(vel) == 1
        and np.ndim(top) == 0 and np.ndim(reach) == 0
    ):
        return np.float64(_reach_ticks_scalar_linear(
            float(pos[0]), float(pos[1]), float(vel[0]), float(vel[1]),
            float(top), float(point[0]), float(point[1]), float(reach),
        ))
    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)
    point = np.asarray(point, dtype=float)
    if _rust is not None:
        return _rust.many(pos, vel, np.asarray(top, dtype=float), point,
                          np.asarray(reach, dtype=float), False)
    off = point - pos
    shape = np.broadcast_shapes(off.shape[:-1], vel.shape[:-1], np.shape(top), np.shape(reach))
    off = np.broadcast_to(off, shape + (2,))
    vel = np.broadcast_to(vel, shape + (2,))
    top = np.maximum(np.broadcast_to(np.asarray(top, dtype=float), shape), _EPS)
    reach = np.broadcast_to(np.asarray(reach, dtype=float), shape)

    # How far the point is still out of reach after n ticks (<= 0: reached),
    # first on the whole grid -- an extra last axis -- then per element.
    gx = off[..., 0, None] - vel[..., 0, None] * _GRID_S
    gy = off[..., 1, None] - vel[..., 1, None] * _GRID_S
    ok = np.hypot(gx, gy) - top[..., None] * (_GRID - _GRID_S) - reach[..., None] <= 0.0
    found = ok.any(axis=-1)
    first = np.argmax(ok, axis=-1)
    hi = _GRID[first]
    lo = _GRID[np.maximum(first - 1, 0)]
    def gap(n):
        s = drift(n)
        return (np.hypot(off[..., 0] - vel[..., 0] * s, off[..., 1] - vel[..., 1] * s)
                - top * (n - s) - reach)

    for _ in range(_BISECT):
        mid = 0.5 * (lo + hi)
        inside = gap(mid) <= 0.0
        hi = np.where(inside, mid, hi)
        lo = np.where(inside, lo, mid)
    # Then one straight-line step between the bracket ends, which the smooth
    # gap makes all but exact.
    g_lo, g_hi = gap(lo), gap(hi)
    span = g_lo - g_hi
    root = np.where(span > _EPS, lo + (hi - lo) * g_lo / np.where(span > _EPS, span, 1.0), hi)
    out = np.where(first == 0, 0.0, np.clip(root, lo, hi))
    # Beyond the grid his momentum is spent: solve the straight-line remainder.
    centre = np.hypot(off[..., 0] - vel[..., 0] * _S_INF, off[..., 1] - vel[..., 1] * _S_INF)
    late = _S_INF + np.maximum(0.0, centre - reach) / top
    return np.where(found, out, np.maximum(late, _GRID[-1]))


def _reach_ticks_scalar_linear(
    px: float, py: float, vx: float, vy: float,
    top: float, qx: float, qy: float, reach: float,
) -> float:
    """reach_ticks for one player and one point, in plain floats (the hot
    case -- numpy's per-call overhead dominated it). Pinned equal to the array
    version in tests/test_kinematics.py."""
    if _rust is not None:
        return _rust.linear(px, py, vx, vy, top, qx, qy, reach)
    top = max(top, _EPS)
    ox, oy = qx - px, qy - py
    if math.hypot(ox, oy) <= reach:
        return 0.0
    def gap(n: float) -> float:
        s = _drift(n)
        return math.hypot(ox - vx * s, oy - vy * s) - top * (n - s) - reach

    prev = 0.0
    for n, s in zip(_GRID_L, _GRID_SL):
        if math.hypot(ox - vx * s, oy - vy * s) - top * (n - s) - reach <= 0.0:
            lo, hi = prev, n
            for _ in range(_BISECT):
                mid = 0.5 * (lo + hi)
                if gap(mid) <= 0.0:
                    hi = mid
                else:
                    lo = mid
            g_lo, g_hi = gap(lo), gap(hi)
            span = g_lo - g_hi
            root = lo + (hi - lo) * g_lo / span if span > _EPS else hi
            return min(max(root, lo), hi)
        prev = n
    centre = math.hypot(ox - vx * _S_INF, oy - vy * _S_INF)
    return max(_S_INF + max(0.0, centre - reach) / top, _GRID_L[-1])


# ── Grip: the prediction ─────────────────────────────────────────────────────
# Under grip the law is no longer linear, so "how soon" has no closed form. The
# answer is the plain law's exact one plus what grip costs, and that extra is a
# function of three numbers only once distances are in units of his top speed:
# how fast he is going (share of top), the angle between his run and the
# target, and how far the target is beyond his reach. It is tabulated once by
# running the real controller -- pursuit_velocity, re-aimed every tick, through
# step_velocity -- with and without grip, so the table holds exactly what grip
# changes in the movement the game plays.
_GT_S = np.linspace(0.0, 1.0, 11)
_GT_TH = np.linspace(0.0, math.pi, 13)
_GT_D = np.array([0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512.0])
# Reach in top-ticks: 1 m is ~4 for an outfield player. Without it on its
# own axis a wide reach looked like a pin-point target, which is far harder
# to hit when running past.
_GT_R = np.array([0.5, 1, 2, 3, 4, 5, 6, 8, 12.0])
_GT_MAX_TICKS = 900
_GT_VERSION = 6
_grip_table: np.ndarray | None = None
_grip_flat: list[float] = []      # the same, flat, for the scalar path
_grip_np_flat = np.zeros(0)
# Offsets of a cell's sixteen corners in the flat table.
_GT_CORNERS = (np.arange(2)[:, None, None, None] * (_GT_TH.size * _GT_D.size * _GT_R.size)
               + np.arange(2)[None, :, None, None] * (_GT_D.size * _GT_R.size)
               + np.arange(2)[None, None, :, None] * _GT_R.size
               + np.arange(2)[None, None, None, :])
_GT_DL, _GT_RL = _GT_D.tolist(), _GT_R.tolist()
_GT_S_STEP = float(_GT_S[1] - _GT_S[0])
_GT_TH_STEP = float(_GT_TH[1] - _GT_TH[0])


def _table_runs(grip: bool, facing: bool = False) -> np.ndarray:
    """Ticks for every (speed share, angle, distance, reach) cell, top 1.
    With `facing`, he starts facing the way he runs and the game's facing
    rules apply as he goes: his pace held to facing_share of his top, his
    facing turned toward his run at turn_rate (game_loop's order: cap,
    step, move, turn)."""
    s, th, d, r = np.meshgrid(_GT_S, _GT_TH, _GT_D, _GT_R, indexing="ij")
    s, th, d, r = s.ravel(), th.ravel(), d.ravel(), r.ravel()
    n_runs = s.size
    q = np.stack([np.cos(th), np.sin(th)], axis=1) * (d + r)[:, None]
    pos = np.zeros((n_runs, 2))
    vel = np.stack([s, np.zeros(n_runs)], axis=1)
    face = np.stack([np.ones(n_runs), np.zeros(n_runs)], axis=1)
    gap_prev = d.copy()
    out = np.where(d <= 0.0, 0.0, np.nan)
    live = d > 0.0
    for n in range(1, _GT_MAX_TICKS + 1):
        if not live.any():
            break
        idx = np.nonzero(live)[0]
        p, v, qq, rr = pos[idx], vel[idx], q[idx], r[idx]
        # pursuit_velocity, row by row
        m = _reach_ticks_linear(p, v, 1.0, qq)
        aim = qq - (p + v * drift(m)[:, None])
        norm = np.hypot(aim[:, 0], aim[:, 1])
        direct = qq - p
        bad = norm < _EPS
        aim[bad] = direct[bad]
        norm = np.where(bad, np.hypot(aim[:, 0], aim[:, 1]), norm)
        cap = _corner_speed_arrays(v, direct, 1.0, rr) if grip else np.ones(idx.size)
        desired = aim / np.maximum(norm, _EPS)[:, None] * cap[:, None]
        if facing:
            f = face[idx]
            look = desired.copy()
            ln = np.hypot(look[:, 0], look[:, 1])
            cos = np.clip((f[:, 0] * look[:, 0] + f[:, 1] * look[:, 1]) / np.maximum(ln, _EPS), -1.0, 1.0)
            off = np.arccos(cos)
            share = np.where(off <= FACE_FREE_RAD, 1.0, 1.0 - (1.0 - FACE_BACK_SHARE)
                             * (off - FACE_FREE_RAD) / (math.pi - FACE_FREE_RAD))
            desired = desired * (np.minimum(ln, share) / np.maximum(ln, _EPS))[:, None]
        dv = (desired - v) * _K
        if grip:
            dv = _grip_limited_arrays(v, dv, 1.0)
        v = v + dv
        p = p + v
        vel[idx], pos[idx] = v, p
        if facing:
            # turn_toward, row by row, at turn_rate of his new speed
            rate = FACE_TURN_PER_S / TICK_RATE * turn_share(np.hypot(v[:, 0], v[:, 1]))
            ok = ln > _EPS
            cross = f[:, 0] * look[:, 1] - f[:, 1] * look[:, 0]
            a = np.where(off <= rate, off, rate) * np.where(cross >= 0.0, 1.0, -1.0)
            c, s_ = np.cos(a), np.sin(a)
            nf = np.stack([c * f[:, 0] - s_ * f[:, 1], s_ * f[:, 0] + c * f[:, 1]], axis=1)
            face[idx] = np.where(ok[:, None], nf, f)
        gap = np.hypot(qq[:, 0] - p[:, 0], qq[:, 1] - p[:, 1]) - rr
        hit = gap <= 0.0
        if hit.any():
            g0 = gap_prev[idx][hit]
            frac = g0 / np.maximum(g0 - gap[hit], _EPS)
            out[idx[hit]] = n - 1 + np.clip(frac, 0.0, 1.0)
            live[idx[hit]] = False
        gap_prev[idx] = gap
    out = np.where(np.isnan(out), _GT_MAX_TICKS, out)
    return out.reshape(_GT_S.size, _GT_TH.size, _GT_D.size, _GT_R.size)


def _table_path() -> str:
    import hashlib
    import tempfile
    key = repr((_GT_VERSION, PLAYER_TAU, BRAKE_TAU, GRIP_TOP_PER_S, CORNER_MIN_SHARE,
                (FACE_FREE_RAD, FACE_BACK_SHARE, FACE_TURN_PER_S, FACE_TURN_MIN_SHARE,
                 *((TURN_LAW,) if TURN_LAW != "linear" else ())) if FACE_PLAN else None,
                _GT_S.tolist(), _GT_TH.tolist(), _GT_D.tolist(), _GT_R.tolist()))
    tag = hashlib.sha1(key.encode()).hexdigest()[:12]
    return os.path.join(tempfile.gettempdir(), f"fb_grip_table_{tag}.npy")


def grip_table() -> np.ndarray:
    """Extra ticks grip costs, indexed [speed share, angle, distance, reach].
    Built once (a few seconds) and kept on disk keyed by the constants."""
    global _grip_table, _grip_flat, _grip_np_flat
    if _grip_table is None:
        path = _table_path()
        try:
            _grip_table = np.load(path)
        except (OSError, ValueError):
            _grip_table = _table_runs(True, FACE_PLAN) - _table_runs(False)
            try:
                tmp = f"{path}.{os.getpid()}.npy"
                np.save(tmp, _grip_table)
                os.replace(tmp, path)
            except OSError:
                pass
        _grip_np_flat = _grip_table.ravel()
        _grip_flat = _grip_np_flat.tolist()
        if _rust is not None:
            _rust.set_table(_grip_np_flat.copy(), _GT_S.size, _GT_TH.size, _GT_S_STEP,
                            _GT_TH_STEP, _GT_DL, _GT_RL)
    return _grip_table


def _axis(grid: np.ndarray, x):
    """Lower index and weight for linear interpolation on `grid` (clamped)."""
    f = np.minimum(np.interp(x, grid, np.arange(grid.size, dtype=float)), grid.size - 1.000001)
    i = f.astype(np.intp)
    return i, f - i


def _grip_extra(s, th, d, r):
    """Interpolated table value over arrays of equal shape: the sixteen
    corners of each cell gathered in one go."""
    grip_table()
    s, th, d, r = np.broadcast_arrays(s, th, d, r)
    shape = s.shape
    ns, nt, nd, nr = _GT_S.size, _GT_TH.size, _GT_D.size, _GT_R.size
    x = np.clip(s.ravel() / _GT_S_STEP, 0.0, ns - 1.000001)
    i = x.astype(np.intp); wi = x - i
    y = np.clip(th.ravel() / _GT_TH_STEP, 0.0, nt - 1.000001)
    j = y.astype(np.intp); wj = y - j
    k, wk = _axis(_GT_D, d.ravel())
    m, wm = _axis(_GT_R, r.ravel())
    base = ((i * nt + j) * nd + k) * nr + m
    w = (np.stack([1.0 - wi, wi])[:, None, None, None]
         * np.stack([1.0 - wj, wj])[None, :, None, None]
         * np.stack([1.0 - wk, wk])[None, None, :, None]
         * np.stack([1.0 - wm, wm])[None, None, None, :])
    vals = _grip_np_flat[base + _GT_CORNERS[..., None]]
    return (vals * w).sum(axis=(0, 1, 2, 3)).reshape(shape)


def _cell(grid: list[float], x: float) -> tuple[int, float]:
    """_axis for one value on a short, non-uniform grid."""
    if x <= grid[0]:
        return 0, 0.0
    last = len(grid) - 2
    if x >= grid[-1]:
        return last, 1.0
    i = bisect.bisect_right(grid, x) - 1
    if i > last:
        i = last
    return i, (x - grid[i]) / (grid[i + 1] - grid[i])


def _grip_extra_scalar(s: float, th: float, d: float, r: float) -> float:
    """_grip_extra for one set of floats, in plain Python (the hot case)."""
    if not _grip_flat:
        grip_table()
    t = _grip_flat
    ns, nt, nd, nr = _GT_S.size, _GT_TH.size, _GT_D.size, _GT_R.size
    x = min(max(s / _GT_S_STEP, 0.0), ns - 1.000001)
    i = int(x); wi = x - i
    y = min(max(th / _GT_TH_STEP, 0.0), nt - 1.000001)
    j = int(y); wj = y - j
    k, wk = _cell(_GT_DL, d)
    m, wm = _cell(_GT_RL, r)
    out = 0.0
    for a, wa in ((i, 1.0 - wi), (i + 1, wi)):
        if wa == 0.0:
            continue
        for b, wb in ((j, 1.0 - wj), (j + 1, wj)):
            if wb == 0.0:
                continue
            base = (a * nt + b) * nd
            wab = wa * wb
            for c, wc in ((k, 1.0 - wk), (k + 1, wk)):
                if wc == 0.0:
                    continue
                row = (base + c) * nr
                w = wab * wc
                out += w * ((1.0 - wm) * t[row + m] + wm * t[row + m + 1])
    return out


def _grip_args(px, py, vx, vy, top, qx, qy, reach):
    """(speed share, angle to target, distance beyond reach), top-scaled."""
    top = np.maximum(top, _EPS)
    sp = np.hypot(vx, vy)
    ox, oy = qx - px, qy - py
    dist = np.hypot(ox, oy)
    cos = (vx * ox + vy * oy) / np.maximum(sp * dist, _EPS)
    th = np.where(sp * dist > _EPS, np.arccos(np.clip(cos, -1.0, 1.0)), 0.0)
    return (np.minimum(sp / top, 1.0), th, np.maximum(dist - reach, 0.0) / top,
            reach / top)


def _nd(x) -> int:
    """np.ndim, without its call overhead for the usual arguments (2.7 million calls a match)."""
    t = type(x)
    if t is float or t is int:
        return 0
    if t is np.ndarray or t is np.float64:
        return x.ndim
    return np.ndim(x)


def reach_ticks(
    pos: np.ndarray,
    vel: np.ndarray,
    top: np.ndarray | float,
    point: np.ndarray,
    reach: np.ndarray | float = 0.0,
    facing: np.ndarray | None = None,
) -> np.ndarray:
    """Ticks until a player at `pos` moving at `vel` can be within `reach` of
    `point`, flat out at up to `top` (see _reach_ticks_linear). Under GRIP,
    plus what grip costs him (the table above). With `facing` (FACE_PLAN),
    plus the turn a slow man facing elsewhere must make first (facing_extra)."""
    if facing is None or not (FACE_PLAN and GRIP):
        return _reach_ticks_core(pos, vel, top, point, reach)
    if _rust is not None and hasattr(_rust, "ticks_faced"):
        # The same sum in fb_core: priced in numpy it doubled the cost of a
        # tick (5.5 -> 10.5 ms), most of it one point at a time.
        if not _grip_flat:
            grip_table()
        if (_nd(point) == 1 and _nd(pos) == 1 and _nd(vel) == 1
                and _nd(top) == 0 and _nd(reach) == 0 and _nd(facing) == 1):
            return np.float64(_rust.ticks_faced(
                float(pos[0]), float(pos[1]), float(vel[0]), float(vel[1]), float(top),
                float(point[0]), float(point[1]), float(reach), float(facing[0]), float(facing[1])))
        return _rust.many(np.asarray(pos, dtype=float), np.asarray(vel, dtype=float),
                          np.asarray(top, dtype=float), np.asarray(point, dtype=float),
                          np.asarray(reach, dtype=float), True, np.asarray(facing, dtype=float))
    out = _reach_ticks_core(pos, vel, top, point, reach)
    extra = facing_extra(pos, vel, top, facing, point, reach)
    return np.where(out > 0.0, out + extra, out)


def foresight() -> bool:
    """Whether the side deciding now prices its races with foresight."""
    return FORESIGHT and (FORESIGHT_TEAMS is None or DECIDER in FORESIGHT_TEAMS)


def face_if(player) -> "np.ndarray | None":
    """face_of under foresight, else None."""
    return face_of(player) if foresight() else None


def faces_if(players) -> "np.ndarray | None":
    """faces_of under foresight, else None."""
    if not (foresight() and len(players)):
        return None
    # (projected stand-ins without a facing add nothing)
    return np.array([f if (f := getattr(p, "facing", None)) is not None else (0.0, 0.0) for p in players],
                    dtype=float)


def face_of(player) -> "np.ndarray | None":
    """His facing for reach_ticks, or None when the plan does not use it."""
    return player.facing if FACE_PLAN and GRIP else None


def faces_of(players) -> "np.ndarray | None":
    """face_of for a list, as rows (a missing facing adds nothing)."""
    if not (FACE_PLAN and GRIP):
        return None
    return np.array([p.facing if p.facing is not None else (0.0, 0.0) for p in players], dtype=float)


def facing_extra(pos, vel, top, facing, point, reach):
    """What his facing adds to reach_ticks. The table assumes he faces the
    way he runs (and, standing, the way he goes); a man watching the ball
    may face elsewhere and must turn first. The turn is priced on the
    table's standing row, a standing start facing straight ahead: T(0, angle
    off his facing) less T(0, angle off his run), the part the table already
    holds. None when he faces his run, as he does at FACE_RUN_SHARE and
    above."""
    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)
    facing = np.asarray(facing, dtype=float)
    point = np.asarray(point, dtype=float)
    s, th, d, r = _grip_args(pos[..., 0], pos[..., 1], vel[..., 0], vel[..., 1],
                             np.asarray(top, dtype=float), point[..., 0], point[..., 1],
                             np.asarray(reach, dtype=float))
    ox, oy = point[..., 0] - pos[..., 0], point[..., 1] - pos[..., 1]
    fn = np.hypot(facing[..., 0], facing[..., 1])
    dn = np.hypot(ox, oy)
    cos = (facing[..., 0] * ox + facing[..., 1] * oy) / np.maximum(fn * dn, _EPS)
    thf = np.where(fn * dn > _EPS, np.arccos(np.clip(cos, -1.0, 1.0)), th)
    zero = np.zeros_like(s)
    return np.maximum(_grip_extra(zero, thf, d, r) - _grip_extra(zero, th, d, r), 0.0)


def _reach_ticks_core(
    pos: np.ndarray,
    vel: np.ndarray,
    top: np.ndarray | float,
    point: np.ndarray,
    reach: np.ndarray | float = 0.0,
) -> np.ndarray:
    """reach_ticks without facing."""
    if not GRIP:
        return _reach_ticks_linear(pos, vel, top, point, reach)
    if (
        np.ndim(point) == 1 and np.ndim(pos) == 1 and np.ndim(vel) == 1
        and np.ndim(top) == 0 and np.ndim(reach) == 0
    ):
        return np.float64(_reach_ticks_scalar(
            float(pos[0]), float(pos[1]), float(vel[0]), float(vel[1]),
            float(top), float(point[0]), float(point[1]), float(reach),
        ))
    if _rust is not None:
        if not _grip_flat:
            grip_table()
        return _rust.many(np.asarray(pos, dtype=float), np.asarray(vel, dtype=float),
                          np.asarray(top, dtype=float), np.asarray(point, dtype=float),
                          np.asarray(reach, dtype=float), True)
    base = _reach_ticks_linear(pos, vel, top, point, reach)
    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)
    point = np.asarray(point, dtype=float)
    extra = _grip_extra(*_grip_args(
        pos[..., 0], pos[..., 1], vel[..., 0], vel[..., 1],
        np.asarray(top, dtype=float), point[..., 0], point[..., 1],
        np.asarray(reach, dtype=float)))
    return np.where(base > 0.0, base + extra, base)


def _reach_ticks_scalar(
    px: float, py: float, vx: float, vy: float,
    top: float, qx: float, qy: float, reach: float,
) -> float:
    """reach_ticks for one player and one point, in plain floats."""
    if _rust is not None and GRIP:
        if not _grip_flat:
            grip_table()
        return _rust.ticks(px, py, vx, vy, top, qx, qy, reach)
    base = _reach_ticks_scalar_linear(px, py, vx, vy, top, qx, qy, reach)
    if not GRIP or base <= 0.0:
        return base
    top = max(top, _EPS)
    sp = math.hypot(vx, vy)
    ox, oy = qx - px, qy - py
    dist = math.hypot(ox, oy)
    if sp * dist > _EPS:
        th = math.acos(max(-1.0, min(1.0, (vx * ox + vy * oy) / (sp * dist))))
    else:
        th = 0.0
    return base + _grip_extra_scalar(min(sp / top, 1.0), th, max(dist - reach, 0.0) / top,
                                     reach / top)
