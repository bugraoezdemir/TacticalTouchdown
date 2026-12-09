"""The value map: what the ball is worth where, measured from the game itself.

The user, 2026-11-11 ("yes implement it"): the V of every option the carrier
weighs is put on one scale, expected goals. scratch/vscale.py had shown the old
V was not on one: a forward ground pass in midfield was valued 4x a back pass
while the side scored from either about equally often (real / V 0.12 vs 0.99),
lofted passes in the final third were undervalued 1.8x, crosses 2x.

FOR(x, y): the side on the ball at (x, y) -- x metres from its own goal line,
y metres off the centre line, mirrored -- its expected goals over the next 15 s.
Built by scratch/map_build.py from ~35,000 moments of normal play and the
shots that followed them, each shot counted at its expected-goals value
(distance, angle, in the air) rather than 0 or 1, so the map is dense enough
to measure. AGAINST(x, y): the other side's in the same window.

Read with bilinear interpolation. `map_value` is the attacking side's FOR at
a point; `loss_cost` is what the ball lost at a point is worth to the
opponents -- the same map from their end.

FB_VALUE_MAP=1 turns it on (OFF by default). Head to head, 2026-11-11
(scratch/h2h.py, 48 games, one side on the map, the other not, swapped): the
map side won 4, drew 18, lost 26 (goals 0.15 vs 0.77, xG 0.21 vs 0.61) while
holding the ball 2.3x as long. Cause: the two sides of the ledger were not
measured alike -- a move that comes off was worth the xG of OUR possession
only, a ball lost the opponents' whole possession, and nothing after either
(the ball won back, field position). Midfield passes were barely worth their
risk and a hopeless shot ending in a goal kick looked cheap. The fix to try
next: one two-sided long measure, net xG (ours - theirs) over 60 s, and the
utility as a true expected value (fail + P x (success - fail)).
"""
from __future__ import annotations

import os

import numpy as np

from .constants import GOAL_CENTER_Y, PITCH_LENGTH

VALUE_MAP = os.environ.get("FB_VALUE_MAP", "0") == "1"
# For head-to-head tests: only this side (its team_id) plays on the map;
# "all" (default) both.
VALUE_MAP_TEAM = os.environ.get("FB_VALUE_MAP_TEAM", "all")
# "net" (default): the NET map and every option as an expected value,
# fail + P x (success - fail) (on_ball._net_values). "possession": the first
# try, FOR and a loss cost (lost head to head 4-18-26).
NET_MODE = os.environ.get("FB_VALUE_MAP_MODE", "net") == "net"


def on(team_id: int) -> bool:
    """Does this side value its options on the map?"""
    return VALUE_MAP and (VALUE_MAP_TEAM == "all" or str(team_id) == VALUE_MAP_TEAM)

try:
    from .value_map_data import AGAINST, FOR, GRID_X, GRID_Y, NET, XG
    _FOR = np.asarray(FOR, dtype=float)
    _NET = np.asarray(NET, dtype=float)
    _AGAINST = np.asarray(AGAINST, dtype=float)
    _GX = np.asarray(GRID_X, dtype=float)
    _GY = np.asarray(GRID_Y, dtype=float)
except ImportError:          # not built yet
    VALUE_MAP = False
    _FOR = _AGAINST = _NET = _GX = _GY = None
    XG = None


def _bilinear(table: np.ndarray, x: float, y: float) -> float:
    x = min(max(x, float(_GX[0])), float(_GX[-1]))
    y = min(max(y, float(_GY[0])), float(_GY[-1]))
    i = min(int(np.searchsorted(_GX, x, side="right")) - 1, len(_GX) - 2)
    j = min(int(np.searchsorted(_GY, y, side="right")) - 1, len(_GY) - 2)
    fx = (x - _GX[i]) / (_GX[i + 1] - _GX[i])
    fy = (y - _GY[j]) / (_GY[j + 1] - _GY[j])
    return float((1 - fx) * (1 - fy) * table[i, j] + fx * (1 - fy) * table[i + 1, j]
                 + (1 - fx) * fy * table[i, j + 1] + fx * fy * table[i + 1, j + 1])


def _frame(pos, attacking_goal_x: float) -> tuple[float, float]:
    x = float(pos[0]) if attacking_goal_x >= PITCH_LENGTH / 2.0 else PITCH_LENGTH - float(pos[0])
    return x, abs(float(pos[1]) - GOAL_CENTER_Y)


def map_value(pos, attacking_goal_x: float) -> float:
    """Expected goals over the next 15 s for the side that has the ball at
    `pos` and attacks the goal at `attacking_goal_x`."""
    return _bilinear(_FOR, *_frame(pos, attacking_goal_x))


def map_against(pos, attacking_goal_x: float) -> float:
    """...and the other side's expected goals in the same 15 s."""
    return _bilinear(_AGAINST, *_frame(pos, attacking_goal_x))


def loss_cost(pos, attacking_goal_x: float) -> float:
    """What the ball lost at `pos` is worth to the opponents: their map value
    there, from their end (they attack the other goal)."""
    return map_value(pos, PITCH_LENGTH - attacking_goal_x)


def kind_scale(origin, target, direction: int, air: bool, dribble: bool = False) -> float:
    """VALUE_KIND_SCALE for a move from `origin` to `target`: what a move of
    this kind that comes off is worth, as a share of the map at its target."""
    from .constants import VALUE_KIND_SCALE as K

    if dribble:
        return K["dribble"]
    if air:
        return K["pass_air"]
    fwd = (float(target[0]) - float(origin[0])) * direction
    return K["pass_fwd"] if fwd >= 5.0 else (K["pass_back"] if fwd <= -2.0 else K["pass_side"])


def net_value(pos, attacking_goal_x: float) -> float:
    """The side on the ball at `pos`: its expected goals minus the other
    side's over the next 60 s (the NET map). Negative deep in its own half."""
    return _bilinear(_NET, *_frame(pos, attacking_goal_x))


def net_lost(pos, attacking_goal_x: float) -> float:
    """The ball lost at `pos`: what that is worth to the side that lost it,
    minus the opponents' net value there (they attack the other goal)."""
    return -net_value(pos, PITCH_LENGTH - attacking_goal_x)


def xg(dist: float, angle: float, air: bool) -> float:
    """The map's expected-goals model for one shot (value_map_data.XG)."""
    import math
    z = XG[0] + XG[1] * dist / 10.0 + XG[2] * angle + XG[3] * (1.0 if air else 0.0)
    return 1.0 / (1.0 + math.exp(-z))
