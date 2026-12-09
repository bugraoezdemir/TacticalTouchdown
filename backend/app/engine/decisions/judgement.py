"""How accurately a player judges his options: the intelligence dial (WP8 task 8.1).

The user, 2026-11-12: one intelligence attribute says how well a player takes
decisions; today's engine plays at the database default, 50 (decision D-20).
Below INTEL_REFERENCE a player misjudges each option he weighs: he sees its
chance of coming off (P) and its worth (V) through noise, and picks the best
as he sees it. At and above INTEL_REFERENCE he judges as the engine does (the
levels above it are to come from the learned correction, task 8.5).

The misjudgement:
  P seen = sigmoid(logit P + sigma_P x z1)      (a chance stays in 0..1)
  V seen = V x exp(sigma_V x z2 - sigma_V^2 / 2)  (on average V itself)
  sigma_* = INTEL_SIGMA_*_AT_0 x (INTEL_REFERENCE - I) / INTEL_REFERENCE

z1, z2 are standard normal numbers drawn from the option itself -- the player,
its kind, its receiver, its target to INTEL_CELL_M, in the air or not -- and the
moment to INTEL_WINDOW_TICKS: he misreads an option the same way for a while,
not afresh every tick (that would make him dither between options), and the
same option twice in one decision is misread alike. No draw touches the
match's random numbers, so a side at 50 or above plays tick for tick as before.

Not yet: off-ball decisions (runs, pressing, marking), the keeper's
distribution and clearing headers judge as the engine does.
"""
from __future__ import annotations

import math

from ..constants import (
    INTEL_CELL_M,
    INTEL_REFERENCE,
    INTEL_SIGMA_P_AT_0,
    INTEL_SIGMA_V_AT_0,
    INTEL_WINDOW_TICKS,
)

_MASK = (1 << 64) - 1
_KINDS = {"pass": 1, "dribble": 2, "shot": 3, "hold": 4}

# The tick of the decision being taken (on_ball.on_ball_decision sets it).
NOW = {"tick": 0}


def _mix(x: int) -> int:
    """splitmix64: a well-spread 64-bit number from any integer."""
    x = (x + 0x9E3779B97F4A7C15) & _MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK
    return x ^ (x >> 31)


def _normals(key: tuple) -> tuple[float, float]:
    h = 0
    for k in key:
        h = _mix(h ^ (int(k) & _MASK))
    a = _mix(h)
    b = _mix(a)
    u1 = ((a >> 11) + 0.5) / float(1 << 53)
    u2 = ((b >> 11) + 0.5) / float(1 << 53)
    r = math.sqrt(-2.0 * math.log(u1))
    return r * math.cos(2.0 * math.pi * u2), r * math.sin(2.0 * math.pi * u2)


def sigmas(intelligence: float) -> tuple[float, float]:
    """(sigma_P, sigma_V) for a player of this intelligence; (0, 0) at or above
    INTEL_REFERENCE."""
    gap = max(0.0, INTEL_REFERENCE - float(intelligence)) / INTEL_REFERENCE
    return INTEL_SIGMA_P_AT_0 * gap, INTEL_SIGMA_V_AT_0 * gap


def seen(cand, player) -> tuple[float, float]:
    """(P, V) of `cand` as `player` judges them."""
    sp, sv = sigmas(player.intelligence)
    p, v = cand.p, cand.v
    if sp <= 0.0 and sv <= 0.0:
        return p, v
    key = (player.player_id, _KINDS.get(cand.kind, 0),
           -1 if cand.recipient_id is None else cand.recipient_id,
           math.floor(float(cand.target[0]) / INTEL_CELL_M), math.floor(float(cand.target[1]) / INTEL_CELL_M),
           1 if cand.vz > 0.0 else 0, 1 if cand.is_cross else 0,
           NOW["tick"] // INTEL_WINDOW_TICKS)
    z1, z2 = _normals(key)
    if 0.0 < p < 1.0:
        z = math.log(p / (1.0 - p)) + sp * z1
        p = 1.0 / (1.0 + math.exp(-z)) if z > -700.0 else 0.0
    v = v * math.exp(sv * z2 - 0.5 * sv * sv)
    return p, v
