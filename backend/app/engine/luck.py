"""Keyed luck: every random event of a match draws from its own key, not from the next place in one shared stream.

With one shared stream (state.rng), a single different decision shifts the order of all later draws, so every later
kick, touch and deflection on the pitch gets a different random number: the rest of the match is rolled again, even
for players and events the decision has nothing to do with. With keyed luck each draw comes from (the match's seed,
the kind of event, the tick, the player, the how-many-th such draw of his in that tick). Two runs that differ in one
decision keep the same luck everywhere else. The size and form of the randomness are unchanged; only which number
goes to which event (common random numbers, per event).

Switch: FB_KEYED_RNG=1 (off by default: with it off every draw is state.rng as before, so old matches replay exactly).
The match's seed is read from state.rng's own seed, so a replay that reseeds state.rng also gets new keyed luck.
(The user, 2026-11-23: "First fix number 2 since it is easier.")
"""
import os
import zlib

import numpy as np

KEYED = os.environ.get("FB_KEYED_RNG", "0") == "1"
PURPOSES = {
    "touch_take": 1, "shot_lift": 2, "shot_curl": 3, "kick_dir": 4, "loft_range": 5, "trap": 6, "touch_jump": 7,
    "touch_aim_dribble": 8, "touch_aim": 9, "miscontrol": 10, "tiebreak_order": 11, "contest_tie": 12,
    "block_angle": 13, "parry": 14, "untracked_coin": 15, "runner_call": 16,
    # soft choices (soft.py, 2026-11-24)
    "carrier_choice": 17, "spot_choice": 18, "def_choice": 19, "depth_gate": 20, "capture": 21,
}


SCALE = float(os.environ.get("FB_LUCK_SCALE", "1"))
# FB_LUCK_SCALE (test switch, 2026-11-23: "this means it was not #2 but #1 that should be addressed"): how large the
# game's own dice are. 1 = as now. Errors (normal, uniform) shrink toward their centre by the scale; coin flips drawn as
# random() < chance move toward a fixed 0.5, so at 0 a coin becomes a rule (yes when the chance is above one half).
# Tie-breaks between sides (integers, permutation) stay as they are.


class _Scaled:
    def __init__(self, g):
        self._g = g

    def normal(self, loc=0.0, scale=1.0, size=None):
        return self._g.normal(loc, scale * SCALE, size)

    def uniform(self, low=0.0, high=1.0, size=None):
        mid = 0.5 * (low + high)
        return mid + SCALE * (self._g.uniform(low, high, size) - mid)

    def random(self, size=None):
        return 0.5 + SCALE * (self._g.random(size) - 0.5)

    def __getattr__(self, name):
        return getattr(self._g, name)


def _base(state) -> list:
    """The match's own key: its id and the seed of its stream (cached per stream object)."""
    if getattr(state, "_luck_rng_id", None) != id(state.rng):
        ss = getattr(state.rng.bit_generator, "seed_seq", None)
        ent = getattr(ss, "entropy", None)
        ent = [int(ent)] if isinstance(ent, (int, np.integer)) else [int(x) for x in (ent or [0])]
        state._luck_base = [zlib.crc32(str(state.match_id).encode())] + ent
        state._luck_rng_id = id(state.rng)
    return state._luck_base


def rng(state, purpose: str, player=None, per_match: bool = False):
    """The generator to draw this event's luck from: state.rng when keyed luck is off."""
    if not KEYED:
        return state.rng if SCALE == 1.0 else _Scaled(state.rng)
    base = _base(state)
    code = PURPOSES[purpose]
    if per_match:
        return np.random.default_rng(base + [code])
    pid = 0 if player is None else int(getattr(player, "player_id", player))
    t = int(state.tick)
    if getattr(state, "_luck_tick", None) != t:
        state._luck_tick = t
        state._luck_count = {}
    k = (code, pid)
    n = state._luck_count.get(k, 0)
    state._luck_count[k] = n + 1
    g = np.random.default_rng(base + [code, t, pid, n])
    return g if SCALE == 1.0 else _Scaled(g)
