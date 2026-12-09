"""Soft choices (workplan 10.11, chaos step 2; the user, 2026-11-24: "build the next 3 groups").

A decision score is a player's judgement, not the truth: when two options are nearly level he should not always take
the same one, and a hair's difference between two runs should change his choice only rarely (not always, as with an
argmax at a near-tie). Every switch here is OFF by default (then nothing changes and old matches replay exactly), and
each is meant to run with keyed luck (FB_KEYED_RNG=1), so that two runs draw the same random number for the same
decision.

FB_SOFT_CARRIER   the man on the ball: every option's utility gets temperature x a Gumbel number of its own, drawn from
                  the decision's key, at the moment it is scored (on_ball._set_utility). Every argmax and comparison of
                  the decision (shot, pass, dribble, hold; trap, take on, play first time) then picks an option with
                  the softmax chance exp(utility / T) -- the Gumbel-max rule -- and a hair's change in one utility
                  flips the choice only if two options end up within a hair. T = FB_CARRIER_T (0.005: the best
                  option's utility is about 0.11, and in 8% of decisions the top two are within 0.003).
                  Commitment: the kind of action he chose on the previous tick (the same receiver for a pass, a
                  direction within about 30 degrees for a dribble, sliding off) keeps FB_CARRIER_KEEP on its utility.
FB_SOFT_SPOT      a player off the ball choosing his spot (the ring of candidate spots in support play): the spot is
                  drawn with chance (score / best score) ** (1 / tau), tau = FB_SPOT_TAU (0.02). The existing bonus for
                  staying near last tick's spot (+15%) is the commitment: an equal spot elsewhere is then about
                  e^-7 as likely, so he moves on when something is clearly better, not on a near-tie.
FB_SOFT_BRANCH    the remaining on/off rules:
                  - the defending pool (press, mark, hold, cut, choke, recover): Gumbel numbers as for the carrier, at
                    temperature FB_DEF_T x the danger at stake (scale-free, 0.02);
                  - the depth gate (whether anyone may step out to the carrier with the ball where it is): a chance
                    rising over FB_GATE_BAND m (4) around the line, drawn per side and tick;
                  - capture of a loose ball: a chance falling from 1 to 0 over FB_CAPTURE_BAND m (0.2) around his
                    reach, drawn per player and tick.
"""
import math
import os

import numpy as np

from . import luck as _luck

SOFT_CARRIER = os.environ.get("FB_SOFT_CARRIER", "0") == "1"
SOFT_SPOT = os.environ.get("FB_SOFT_SPOT", "0") == "1"
SOFT_BRANCH = os.environ.get("FB_SOFT_BRANCH", "0") == "1"
CARRIER_T = float(os.environ.get("FB_CARRIER_T", "0.005"))
CARRIER_KEEP = float(os.environ.get("FB_CARRIER_KEEP", str(CARRIER_T)))
CARRIER_KEEP_DEG = 30.0
SPOT_TAU = float(os.environ.get("FB_SPOT_TAU", "0.02"))
DEF_T = float(os.environ.get("FB_DEF_T", "0.02"))
GATE_BAND = float(os.environ.get("FB_GATE_BAND", "4.0"))
CAPTURE_BAND = float(os.environ.get("FB_CAPTURE_BAND", "0.2"))


def _gen(state, purpose, player=None):
    """The keyed generator, unscaled (FB_LUCK_SCALE shrinks the game's dice, not these choices)."""
    g = _luck.rng(state, purpose, player)
    return getattr(g, "_g", g)


def ramp(x: float, cut: float, band: float) -> float:
    """0 below cut - band/2, 1 above cut + band/2, linear in between."""
    if band <= 0.0:
        return 1.0 if x > cut else 0.0
    return min(1.0, max(0.0, (x - cut) / band + 0.5))


def chance(state, purpose, player, p: float) -> bool:
    """A yes with chance p, from this event's key (no draw when p is 0 or 1, so a clear case stays a rule)."""
    if p >= 1.0:
        return True
    if p <= 0.0:
        return False
    return float(_gen(state, purpose, player).random()) < p


# -- the man on the ball ------------------------------------------------------------------------------------------

_CUR = {"gen": None, "player": None, "prev": None}


def carrier_begin(state, player) -> None:
    if not SOFT_CARRIER:
        return
    _CUR["gen"] = _gen(state, "carrier_choice", player)
    _CUR["player"] = player
    prev = getattr(state, "_soft_prev", {}).get(player.player_id)
    _CUR["prev"] = prev if prev is not None and prev[0] == state.tick - 1 else None


def carrier_end(state, player, action) -> None:
    if not SOFT_CARRIER:
        return
    _CUR["gen"] = _CUR["player"] = _CUR["prev"] = None
    if action is None:
        return
    v = np.asarray(action.velocity, float)
    ang = math.degrees(math.atan2(v[1], v[0])) if float(np.hypot(v[0], v[1])) > 1e-9 else None
    if not hasattr(state, "_soft_prev"):
        state._soft_prev = {}
    state._soft_prev[player.player_id] = (state.tick, action.action_type, action.receiver_id, ang)


def carrier_extra(cand, player) -> float:
    """What a soft choice adds to an option's utility: its own Gumbel number x T, plus the commitment bonus."""
    if not SOFT_CARRIER or _CUR["gen"] is None or _CUR["player"] is not player:
        return 0.0
    if cand.soft_g is None:
        cand.soft_g = float(_CUR["gen"].gumbel())
    extra = CARRIER_T * cand.soft_g
    prev = _CUR["prev"]
    if prev is not None and CARRIER_KEEP > 0.0 and cand.kind == prev[1]:
        if cand.kind == "pass":
            extra += CARRIER_KEEP if cand.recipient_id == prev[2] else 0.0
        elif cand.kind == "dribble" and prev[3] is not None:
            d = np.asarray(cand.target, float) - np.asarray(player.pos, float)
            if float(np.hypot(d[0], d[1])) > 1e-9:
                off = abs((math.degrees(math.atan2(d[1], d[0])) - prev[3] + 180.0) % 360.0 - 180.0)
                extra += CARRIER_KEEP * max(0.0, 1.0 - off / CARRIER_KEEP_DEG)
        else:
            extra += CARRIER_KEEP
    return extra


# -- a spot off the ball ------------------------------------------------------------------------------------------

def pick_spot(state, player, scores) -> int:
    """The index of the spot drawn by (score / best) ** (1 / tau), or -1 if none scored above 0."""
    s = np.asarray(scores, float)
    if s.size == 0:
        return -1
    top = float(s.max())
    if not top > 0.0:
        return -1
    w = np.where(s > 0.0, np.exp(np.log(np.maximum(s, 1e-300) / top) / SPOT_TAU), 0.0)
    c = np.cumsum(w)
    u = float(_gen(state, "spot_choice", player).random()) * float(c[-1])
    return int(min(np.searchsorted(c, u, side="right"), s.size - 1))


# -- the defending pool -------------------------------------------------------------------------------------------

def pool_noise(state, player, n: int, scale: float):
    """Gumbel numbers x DEF_T x the danger at stake, one per option in pool order."""
    if not SOFT_BRANCH or n == 0 or not scale > 0.0:
        return np.zeros(n)
    return DEF_T * scale * _gen(state, "def_choice", player).gumbel(size=n)
