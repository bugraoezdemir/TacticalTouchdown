"""Regular re-decisions (workplan 10.11, chaos; the user, 2026-11-24: "make it a switch of three tests: 0.3, 0.5 and 1
second for regular re-decisions ... Key events certainly force re-decisions ... Don't [stagger] artificially").

A player re-decides WHAT to do every FB_DECIDE_EVERY seconds of game time (0 = off, every tick as before), and at once
on a key event; in between he keeps his plan, and HOW he carries it out still updates every tick (a marker follows his
man as the man moves, a runner his spot as he runs, the carrier steers his dribble). Held at the three big choices:
  carrier  the man on the ball keeps the kind of action, the receiver of a pass (any pass to him: to feet or into his
           run), and the direction of a dribble (the dribble option nearest it);
  spot     a player off the ball in support play keeps the spot he chose (held onside);
  pool     a defender facing a carrier keeps his option: press, mark this man, hold, cut, choke, recover.
Key events, for everyone: who controls the ball changes (a pass or shot played, a ball received or lost, a tackle; a
dribbler's own touches are not a change), a pass or shot begins or ends, and the first live tick after a stoppage. For one
player: the option he holds is no longer on offer (then he decides afresh). There is no artificial stagger: each man's
clock starts at his own last fresh decision.
"""
import math
import os

import numpy as np

from .constants import TICK_RATE

EVERY_S = float(os.environ.get("FB_DECIDE_EVERY", "0"))
ON = EVERY_S > 0.0
TICKS = max(1, int(round(EVERY_S * TICK_RATE))) if ON else 1


def _control(state):
    ball = state.ball
    if ball.owner_id is not None:
        p = state.get_player(ball.owner_id)
        return None if p is None else p.team_id
    if ball.state == "in_dribble" and ball.last_dribbler_id is not None:
        p = state.get_player(ball.last_dribbler_id)
        return None if p is None else p.team_id
    return None


def begin_tick(state) -> None:
    """Once per live tick, before anyone decides: is this a key event for everyone?"""
    if not ON:
        return
    # a dribbler's own touches (the ball at his feet, then rolling ahead) are not an event: only who controls it, and
    # whether it is in flight as a pass or a shot
    sig = (_control(state), state.ball.state in ("in_pass", "in_shot"))
    state._hold_event = (getattr(state, "_hold_sig", None) != sig
                         or getattr(state, "_hold_live", None) != state.tick - 1)
    state._hold_sig = sig
    state._hold_live = state.tick
    if not hasattr(state, "_hold"):
        state._hold = {}


def held(state, player, site):
    """His held plan at this choice, or None when he decides afresh (switch off, a key event, his time is up, no plan
    held here)."""
    if not ON or getattr(state, "_hold_event", True):
        return None
    h = state._hold.get(player.player_id)
    if h is None or h["site"] != site or state.tick - h["tick"] >= TICKS:
        return None
    return h


def keep(state, player, site, **choice) -> None:
    """A fresh decision: hold it from now."""
    if ON:
        state._hold[player.player_id] = dict(site=site, tick=state.tick, **choice)


def _angle(v) -> float | None:
    v = np.asarray(v, float)
    return math.degrees(math.atan2(v[1], v[0])) if float(np.hypot(v[0], v[1])) > 1e-9 else None


def carrier_choice(cand, player) -> dict:
    return dict(kind=cand.kind, receiver=cand.recipient_id, angle=_angle(np.asarray(cand.target) - player.pos))


def match_carrier(h, candidates, player) -> list:
    """The options that carry out his held plan (empty: it is no longer on offer)."""
    same = [c for c in candidates if c.kind == h["kind"]]
    if h["kind"] == "pass":
        same = [c for c in same if c.recipient_id == h["receiver"]]
    elif h["kind"] == "dribble" and same and h["angle"] is not None:
        def off(c):
            a = _angle(np.asarray(c.target) - player.pos)
            return 360.0 if a is None else abs((a - h["angle"] + 180.0) % 360.0 - 180.0)
        same = [min(same, key=off)]
    return same
