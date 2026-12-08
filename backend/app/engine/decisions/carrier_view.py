"""The carrier's view of his options, kept for the defenders (workplan 8.12, 2026-11-16).

The user's principle (2026-11-02): judge defending by what the carrier can still do. The carrier decides first each
tick (decision order is by time to the ball), so his decision leaves his scored options here, and a defender who
decides after him reads them: which passes, carries and shots he has, how likely each is to come off (P) and what
each is worth (V), by the engine's own scoring. A defender deciding before him the same tick reads the last tick's.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KEEP = 12              # his best options by P x V
MAX_AGE_TICKS = 30     # older than this (1 s): no view. He refreshes it at each touch; between touches it is read
                       # from where he is now (def_pool)


@dataclass(slots=True)
class Option:
    kind: str                 # "pass", "dribble", "shot", "hold"
    start: np.ndarray         # where the ball (or he) sets off: the carrier's place
    target: np.ndarray        # where it goes
    p: float                  # the engine's chance it comes off
    v: float                  # the engine's value of it
    w: float                  # p x v: what the option is worth to the attack
    recipient_id: int | None
    in_air: bool
    speed: float              # m/tick the ball (or his touch) travels


@dataclass(slots=True)
class View:
    tick: int
    state_id: int             # the match it belongs to
    carrier_id: int
    team_id: int              # the carrier's side
    options: list


_VIEWS: dict[int, View] = {}          # by the carrier's team id


def keep(player, state, candidates) -> None:
    """After the carrier's decision: his scored options, best first."""
    rows = []
    for c in candidates:
        p, v = getattr(c, "p", None), getattr(c, "v", None)
        if p is None or v is None or c.kind == "hold":
            continue
        p, v = float(p), float(v)
        if not (p > 0.0 and v > 0.0):
            continue
        rows.append(Option(c.kind, player.pos.copy(), np.asarray(c.target, float).copy(), p, v, p * v,
                           c.recipient_id, float(getattr(c, "vz", 0.0)) > 0.0, float(getattr(c, "speed", 0.0))))
    rows.sort(key=lambda o: -o.w)
    _VIEWS[player.team_id] = View(state.tick, id(state), player.player_id, player.team_id, rows[:KEEP])


def of_opponents(state, defending_team_id: int) -> View | None:
    """The view of the carrier the defending side faces, if fresh."""
    for tid, view in _VIEWS.items():
        if (tid != defending_team_id and view.state_id == id(state)
                and 0 <= state.tick - view.tick <= MAX_AGE_TICKS):
            return view
    return None


def clear() -> None:
    _VIEWS.clear()
