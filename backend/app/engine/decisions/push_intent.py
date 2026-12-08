"""Pushing on purpose, off the ball (FB_PUSH_INTENT, needs FB_PUSH).

The user, 2026-11-10: "Off the ball push can also be used as a dynamic between
opposing players. Defenders can push attackers out of good sites where they
want to meet the ball. By contrast the attackers can push defenders out of
teammates runways." Agreed limits: only when it matters (the ball about to
arrive, the run about to be used), and it costs -- a man busy pushing is not
doing his own job that moment.

Two choices, made after everybody's ordinary decision from the same frozen
snapshot, and replacing it for the man chosen:

* BOX-OUT. A pass is on its way to a receiver and arrives within
  BOX_HORIZON_TICKS. The nearest outfield opponent within BOX_RANGE of the
  receiver who is not himself going for the ball (OffBallAction.through)
  steps into the receiver's line to the ball -- to where the receiver is
  heading, or to the ball if he is already there -- and holds him off. Only
  if he can get there (BOX_REACH).
* SCREEN. A teammate is on a called run (runs.calling_spot) and the man
  marking him (his marking_id last tick, else the nearest opponent within
  SCREEN_MARKER_RANGE) is chasing it. The nearest other attacker within
  SCREEN_RANGE of that marker steps into the marker's way to the runner.
  Not the carrier, not the receiver of a pass, not a runner himself.

The push itself is physics (push.py): the two in contact lean, and the one who
chose it is set for it -- his mass counts push.INTENT_BRACE times -- so he wins an
even duel and a much stronger man can still lean him off. Contact with a
pusher leans whatever the ball's distance.
"""
from __future__ import annotations

import os

import numpy as np

from .. import push as _push
from ..constants import BODY_RADIUS
from . import runs as _runs
from .off_ball import OffBallAction

INTENT = _push.PUSH and os.environ.get("FB_PUSH_INTENT", "1") != "0"

BOX_HORIZON_TICKS   = 45     # 1.5 s: the pass arrives within this
BOX_RANGE           = 3.0    # m: defender this close to the receiver
BOX_REACH           = 2.5    # m: and the blocking spot this close to him
SCREEN_MARKER_RANGE = 5.0    # m: the marker is this close to the runner
SCREEN_RANGE        = 4.0    # m: the screener is this close to the marker
SCREEN_REACH        = 2.0    # m: and the blocking spot this close to him
CONTACT             = 2.0 * BODY_RADIUS + 0.02

# Measurement: ticks of each, and distinct episodes (pass / run).
STATS: dict[str, int] = {}
EPISODES: dict[str, set] = {}


def reset_stats() -> None:
    STATS.clear(); EPISODES.clear()
    for k in ("box_ticks", "screen_ticks"):
        STATS[k] = 0
    EPISODES["box"] = set(); EPISODES["screen"] = set()


reset_stats()


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-9 else None


def decide(state, actions: dict) -> dict[int, int]:
    """Who pushes whom this tick: {pusher id: pushed id}. Rewrites the
    pushers' entries in `actions` (the tick's local dict, never state)."""
    intents: dict[int, int] = {}
    busy: set[int] = set()
    _box_out(state, actions, intents, busy)
    _screens(state, actions, intents, busy)
    return intents


def _box_out(state, actions, intents, busy) -> None:
    ball = state.ball
    if ball.owner_id is not None or ball.state != "in_pass" or ball.intended_receiver_id is None \
            or ball.pass_target is None:
        return
    try:
        r = state.get_player(ball.intended_receiver_id)
    except KeyError:
        return
    speed = float(np.hypot(ball.velocity[0], ball.velocity[1]))
    if speed < 1e-6:
        return
    arrival = np.asarray(ball.pass_target, dtype=float)
    if float(np.hypot(*(arrival - ball.pos))) / speed > BOX_HORIZON_TICKS:
        return
    to_spot = arrival - r.pos
    way = _unit(to_spot) if float(np.hypot(*to_spot)) > 1.0 else _unit(ball.pos - r.pos)
    if way is None:
        return
    spot = r.pos + way * CONTACT
    best = None
    for d in state.all_players():
        if d.team_id == r.team_id or d.position == "GK":
            continue
        act = actions.get(d.player_id)
        if not isinstance(act, OffBallAction) or act.through or act.dive:
            continue                       # going for the ball himself
        if float(np.hypot(*(d.pos - r.pos))) > BOX_RANGE:
            continue
        reach = float(np.hypot(*(d.pos - spot)))
        if reach > BOX_REACH:
            continue
        if best is None or reach < best[0]:
            best = (reach, d)
    if best is None:
        return
    d = best[1]
    actions[d.player_id] = OffBallAction(target_pos=spot, sprint=True,
                                         press_velocity=r.velocity.copy(), marking_id=r.player_id)
    intents[d.player_id] = r.player_id
    busy.update((d.player_id, r.player_id))
    STATS["box_ticks"] += 1
    EPISODES["box"].add((ball.struck_tick, d.player_id))


def _screens(state, actions, intents, busy) -> None:
    team, owner = _runs.team_in_possession(state)
    if team is None:
        return
    ball = state.ball
    opponents = [p for p in state.all_players() if p.team_id != team.team_id and p.position != "GK"]
    for runner in team.players:
        if runner.player_id in busy or _runs.calling_spot(runner, state) is None:
            continue
        marker = next((o for o in opponents if o.marking_id == runner.player_id), None)
        if marker is None:
            near = [(float(np.hypot(*(o.pos - runner.pos))), o) for o in opponents]
            near = [x for x in near if x[0] <= SCREEN_MARKER_RANGE]
            marker = min(near, key=lambda x: x[0])[1] if near else None
        if marker is None or marker.player_id in busy:
            continue
        if float(np.hypot(*(marker.pos - runner.pos))) > SCREEN_MARKER_RANGE:
            continue
        # His way to the runner: to where the runner will be in half a second.
        way = _unit(runner.pos + runner.velocity * 15.0 - marker.pos)
        if way is None:
            continue
        spot = marker.pos + way * CONTACT
        best = None
        for a in team.players:
            if a is runner or a.position == "GK" or a.has_ball or a.player_id in busy:
                continue
            if owner is not None and a is owner:
                continue
            if ball.intended_receiver_id == a.player_id or _runs.calling_spot(a, state) is not None:
                continue
            if ball.state == "in_dribble" and ball.last_dribbler_id == a.player_id:
                continue
            act = actions.get(a.player_id)
            if not isinstance(act, OffBallAction) or act.through:
                continue
            if float(np.hypot(*(a.pos - marker.pos))) > SCREEN_RANGE:
                continue
            reach = float(np.hypot(*(a.pos - spot)))
            if reach > SCREEN_REACH:
                continue
            if best is None or reach < best[0]:
                best = (reach, a)
        if best is None:
            continue
        a = best[1]
        actions[a.player_id] = OffBallAction(target_pos=spot, sprint=True,
                                             press_velocity=marker.velocity.copy())
        intents[a.player_id] = marker.player_id
        busy.update((a.player_id, marker.player_id, runner.player_id))
        STATS["screen_ticks"] += 1
        call = runner.attack_call
        EPISODES["screen"].add((runner.player_id, call.emitted_tick if call is not None else -1, a.player_id))
