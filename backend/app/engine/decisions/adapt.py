"""Intelligence as adapting in the game (workplan 8.9; the user, 2026-11-13).

"Players can change weights on potential choices in small increments in
response to their successes in-game." Success is not a pass that arrives: "a
back pass is nothing good as it is. It can only be rewarded if it is part of a
chain that leads to something favorable such as penetration into box. It would
be heavily punished if its chain leads to concession of a goal or penetration
into our box."

A CHAIN is what a side does from winning the ball until the other side has it,
the ball is dead, or a goal. Its outcome, on one scale (goals):

    + ENTRY  the side took the ball into the opponent's box
    + 1      it scored
    - ENTRY  the opponent took the ball into our box within WINDOW of our loss
    - 1      the opponent scored within WINDOW of our loss (or while we had it)

ENTRY is measured, not picked: the share of chains entering the box that
score. Every act of the chain (a pass, a shot, a carry) takes a step toward
the outcome, a smaller one the further it was from the chain's end (FADE per
act). Each player keeps, for himself, one number per situation and choice;
a choice's weight is its number against his other choices in the same
situation (so what every choice shares there cancels).

First attempt: the carrier only, each player for himself (no learning from
teammates), keepers left out. Off unless FB_ADAPT=1. TEAMS: None = both sides
use their weights; a set of team ids = only those (the other side is tracked
but frozen) -- the head-to-head test, scratch/adapt_games.py.
"""
from __future__ import annotations

import math
import os

import numpy as np

from ..constants import (PENALTY_AREA_BOTTOM, PENALTY_AREA_DEPTH, PENALTY_AREA_TOP,
                         PITCH_LENGTH)

ACTIVE = os.environ.get("FB_ADAPT", "0") != "0"
TEAMS: "set | None" = None
# False: the weights are used but no longer changed (a set of weights being
# judged, scratch/adapt_cycles.py). The chains are still tracked.
LEARN = True
STEP = float(os.environ.get("FB_ADAPT_STEP", "0.15"))     # the small increment
FADE = float(os.environ.get("FB_ADAPT_FADE", "0.7"))      # share kept per act further back
GAIN = float(os.environ.get("FB_ADAPT_GAIN", "3.0"))      # weight = exp(GAIN x (his number - the situation's))
CAP = float(os.environ.get("FB_ADAPT_CAP", "2.0"))        # a weight stays within 1/CAP .. CAP
# Measured on next30, 2026-11-13 (scratch/adapt_games.py measure 8 4): 68 chains
# entered the box, 15 of them scored: 0.22 +- 0.06. (All 15 goals came from such chains.)
ENTRY = float(os.environ.get("FB_ADAPT_ENTRY", "0.22"))
WINDOW = int(os.environ.get("FB_ADAPT_WINDOW", "300"))    # ticks a lost chain answers for (10 s)
PRESS_M = 3.0

CLASSES = ("shot", "cross", "pass in the air", "pass forward", "pass sideways", "pass back",
           "carry forward", "carry sideways or back")
ZONES = ("own third", "middle third", "final third", "their box")
N_CELLS = len(ZONES) * 2          # x pressed or free
_SHOT, _CROSS, _AIR, _FWD, _SIDE, _BACK, _CARRY, _CARRY_OFF = range(8)


def _in_box(pos, goal_x: float) -> bool:
    return (abs(float(pos[0]) - goal_x) <= PENALTY_AREA_DEPTH
            and PENALTY_AREA_TOP <= float(pos[1]) <= PENALTY_AREA_BOTTOM)


def class_of(kind: str, vz: float, is_cross: bool, offset, direction: int) -> int:
    """The choice, from where the ball is sent (offset from him, metres)."""
    if kind == "shot":
        return _SHOT
    ox, oy = float(offset[0]), float(offset[1])
    if kind == "dribble":
        n = math.hypot(ox, oy)
        return _CARRY if n > 1e-9 and ox * direction / n > 0.5 else _CARRY_OFF
    if is_cross:
        return _CROSS
    if vz > 0.0:
        return _AIR
    prog = ox * direction
    return _FWD if prog > 5.0 else (_BACK if prog < -5.0 else _SIDE)


_CELL: dict = {}


def cell_of(player, state) -> int:
    """His situation: where on the pitch, and whether a man is on him."""
    key = (id(state), state.tick, player.player_id)
    if _CELL.get("key") == key:
        return _CELL["cell"]
    team = state.get_team(player.team_id)
    goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
    x = float(player.pos[0]) if team.direction == 1 else PITCH_LENGTH - float(player.pos[0])
    zone = 3 if _in_box(player.pos, goal_x) else (2 if x >= 70.0 else (1 if x >= 35.0 else 0))
    px, py = float(player.pos[0]), float(player.pos[1])
    pressed = any(math.hypot(float(o.pos[0]) - px, float(o.pos[1]) - py) <= PRESS_M
                  for o in state.opponents_of(player.team_id))
    cell = zone * 2 + int(pressed)
    _CELL.update(key=key, cell=cell)
    return cell


class Chain:
    __slots__ = ("team", "acts", "pos", "neg", "end", "entered")

    def __init__(self, team):
        self.team = team
        self.acts: list = []      # (player_id, cell, class)
        self.pos = 0.0
        self.neg = 0.0
        self.end = None           # tick it ended, None while alive
        self.entered = False


class Tracker:
    """One per match (GameState.adapt): the chains and every player's numbers."""

    def __init__(self, state):
        self.q: dict = {}                 # player_id -> (Q[cell, class], visits[cell, class])
        self.cur: dict = {}               # team_id -> the chain it is in
        self.closed: list = []            # ended, still answering for what follows
        self.score = (state.home_score, state.away_score)
        self.ids = (state.home_team.team_id, state.away_team.team_id)
        self.log = {t: dict(chains=0, entered=0, entered_scored=0, scored=0, punished=0,
                            acts=[0] * len(CLASSES)) for t in self.ids}

    def table(self, player_id):
        tab = self.q.get(player_id)
        if tab is None:
            tab = self.q[player_id] = (np.zeros((N_CELLS, len(CLASSES))), np.zeros((N_CELLS, len(CLASSES))))
        return tab

    def _other(self, team):
        return self.ids[1] if team == self.ids[0] else self.ids[0]

    def _recent(self, team, now, closed_only=False):
        if not closed_only and team in self.cur:
            return self.cur[team]
        for c in reversed(self.closed):
            if c.team == team and now - c.end <= WINDOW:
                return c
        return None

    def _close(self, team, now):
        c = self.cur.pop(team, None)
        if c is not None:
            c.end = now
            self.closed.append(c)

    def _settle(self, now, everything=False):
        keep = []
        for c in self.closed:
            if everything or now - c.end > WINDOW:
                self._apply(c)
            else:
                keep.append(c)
        self.closed = keep

    def _apply(self, c):
        lg = self.log[c.team]
        lg["chains"] += 1
        lg["entered"] += c.entered
        lg["entered_scored"] += c.entered and c.pos >= 1.0
        lg["scored"] += c.pos >= 1.0
        lg["punished"] += c.neg > 0.0
        if not LEARN:
            return
        result = c.pos - c.neg
        n = len(c.acts)
        for i, (pid, cell, cls) in enumerate(c.acts):
            Q, N = self.table(pid)
            Q[cell, cls] += STEP * FADE ** (n - 1 - i) * (result - Q[cell, cls])
            N[cell, cls] += 1.0

    def step(self, state):
        now = state.tick
        score = (state.home_score, state.away_score)
        if score != self.score:
            scorer = self.ids[0] if score[0] > self.score[0] else self.ids[1]
            self.score = score
            c = self._recent(scorer, now)
            if c is not None:
                c.pos = 1.0
            c = self._recent(self._other(scorer), now)
            if c is not None:
                c.neg = 1.0
            for t in self.ids:
                self._close(t, now)
            self._settle(now, everything=True)
            return
        if state.restart_pause > 0 or state.restart_setup is not None:
            for t in self.ids:
                self._close(t, now)
        elif state.ball.owner_id is not None:
            p = state.get_player(state.ball.owner_id)
            t, o = p.team_id, self._other(p.team_id)
            if t not in self.cur:
                self._close(o, now)
                self.cur[t] = Chain(t)
            goal_x = PITCH_LENGTH if state.get_team(t).direction == 1 else 0.0
            if _in_box(p.pos, goal_x):
                c = self.cur[t]
                c.entered = True
                c.pos = max(c.pos, ENTRY)
                lost = self._recent(o, now, closed_only=True)
                if lost is not None:
                    lost.neg = max(lost.neg, ENTRY)
        self._settle(now)

    def note(self, player, state, cls):
        t = player.team_id
        c = self.cur.get(t)
        if c is None:
            c = self.cur[t] = Chain(t)
        act = (player.player_id, cell_of(player, state), cls)
        if cls in (_CARRY, _CARRY_OFF) and c.acts and c.acts[-1] == act:
            return                      # the same carry, touch after touch
        c.acts.append(act)
        self.log[t]["acts"][cls] += 1

    def weight(self, player_id, cell, cls) -> float:
        tab = self.q.get(player_id)
        if tab is None:
            return 1.0
        Q, N = tab
        n = N[cell]
        tot = float(n.sum())
        if tot <= 0.0 or n[cls] <= 0.0:
            return 1.0
        base = float((Q[cell] * n).sum()) / tot
        return min(CAP, max(1.0 / CAP, math.exp(GAIN * (float(Q[cell, cls]) - base))))

    def spread(self, player_ids) -> dict:
        """How far the weights of these players have moved from 1."""
        logs = []
        for pid in player_ids:
            tab = self.q.get(pid)
            if tab is None:
                continue
            for cell, cls in zip(*np.nonzero(tab[1])):
                logs.append(abs(math.log(self.weight(pid, int(cell), int(cls)))))
        if not logs:
            return dict(n=0, mean=0.0, off10=0.0, top=1.0)
        a = np.array(logs)
        return dict(n=len(a), mean=float(a.mean()), off10=float((a > math.log(1.1)).mean()),
                    top=float(math.exp(a.max())))


def tracker(state) -> Tracker:
    tr = state.adapt
    if tr is None:
        tr = state.adapt = Tracker(state)
    return tr


def observe(state) -> None:
    """Once a tick, before anyone decides: the chains as the last tick left them."""
    tracker(state).step(state)


def note_act(player, state, action) -> None:
    """The carrier played it: a pass, a shot, or a carry joins his side's chain."""
    if action.action_type not in ("pass", "shot", "dribble") or player.position == "GK":
        return
    direction = state.get_team(player.team_id).direction
    if action.action_type == "pass":
        spot = action.pass_point if action.pass_point is not None else action.runway_signal_target
        if spot is None and action.receiver_id is not None:
            spot = state.get_player(action.receiver_id).pos
        offset = (spot - player.pos) if spot is not None else action.velocity * 40.0
    else:
        offset = action.velocity
    cls = class_of(action.action_type, action.vz, action.is_cross, offset, direction)
    tracker(state).note(player, state, cls)


def factor(cand, player, state) -> float:
    """His weight on this option: its choice against his others, here."""
    if player.position == "GK" or state.adapt is None:
        return 1.0
    if TEAMS is not None and player.team_id not in TEAMS:
        return 1.0
    direction = state.get_team(player.team_id).direction
    cls = class_of(cand.kind, cand.vz, cand.is_cross, cand.target - player.pos, direction)
    return state.adapt.weight(player.player_id, cell_of(player, state), cls)
