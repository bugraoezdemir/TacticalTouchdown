"""Reaction time and anticipation (2026-12-02, Workplan 1.15; the user: "Real people have reflexes. They cannot react
immediately ... half a second for player A to react in response to what player B does", and "Make anticipation a
player attribute but for today make them equal in all teams").

Behind a switch on the match state (GameState.reaction; the arena sets it from FB_REACTION=1). Off, nothing here runs.

On, every player decides on what he SAW: the other players as they were REACT_PLAYER_TICKS ago (0.5 s) and the ball as
it was REACT_BALL_TICKS ago (0.27 s, the keeper's old shot reading), each carried forward along the movement he saw by
his anticipation (Player.anticipation, 0 .. 1): a position p and velocity v seen k ticks ago are read as
p + v * (anticipation * k); the ball's height also falls under gravity over that time. His own body is never delayed,
and neither is a ball he has had at his feet within the ball's delay (he knows where he played it). A ball another
player has is seen at his feet: where that player is seen, plus where it is now relative to him.

What is delayed: positions and velocities (players, ball) and the ball's height and vertical speed. What is not: every
discrete fact (who has the ball, the ball's state, the pass's receiver, the signals and calls), facings, and anything a
side decides as a whole outside the players' own decisions (runner calls, pushes on purpose, the throw-in defence, the
restart set-ups). No new randomness.

The keeper keeps his GK_REACTION_TICKS hold after a strike: "a shot has been struck" is a fact, and facts are not
delayed here, so the hold is what keeps him from knowing of the shot before he can see it (the same 0.27 s as the
ball's delay, not counted twice). Without it, keepers saved 56-62% of shots on target instead of 39% (2026-12-02).

The history (GameState.seen) holds one entry per tick of live play (or a restart being set up on the run); a whistle
that holds the match (restart_pause) clears it, so after a pause the delay grows back from 0 over the delay.
Each decider gets fresh copies of the tick's shared answers (tick_cache and the module caches), since each sees a
world of his own.
"""
from __future__ import annotations

import numpy as np

from .constants import BALL_GRAVITY

REACT_PLAYER_TICKS = 15      # 0.5 s at 30 Hz: the longest delay the history holds (each match's delays:
REACT_BALL_TICKS = 8         # 0.27 s           GameState.react_player_ticks / react_ball_ticks, these by default)
ANTICIPATION = 1.0           # the attribute's value for every player for now (the user: equal in all teams)
KEEP = max(REACT_PLAYER_TICKS, REACT_BALL_TICKS) + 1
JUMP_M = 1.5                 # m in one tick: more than running or a push; the engine has set him down somewhere


def forget(state) -> None:
    """A whistle has held the match: nothing seen before it is carried over."""
    if state.reaction:
        state.seen = []


def record(state) -> None:
    """This tick's positions, appended to the history (once a tick, before anyone decides)."""
    if not state.reaction:
        return
    b = state.ball
    row = (int(state.tick),
           [(float(p.pos[0]), float(p.pos[1]), float(p.velocity[0]), float(p.velocity[1]))
            for p in state.all_players()],
           (float(b.pos[0]), float(b.pos[1]), float(b.velocity[0]), float(b.velocity[1]), float(b.height),
            float(b.vz)),
           b.owner_id)
    seen = state.seen
    if seen and seen[-1][0] == row[0]:
        seen[-1] = row
    else:
        if seen and (seen[-1][0] != row[0] - 1 or _jumped(seen[-1][1], row[1])):
            seen.clear()                   # players set down (a keeper's gather, a restart): a fresh look
        seen.append(row)
    if len(seen) > KEEP:
        del seen[: len(seen) - KEEP]


def _jumped(before: list, now: list) -> bool:
    """Has anyone moved further in one tick than running or a push can take him (placed by the engine)?"""
    for (x0, y0, _, _), (x1, y1, _, _) in zip(before, now):
        dx, dy = x1 - x0, y1 - y0
        if dx * dx + dy * dy > JUMP_M * JUMP_M:
            return True
    return False


def _delays(state):
    """The match's delays (GameState.react_player_ticks / react_ball_ticks), at most the history's length."""
    return (min(int(state.react_player_ticks), KEEP - 1), min(int(state.react_ball_ticks), KEEP - 1))


def _entry(seen: list, delay: int):
    """The entry `delay` ticks back, or the oldest there is."""
    return seen[max(0, len(seen) - 1 - delay)]


class View:
    """One tick's views: enter(player) before his decision, leave() after it."""

    def __init__(self, state):
        self.state = state
        self.players = state.all_players()
        self.seen = state.seen
        self.now = self.seen[-1][0] if self.seen else int(state.tick)
        self.true_p = [(p.pos, p.velocity) for p in self.players]
        b = state.ball
        self.true_b = (b.pos, b.velocity, b.height, b.vz)
        self.idx = {p.player_id: k for k, p in enumerate(self.players)}
        self._by_a: dict = {}
        self.me = None

    def _seen_for(self, a: float):
        hit = self._by_a.get(a)
        if hit is not None:
            return hit
        dp, db = _delays(self.state)
        ep = _entry(self.seen, dp)
        tp = a * float(self.now - ep[0])
        players = [(np.array([x + vx * tp, y + vy * tp]), np.array([vx, vy])) for x, y, vx, vy in ep[1]]
        eb = _entry(self.seen, db)
        tb = a * float(self.now - eb[0])
        x, y, vx, vy, h, vz = eb[2]
        h2 = h + vz * tb - 0.5 * BALL_GRAVITY * tb * tb
        vz2 = vz - BALL_GRAVITY * tb
        if h2 <= 0.0:
            h2, vz2 = 0.0, 0.0
        ball = (np.array([x + vx * tb, y + vy * tb]), np.array([vx, vy]), h2, vz2)
        # who had the ball at his feet within the ball's delay
        touched = {e[3] for e in self.seen[max(0, len(self.seen) - 1 - db):] if e[3] is not None}
        hit = self._by_a[a] = (players, ball, touched)
        return hit

    def enter(self, me) -> None:
        if not self.seen:
            return
        st = self.state
        a = float(me.anticipation)
        players, ball, touched = self._seen_for(a)
        b = st.ball
        # A call links two players (the user, 2026-12-02: "through balls are often executed upon call by runners"):
        # the man on the ball reads a team-mate who has called for it (or whom he signalled) at once, and the caller
        # reads his team-mate on the ball, and a pass played to him, at once.
        linked, ball_now, expect = (), False, False
        if b.owner_id == me.player_id:
            linked = {p.player_id for p in self.players if p is not me and p.team_id == me.team_id and _called(p)}
        elif _called(me):
            k = self.idx.get(b.owner_id) if b.owner_id is not None else None
            if k is not None and self.players[k].team_id == me.team_id:
                linked, ball_now = {b.owner_id}, True
            elif b.owner_id is None and b.intended_receiver_id == me.player_id:
                expect = True
        for k, p in enumerate(self.players):
            if p is me or p.player_id in linked:
                continue
            p.pos, p.velocity = players[k]
        if ball_now or me.player_id in touched or b.owner_id == me.player_id:
            pass                                   # his own ball, or his team-mate's he called to: where it is
        elif expect:
            # The pass he called for (the user, 2026-12-02: "when I call for pass I am already on run and will be
            # expecting the ball"; a ball short or long is unexpected, "but even that can be inferred by the runner
            # from the ball's initial speed"): until he has seen it leave the foot (the ball's delay) he runs on the
            # pass as it was meant; after that, as it is.
            err = b.struck_error
            k = self.now - int(b.struck_tick)
            if err is not None and 0 <= k < _delays(st)[1]:
                b.pos = self.true_b[0] - err * float(k)
                b.velocity = self.true_b[1] - err
        elif b.owner_id is not None and b.owner_id in self.idx:
            k = self.idx[b.owner_id]
            tpos = self.true_p[k][0]
            b.pos = players[k][0] + (self.true_b[0] - tpos)
        else:
            b.pos, b.velocity, b.height, b.vz = ball
        self.me = me
        _fresh_caches()

    def leave(self) -> None:
        if self.me is None:
            return
        for p, (pos, vel) in zip(self.players, self.true_p):
            p.pos, p.velocity = pos, vel
        b = self.state.ball
        b.pos, b.velocity, b.height, b.vz = self.true_b
        self.me = None


def _called(p) -> bool:
    """Has he called for the ball on a run (an attack call with its spot), or been signalled a run?"""
    c = p.attack_call
    return (c is not None and c.spot is not None) or p.runway_signal is not None


def _fresh_caches() -> None:
    """The answers shared within a tick, cleared for the next decider (each sees his own world)."""
    from .decisions import tick_cache, off_ball, pursuit, pace, def_pool
    tick_cache.open_epoch()
    off_ball._BOX_ROLES.clear()
    off_ball._DANGER_LEVEL.clear()
    off_ball._OPP_ARRAYS.clear()
    off_ball._BEST_OUTLET.clear()
    off_ball._PRESS_SET.clear()
    off_ball._BALL_ETA["key"] = None
    pursuit._OUTLETS.clear()
    pace._WAIT.clear()
    def_pool._TABLES.clear()
