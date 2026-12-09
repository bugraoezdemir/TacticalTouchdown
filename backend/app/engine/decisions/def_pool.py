"""Defending as weighted options (workplan 8.12; the user, 2026-11-16).

In place of the fixed chain (go at the ball, else mark, else hold), a defender facing a carrier scores every option
of his pool and takes the best. Decided by the user: this is the new neutral, judged against the chain on shots
conceded; defenders decide one by one, the teammates who decided before him this tick being a situation he hears.

The common currency is the user's principle of 2026-11-02, what the carrier can still do. The carrier's own scored
options (decisions/carrier_view.py: P x V of each pass, carry and shot, by the engine's scoring) are the attack's
threat. An option is worth what it takes from that threat, counted after the blocks the teammates who decided before
him already make -- so a second man finds most value on the carrier's next open exit (the choke). Leaving his man or
his station costs the danger of what nobody else then holds, by the real marking assignment redone without him (the
cost that put _press_set level on goals conceded in October).

Option contexts (E: an estimate, V: a value; the V and E are mind values, neutral 1.0):
  every option   E his time to the spot, x reach_doubt; E what it blocks of the carrier's options (outlet_read sets
                 how much he reads the carrier's likeliest option against all of them); V the kind's worth
  press          E the pressure of arriving soon at the carrier (his options come off less), shared with teammates
                 already pressing
  mark another   E how much better he holds a dangerous man than the assignment does
  leaving        E the danger he leaves free; V cover_worth
A loose ball (no carrier) stays with the chain in this first version.
FB_DEF_POOL=0: the chain, tick for tick.

Measured 2026-11-16 (scratch/def_pool_ab.py, both sides neutral, 32 matches x 7,500 ticks against the chain): shots
conceded 5.15 -> 4.6, goals 2.0 -> 1.55, the carrier's best option 0.091 -> 0.090, two men at him 23% -> 21%. Level
or a little better, as required; not yet better on what the carrier can still do. Without the rules' prior every
version conceded more (6.6 to 9.4 shots).
"""
from __future__ import annotations
from ..ball_physics import nominal_pass_speeds as _nps

import math
import os

import numpy as np

from . import carrier_view as _view
from . import mind as _mind
from .. import constants as C

DEF_POOL = os.environ.get("FB_DEF_POOL", "1") != "0"     # on in this copy (A/B 2026-11-16, see below)

# The geometry of a block: how near the path, and how much sooner than the ball (or the carrier), a man must be.
BLOCK_RADIUS = {"pass": 1.5, "dribble": 2.5, "shot": 1.2}
BLOCK_TAU = 4.0                 # ticks: softness of "there before it"
AIR_ENDS = 0.15                 # a ball in the air can be met only this share of the way from either end
PRESS_CUT = float(os.environ.get("FB_DEF_PRESS_CUT", "1.5"))   # strength of the pressure of a man arriving at the carrier now
PRESS_MAX_SHARE = 0.9          # the most of the carrier's options pressure can take
PRESS_HORIZON = float(os.environ.get("FB_DEF_PRESS_HORIZON", "90"))   # ticks: how fast that falls with his time to arrive
READ_K = 4.0                    # outlet reading: threat = (sum w^k)^(1/k); large k = only the best option counts
STICK = 0.10                    # share of the threat added to his last spot's option (no dithering)
STICK_M = 2.0
CHOKE_FRACTIONS = (0.15, 0.3, 0.5)
# Marking another man tightly (mark_other) is left out: with it, shots rose (A/B 2026-11-16).
KINDS = set(os.environ.get("FB_DEF_KINDS", "press+mark+cut+choke+recover").replace("+", ",").split(","))
RULE_PRIOR = float(os.environ.get("FB_DEF_RULE_PRIOR", "1.5"))   # the rules' pick: its share of the danger
FIRST_PRESS = os.environ.get("FB_DEF_FIRST_PRESS", "1") != "0"
DECIDE_HORIZON = float(os.environ.get("FB_DEF_DECIDE", "20"))   # ticks the carrier takes to act on an option
CHOKE_EXITS = 3
HOLD_PRIOR = float(os.environ.get("FB_DEF_HOLD_PRIOR", "0.4"))   # the shape call's worth (calibrated)
HOLD_SCALE = 1.0               # the men held, against the carrier's options blocked (calibrated)


def _threat(w: np.ndarray, k: float) -> float:
    if w.size == 0:
        return 0.0
    m = float(w.max())
    if m <= 0.0:
        return 0.0
    return m * float(np.sum((w / m) ** k)) ** (1.0 / k)


class _Paths:
    """The carrier's options as segments, for blocking."""

    def __init__(self, options, start=None):
        self.kind = [o.kind for o in options]
        # From where the carrier is now: the view may be from his last touch.
        self.S = (np.array([o.start for o in options], float).reshape(-1, 2) if start is None
                  else np.repeat(np.asarray(start, float)[None, :], len(options), axis=0))
        self.G = np.array([o.target for o in options], float).reshape(-1, 2)
        self.w = np.array([o.w for o in options], float)
        self.air = np.array([o.in_air for o in options], bool)
        speed = np.array([max(0.15, o.speed) for o in options], float)
        self.D = self.G - self.S
        self.L2 = np.maximum((self.D ** 2).sum(axis=1), 1e-9)
        self.L = np.sqrt(self.L2)
        self.speed = speed
        self.R = np.array([BLOCK_RADIUS.get(k, 1.5) for k in self.kind], float)

    def block(self, X: np.ndarray, t: float) -> np.ndarray:
        """Share of each option a man at X from tick t takes away."""
        f = np.clip(((X[None, :] - self.S) * self.D).sum(axis=1) / self.L2, 0.0, 1.0)
        Q = self.S + self.D * f[:, None]
        d = np.hypot(Q[:, 0] - X[0], Q[:, 1] - X[1])
        # Not yet played: a man in place before the carrier acts takes the option away (deterrence), so the time
        # that counts is the ball's moment on the path plus the time the carrier takes to act.
        t_q = f * self.L / self.speed + DECIDE_HORIZON
        close = np.exp(-(d / self.R) ** 2)
        early = 1.0 / (1.0 + np.exp((t - t_q) / BLOCK_TAU))
        b = close * early
        # A ball in the air passes over him except where it leaves the foot or comes down.
        b = np.where(self.air & (f > AIR_ENDS) & (f < 1.0 - AIR_ENDS), 0.0, b)
        return b

    def block_many(self, X: np.ndarray, t: np.ndarray) -> np.ndarray:
        """block() for many men at once: rows X[i] from tick t[i], the same arithmetic element by element."""
        f = np.clip(((X[:, None, :] - self.S[None, :, :]) * self.D[None, :, :]).sum(axis=2) / self.L2[None, :], 0.0, 1.0)
        Q = self.S[None, :, :] + self.D[None, :, :] * f[:, :, None]
        d = np.hypot(Q[:, :, 0] - X[:, 0, None], Q[:, :, 1] - X[:, 1, None])
        t_q = f * self.L[None, :] / self.speed[None, :] + DECIDE_HORIZON
        close = np.exp(-(d / self.R[None, :]) ** 2)
        early = 1.0 / (1.0 + np.exp((t[:, None] - t_q) / BLOCK_TAU))
        b = close * early
        return np.where(self.air[None, :] & (f > AIR_ENDS) & (f < 1.0 - AIR_ENDS), 0.0, b)


# choose's sums in Rust (fb_core def_pool_core, 2026-11-17, speed). FB_POOL_RUST=0: numpy.
try:
    from fb_core import def_pool_core as _CORE
except ImportError:
    _CORE = None
if __import__("os").environ.get("FB_POOL_RUST", "1") == "0":
    _CORE = None


def _threat_rows(W: np.ndarray, k: float) -> np.ndarray:
    """_threat for every row of W."""
    if W.shape[1] == 0:
        return np.zeros(W.shape[0])
    m = W.max(axis=1)
    ok = m > 0.0
    out = np.zeros(W.shape[0])
    if ok.any():
        mm = m[ok]
        out[ok] = mm * np.sum((W[ok] / mm[:, None]) ** k, axis=1) ** (1.0 / k)
    return out


def choose(player, state, team, owner, committed, engaged, pool, own_goal_x, danger, wait):
    """The best option of the pool for a defender facing a carrier, or None (then the chain decides)."""
    from . import off_ball as ob

    view = _view.of_opponents(state, team.team_id)
    if owner is None or view is None or not view.options:
        return None
    m = _mind.of(team, player)
    for o in pool:
        o.resolve()
    pool[:] = [o for o in pool if o.action is not None]
    if KINDS is not None:                   # measurement: only some kinds (FB_DEF_KINDS)
        pool[:] = [o for o in pool if o.kind in KINDS or o.kind == "hold"]
    if wait:
        pool[:] = [o for o in pool if o.kind not in ("press", "loose")]
    paths = _Paths(view.options, owner.pos)
    # The first man goes (the chain's first rule, kept): with nobody engaged yet this tick, the first defender to
    # decide -- the one best placed to reach the ball -- closes the carrier. A side where nobody does lets him carry
    # on, which his options of the moment do not show (A/B 2026-11-16: two men at the carrier 23% -> 12%, shots
    # conceded 4.9 -> 7.1 without this rule).
    if FIRST_PRESS and not engaged and not wait:
        first = [o for o in pool if o.kind == "press"]
        if first:
            _LAST[player.player_id] = (id(state), state.tick, np.asarray(first[0].action.target_pos, float).copy())
            if HOOK is not None:
                HOOK(player, state, pool, first[0], 0.0)
            _keep_pool(state, player, first[0])
            return first[0]
    # Between his decisions (hold.py) he keeps his option -- press, mark this man, hold, cut, choke, recover -- if it
    # is still on offer; its spot is worked out afresh every tick.
    from .. import hold as _hold
    if _hold.ON:
        held = _hold.held(state, player, "pool")
        if held is not None:
            same = [o for o in pool if o.kind == held["kind"] and o.opponent_id == held["opponent"]]
            if same:
                _LAST[player.player_id] = (id(state), state.tick, np.asarray(same[0].action.target_pos, float).copy())
                return same[0]
    k = READ_K * m.DEF_OUTLET_READ

    # What the teammates who decided before him this tick already block: heard, not weighed.
    keep = np.ones_like(paths.w)
    mates = {p.player_id: p for p in team.players}
    pressing_now = 0.0
    heard = [(pid, mates[pid], spot) for pid, spot in committed if mates.get(pid) is not None and spot is not None]
    if heard:
        # All of them at once: their times in one reach call, their blocks in one matrix; the product kept in order.
        from .. import kinematics as _kin
        spots = np.array([np.asarray(s, float) for _, _, s in heard]).reshape(-1, 2)
        who = [q for _, q, _ in heard]
        if _kin.INERTIA:
            T = np.asarray(_kin.reach_ticks(np.array([q.pos for q in who], float), np.array([q.velocity for q in who], float),
                                            np.array([q.speed for q in who], float), spots,
                                            facing=_kin.faces_if(who)), float).reshape(-1)
        else:
            T = np.array([ob._eta(q, s) for q, s in zip(who, spots)])
        B = paths.block_many(spots, T)
        for r, (pid, _, _) in enumerate(heard):
            keep *= 1.0 - B[r]
            if pid in engaged:
                t_m = float(T[r])
                pressing_now = max(pressing_now, min(PRESS_MAX_SHARE, PRESS_CUT * math.exp(-t_m / PRESS_HORIZON)))
    w_now = paths.w * keep * (1.0 - pressing_now)
    t0 = _threat(w_now, k)

    # The choke: a stance on one of the carrier's open exits, offered once a teammate is engaged.
    if engaged and t0 > 0.0 and (KINDS is None or "choke" in KINDS):
        order = np.argsort(-w_now)[:CHOKE_EXITS]
        for i in order:
            if paths.kind[i] == "shot":
                continue
            for f in CHOKE_FRACTIONS:
                X = ob._clamp_to_pitch(paths.S[i] + paths.D[i] * f)
                pool.append(ob.DefOption("choke", 99, view.options[i].recipient_id,
                                         lambda X=X: (True, ob.OffBallAction(X, sprint=True))))
                pool[-1].resolve()

    tables = _cover_tables(state, team, owner, own_goal_x)
    # How well the men are held without him: the assignment redone with him out.
    held_wo = tables.held(set(engaged) | {player.player_id})
    h_wo = float(np.sum(tables.danger * held_wo))
    worth = {"press": m.DEF_PRESS_WORTH, "choke": m.DEF_CHOKE_WORTH, "cut": m.DEF_CUT_WORTH,
             "mark": m.DEF_MARK_WORTH, "mark_other": m.DEF_MARK_WORTH, "hold": m.DEF_HOLD_WORTH,
             "recover": m.DEF_RECOVER_WORTH}
    # The team's rules as a standing instruction (heard, like the shape call): the option the chain would pick
    # gets a share of the danger at stake, so another displaces it only by clearly doing better. Without it the
    # pool lost what the chain's order knows (A/B 2026-11-16: press/mark/hold scored alone, shots 4.9 -> 9.1).
    rule_pick = None
    for o in sorted((o for o in pool if o.rule_order < 99), key=lambda o: o.rule_order):
        if o.eligible:
            rule_pick = o
            break
    last = _LAST.get(player.player_id)
    best, best_u = None, -math.inf
    # FB_SOFT_BRANCH (soft.py): each option's own Gumbel number x DEF_T x the danger at stake -- a soft choice.
    from .. import soft as _soft
    noise = _soft.pool_noise(state, player, len(pool), t0 + h_wo) if _soft.SOFT_BRANCH else None
    # Every option at once (the same sums, one array each): his time to each spot, what each blocks, the threat
    # left, and how well the men are held from each spot.
    Xs = np.array([np.asarray(o.action.target_pos, float) for o in pool]).reshape(-1, 2)
    ts = ob._etas(player, Xs) * m.DEF_REACH_DOUBT
    if _CORE is not None:
        # The same sums in one Rust call (fb_core def_pool_core: numpy's arithmetic element by element).
        others = (np.array([o.pos for o in tables.others], dtype=float).reshape(-1, 2) if len(held_wo)
                  else np.zeros((0, 2)))
        thr, hx = _CORE(paths.S, paths.D, paths.L2, paths.L, paths.speed, paths.R, paths.air, w_now, float(k),
                        np.ascontiguousarray(Xs, dtype=float), np.ascontiguousarray(ts, dtype=float),
                        float(DECIDE_HORIZON), float(BLOCK_TAU), float(AIR_ENDS), others,
                        np.asarray(tables.t_pass, float) if len(held_wo) else np.zeros(0),
                        np.asarray(tables.danger, float) if len(held_wo) else np.zeros(0),
                        np.asarray(held_wo, float) if len(held_wo) else np.zeros(0),
                        float(player.speed), float(C.PRESS_TAU))
        hx = hx if len(held_wo) else None
    else:
        thr = _threat_rows(w_now[None, :] * (1.0 - paths.block_many(Xs, ts)), k)
        hx = (np.sum(tables.danger[None, :] * np.maximum(held_wo[None, :], tables.cover_many(player, Xs)), axis=1)
              if len(held_wo) else None)
    for i, o in enumerate(pool):
        X = Xs[i]
        t = float(ts[i])
        gain = t0 - float(thr[i])
        if o.kind == "press":
            extra = min(PRESS_MAX_SHARE, PRESS_CUT * math.exp(-t / PRESS_HORIZON))
            gain += max(0.0, extra - pressing_now) * float(thr[i])
        # The men: how well each is held if he stands at X, on top of what the others hold without him. Leaving his
        # man or his ground is this term falling: the cost of the danger he leaves free (cover_worth).
        if hx is not None:
            h_x = float(hx[i])
            gain += m.DEF_COVER_WORTH * HOLD_SCALE * (h_x - h_wo)
        if o.kind == "hold":
            # Following the shape call (a call heard): the station's worth is a share of the danger the team faces.
            gain += HOLD_PRIOR * (t0 + h_wo)
        kind = "choke" if (o.kind == "cut" and engaged) else o.kind     # a lane stance beside a presser is a choke
        u = worth.get(kind, 1.0) * gain
        if TRACE is not None:
            TRACE.append((o.kind, t0, h_wo, gain))
        if o is rule_pick:
            u += RULE_PRIOR * m.DEF_RULE_TRUST * (t0 + h_wo)
        if last is not None and last[0] == id(state) and state.tick - last[1] <= 2 \
                and float(np.hypot(*(X - last[2]))) < STICK_M:
            u += STICK * t0
        if noise is not None:
            u += float(noise[i])
        if u > best_u:
            best, best_u = o, u
    _LAST[player.player_id] = (id(state), state.tick, np.asarray(best.action.target_pos, float).copy())
    if best.kind == "cut" and engaged:
        best.kind = "choke"
    if HOOK is not None:
        HOOK(player, state, pool, best, best_u)
    _keep_pool(state, player, best)
    return best


def _keep_pool(state, player, option) -> None:
    from .. import hold as _hold
    if _hold.ON:
        _hold.keep(state, player, "pool", kind=option.kind, opponent=option.opponent_id)


_LAST: dict = {}
HOOK = None                 # fn(player, state, pool, chosen, utility): for measurement
TRACE = None                # a list to collect (kind, threat, men held, gain) per option: for calibration


class _Tables:
    def __init__(self, state, team, carrier, own_goal_x):
        from . import off_ball as ob
        from ..ball_physics import nominal_pass_speed, travel_ticks
        from .interception import route_survival_many
        from .value import threat
        self.state, self.team, self.carrier = state, team, carrier
        goal = np.array([own_goal_x, C.GOAL_CENTER_Y])
        self.others = [o for o in state.opponents_of(team.team_id)
                       if o.position != "GK" and o.player_id != carrier.player_id
                       and float(np.hypot(*(o.pos - goal))) < C.ZONE_THREAT_FAR]
        self.slot = {o.player_id: j for j, o in enumerate(self.others)}
        n = len(self.others)
        self.danger, self.t_pass = np.zeros(n), np.zeros(n)
        if n:
            pts = np.array([o.pos for o in self.others])
            gaps = np.hypot(pts[:, 0] - carrier.pos[0], pts[:, 1] - carrier.pos[1])
            paces = _nps(C.BALL_FRICTION_COEFF, gaps)
            lanes = route_survival_many(carrier.pos, pts, paces, C.BALL_FRICTION_COEFF, team.players)
            for j, (o, lane) in enumerate(zip(self.others, lanes)):
                reach = C.FUNNEL_REACH_FLOOR + (1.0 - C.FUNNEL_REACH_FLOOR) * float(lane)
                self.danger[j] = threat(o.pos, own_goal_x) * reach
                self.t_pass[j] = travel_ticks(float(paces[j]), C.BALL_FRICTION_COEFF, float(gaps[j]))
        self.defenders = {d.player_id: d for d in team.players if d.position != "GK"}
        self.centres = {}
        for d in self.defenders.values():
            self.centres[d.player_id] = ob._zone_centre(d, state, team, ob.defensive_bias(d, team))[0]
        self._held: dict = {}

    def cover_from(self, d, X, j) -> float:
        o = self.others[j]
        t = float(np.hypot(*(o.pos - X))) / max(d.speed, 1e-6)
        return 1.0 / (1.0 + math.exp((t - self.t_pass[j]) / C.PRESS_TAU))

    def cover_all(self, d, X) -> np.ndarray:
        """cover_from for every man at once."""
        if not self.others:
            return np.zeros(0)
        pts = np.array([o.pos for o in self.others])
        t = np.hypot(pts[:, 0] - X[0], pts[:, 1] - X[1]) / max(d.speed, 1e-6)
        return 1.0 / (1.0 + np.exp((t - self.t_pass) / C.PRESS_TAU))

    def cover_many(self, d, Xs) -> np.ndarray:
        """cover_all from many spots at once: one row a spot."""
        if not self.others:
            return np.zeros((len(Xs), 0))
        pts = np.array([o.pos for o in self.others])
        t = np.hypot(pts[None, :, 0] - Xs[:, 0, None], pts[None, :, 1] - Xs[:, 1, None]) / max(d.speed, 1e-6)
        return 1.0 / (1.0 + np.exp((t - self.t_pass[None, :]) / C.PRESS_TAU))

    def held(self, away) -> np.ndarray:
        key = frozenset(away)
        got = self._held.get(key)
        if got is not None:
            return got
        from . import off_ball as ob
        marks, _ = ob._zonal_assignment(self.state, self.team, self.carrier, set(away), self.centres)
        q = np.zeros(len(self.others))
        for did, man in marks.items():
            d = self.defenders.get(did)
            if d is not None and man.player_id in self.slot:
                j = self.slot[man.player_id]
                q[j] = self.cover_from(d, d.pos, j)
        self._held[key] = q
        return q


_TABLES: dict = {}


def _cover_tables(state, team, carrier, own_goal_x) -> _Tables:
    key = (id(state), state.tick, carrier.player_id)
    got = _TABLES.get(team.team_id)
    if got is not None and got[0] == key:
        return got[1]
    t = _Tables(state, team, carrier, own_goal_x)
    _TABLES[team.team_id] = (key, t)
    return t
