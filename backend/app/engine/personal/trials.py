"""Trials by replayed moments (WP10 v2, 2026-11-20).

A player's candidate mind is judged on moments of his side's own matches: every SNAP_EVERY ticks a match keeps a
snapshot of itself (a pickled GameState, a few tens of KB). A trial replays moments where the player was near the
ball for HORIZON ticks twice, once with his current mind and once with the candidate, everything else identical,
and compares what his side gained (its value-based credits minus the opponent's, shots included). Where his mind
makes no difference the two replays stay identical and add no noise; only the moments his decision changes count.

Measured on 2026-11-20 (scratch/personal/measure_*.py): a whole match parts within seconds once a mind differs, so
whole-match trials would need hundreds of matches a side; replayed moments are exact until the decision.
"""
import glob
import math
import os
import pickle
import random

import numpy as np

SNAP_EVERY = 150          # ticks between snapshots (5 s)
HORIZON = 450             # ticks a replay runs (15 s)
NEAR = 25.0               # m: a moment counts for a player within this distance of the ball
MOMENTS = 40              # moments a trial replays (at most)
ACCEPT_T = 1.0            # keep the candidate if its mean gain > 0 and mean / SE >= this
MIN_PARTED = 4            # ... and at least this many moments actually parted


def _env():
    os.environ.setdefault("FB_INERTIA", "1")
    os.environ.setdefault("FB_GRIP", "1")
    os.environ.setdefault("FB_RUST", "1")
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        except Exception:
            pass


def snapshot(state):
    """(tick, pickled state, distance to the ball of every player: [home 11, away 11])."""
    ball = np.asarray(state.ball.pos[:2], float)
    near = [round(float(np.linalg.norm(np.asarray(p.pos, float)[:2] - ball)), 1)
            for p in state.home_team.players + state.away_team.players]
    return state.tick, pickle.dumps(state), near


def save_snapshots(path, meta, snaps):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(dict(meta=meta, snaps=snaps), f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def team_moments(folder, seasons, team_id):
    """Every kept moment of a side's matches in the given seasons: (match key, tick, his side 0 home / 1 away,
    the 22 distances to the ball, the pickled state)."""
    out = []
    for s in seasons:
        for path in sorted(glob.glob(os.path.join(folder, "snaps", f"s{s:04d}", "*.pkl"))):
            if f"_{team_id:02d}" not in os.path.basename(path)[:-4][-6:]:     # ..._HH_AA.pkl
                continue
            try:
                d = pickle.load(open(path, "rb"))
            except Exception:
                continue
            m = d["meta"]
            if team_id not in (m["home_id"], m["away_id"]):
                continue
            side = 0 if m["home_id"] == team_id else 1
            out.extend((m["key"], tk, side, near, blob) for tk, blob, near in d["snaps"])
    return out


def moments_for(moments, slot, k, rng):
    """Up to k of a side's moments with the player (slot) within NEAR m of the ball: (key, tick, side, state)."""
    cands = [(key, tk, side, blob) for key, tk, side, near, blob in moments if near[side * 11 + slot] <= NEAR]
    rng.shuffle(cands)
    return cands[:k]


def replay_pair(blob, side, slot, current, candidate, horizon=HORIZON):
    """Replay one moment with the player's current mind and with the candidate. Returns his side's gain from the
    candidate (credits for minus against, and xG for minus against) and whether the two replays parted."""
    _env()
    from ..decisions import mind as M
    from ..game_loop import tick
    from .recorder import Recorder
    out = []
    for genes in (current, candidate):
        s = pickle.loads(blob)
        team = s.home_team if side == 0 else s.away_team
        team.players[slot].mind = M.make(genes) if genes else None
        rec = Recorder.attach(s)
        for _ in range(horizon):
            if s.finished:
                break
            tick(s)
            rec.after_tick(s)
        r = rec.finish(s, full_time=False)
        sign = 1 if side == 0 else -1
        out.append((sign * (sum(r["credit"][0]) - sum(r["credit"][1])), sign * (r["xg"][0] - r["xg"][1]),
                    [tuple(np.round(np.asarray(p.pos, float), 4)) for p in s.home_team.players + s.away_team.players]))
    (c0, x0, p0), (c1, x1, p1) = out
    return dict(gain=c1 - c0, gain_xg=x1 - x0, parted=p0 != p1)


def decide(results):
    """Keep or drop a candidate from its replays."""
    g = np.array([r["gain"] for r in results], float)
    parted = int(sum(r["parted"] for r in results))
    if len(g) < 2:
        return dict(keep=False, mean=0.0, se=0.0, t=0.0, n=len(g), parted=parted)
    mean, se = float(g.mean()), float(g.std(ddof=1) / math.sqrt(len(g)))
    t = mean / se if se > 0 else 0.0
    keep = mean > 0 and t >= ACCEPT_T and parted >= MIN_PARTED
    return dict(keep=bool(keep), mean=mean, se=se, t=t, n=len(g), parted=parted)
