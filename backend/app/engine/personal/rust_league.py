"""A league match played by the Rust engine, recorded as before (WP11 task 11.6, 2026-11-30).

The default since 2026-11-30 (FB_LEAGUE_RUST=0 plays the Python engine): league.play_job hands the match to the Rust engine (backend/fb_engine, the same game bit for bit:
fb_engine/parity/check_league_rec.py). Everything around the match stays in Python and unchanged: the match is
built (league.build_from_job), the Recorder (recorder.py) attaches to that Python state, and after every tick

  1. the recorder's hooks: what the Rust engine logged during the tick -- every carrier decision (the candidates as
     they stand after it, the one played) and every defender's choice -- is handed to the Recorder in order, as the
     hooks recorder.install puts on the Python engine would have;
  2. the Python state is put in step with the Rust match (`sync`: everything the Recorder reads -- the clock and
     score, the ball, every player's motion and touch, the sides' directions, the team statistics);
  3. Recorder.after_tick(state), as before.

At full time the whole statistics come over (the table reads them). A trials snapshot (every trials.SNAP_EVERY ticks)
needs the whole state: it is loaded from the Rust match (app/engine/state_io.load_into).

The Rust engine has the league's game only: it refuses any other engine switch (FB_*) and PL_HALF_TICKS.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

LEAGUE_ENV = {"FB_INERTIA": "1", "FB_GRIP": "1", "FB_RUST": "1"}
# FB_* settings that are not engine switches: the league's own (folder, workers, page, the tournament's tactics
# drawing) and the strict mind check of the tests. Any other FB_* setting changes the game and is refused.
NOT_ENGINE = ("FB_LEAGUE_RUST", "FB_ARENA_RUST", "FB_PERSONAL", "FB_PERSONAL_DIR", "FB_PERSONAL_WORKERS",
              "FB_PERSONAL_PAGE", "FB_TOURNEY_VARIED", "FB_TOURNEY_REACTIVE", "FB_MIND_STRICT")
_ST: dict = {}


def on() -> bool:
    """The league plays on the Rust engine unless FB_LEAGUE_RUST=0 (since 2026-11-30, the user's word)."""
    return os.environ.get("FB_LEAGUE_RUST", "1") != "0"


def ready():
    """fb_engine and the state bridge for this process; refuses what the Rust engine cannot play."""
    if _ST:
        return _ST["fe"], _ST["io"]
    other = sorted(k for k, v in os.environ.items()
                   if k.startswith("FB_") and k not in NOT_ENGINE and LEAGUE_ENV.get(k) != v)
    missing = [k for k in LEAGUE_ENV if os.environ.get(k) != LEAGUE_ENV[k]]
    if other or missing or os.environ.get("PL_HALF_TICKS"):
        raise RuntimeError(f"the league's Rust engine plays the league's game only ({LEAGUE_ENV}); set differently "
                           f"here: {other + missing + (['PL_HALF_TICKS'] if os.environ.get('PL_HALF_TICKS') else [])}; "
                           "FB_LEAGUE_RUST=0 plays the Python engine")
    from ..decisions import off_ball
    from .. import dice2, luck
    if off_ball.SMOOTH_PACE or dice2.ON or luck.KEYED:
        raise RuntimeError("the league's Rust engine: smooth pace, dice 2 or keyed luck is on, not the league's game; "
                           "FB_LEAGUE_RUST=0 plays the Python engine")
    import fb_engine as fe
    from .. import state_io as io
    from .. import kinematics as K
    from ..decisions import mind as M
    K.grip_table()
    fe.k_set_grip_table(K._grip_np_flat)
    fe.set_gene_range(float(M.GENE_MIN), float(M.GENE_MAX))
    _ST.update(fe=fe, io=io)
    return fe, io


def _v(x):
    return np.array((float(x[0]), float(x[1])))


def sync(state, frame):
    """Put the Python state in step with the Rust match's frame (what the Recorder reads)."""
    (tick, half, finished, hs, as_, pause, kickoff, pending, hdir, adir), ball, players, (hst, ast) = frame
    state.tick, state.half, state.finished = tick, half, finished
    state.home_score, state.away_score = hs, as_
    state.restart_pause, state.kickoff_pending = pause, kickoff
    state.pending_places = True if pending else None          # the Recorder only asks whether there are any
    state.home_team.direction, state.away_team.direction = hdir, adir
    pos, vel, (h, vz, curl), bstate, owner, struck, receiver, target, shooter = ball
    b = state.ball
    b.pos, b.velocity, b.height, b.vz, b.curl, b.state = _v(pos), _v(vel), h, vz, curl, bstate
    b.owner_id, b.struck_tick, b.intended_receiver_id, b.last_shooter_id = owner, struck, receiver, shooter
    b.pass_target = None if target is None else _v(target)
    for pid, p_pos, p_vel, face, has, (fts, fth, hold), assigned, speed in players:
        p = state.get_player(pid)
        p.pos, p.velocity, p.facing, p.has_ball = _v(p_pos), _v(p_vel), None if face is None else _v(face), has
        p.first_touch_speed, p.first_touch_height, p.hold_ticks = fts, fth, hold
        p.assigned_pos, p.speed = _v(assigned), speed
    for st, d in ((state.stats.home, hst), (state.stats.away, ast)):
        for k, x in d.items():
            setattr(st, k, x)


def full_stats(state, canon):
    """The whole match statistics from the Rust match (at full time: the table reads them)."""
    from ..models import PlayerStats
    sd = canon["stats"]
    for st, d in ((state.stats.home, sd["home"]), (state.stats.away, sd["away"])):
        for k, x in d.items():
            setattr(st, k, x)
    for name in ("home_players", "away_players"):
        setattr(state.stats, name, {int(slot): PlayerStats(**d) for slot, d in sd[name]})
    state.home_score, state.away_score = canon["home_score"], canon["away_score"]


def feed(rec, state, decisions, defs):
    """The Recorder's hooks, from the Rust engine's log of the tick (recorder.install's decide and dhook)."""
    from . import recorder as R
    for tick, pid, rows, picked in decisions:
        cands = [SimpleNamespace(kind=k, target=(tx, ty), speed=sp, vz=vz, curl=curl, utility=u)
                 for k, tx, ty, sp, vz, curl, u in rows]
        best = cands[picked] if picked is not None else None
        rec.on_decision(cands, best, state.get_player(pid), SimpleNamespace(tick=tick))
    for tick, pid, kind, opp in defs:
        rec.def_choice[pid] = (tick, R.DEF_KINDS.get(kind, 9), opp)


def play(state, rec, max_ticks, snaps=None, snap_every=None, snapshot=None):
    """Play the built match `state` in Rust to full time (or max_ticks), the Recorder fed as before; returns ticks."""
    fe, io = ready()
    m = fe.Match("league", io.export(state))
    m.record(True)
    n = 0
    while not state.finished and n < max_ticks:
        m.play(1)
        decisions, defs = m.take_records()
        feed(rec, state, decisions, defs)
        sync(state, m.frame())
        rec.after_tick(state)
        n += 1
        if snaps is not None and state.tick % snap_every == 0 and not state.finished:
            snaps.append(snapshot(io.load_into(state, m.state())))
    full_stats(state, m.state())
    return n
