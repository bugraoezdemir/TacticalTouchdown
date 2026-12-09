"""The API's routes as plain calls, for the game running in the browser.

No server there: the frontend's requests reach handle() in a Web Worker
(frontend/src/engineWorker.ts), which calls the same route functions FastAPI
does and answers with the same status and JSON.

The ladder (v0.1.0, 2026-12-08, Workplan task 6.9, decision D-37 c: "the full game in the browser"): the server's
threads and worker processes have no place here, so
  - the matchday's other games (the league games and every club's training games) go to the sim workers as pickled
    jobs ("ladder", tag, k, job), one Pyodide each (frontend/src/simWorker.ts, app/browser_sim.py), and come back as
    ("ladder", tag, k, result, error); their league results go into the tables as they land;
  - when every game of the matchday is in, the user's included, the learning runs here (tladder.matchday_done);
  - the user's live match runs on the Rust engine in this worker, on this one thread;
  - the whole game (the ladder's state) is what the page keeps in IndexedDB.
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import os
import pickle
import types
import typing

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, ValidationError

from .api.routes import simulation, tournament

LADDER = tournament.LADDER


def _ll():
    from app.ladder import ladder_live as LL
    return LL


# -- the queue to the sim workers -------------------------------------------------------------------------------

# AI fixtures (or ladder games) waiting to go to the sim workers; no threads or processes here.
_specs: list[bytes] = []


def _queue_matchday(season, pending, job) -> None:
    _specs.extend(pickle.dumps(tournament._spec_for(season, f)) for f in pending)


def take_specs() -> list[bytes]:
    """The fixtures to run, once each. The worker asks after every request."""
    taken = list(_specs)
    _specs.clear()
    return taken


# -- saving ------------------------------------------------------------------------------------------------------

# The season (the ladder: the whole game), for the worker to keep in the browser (IndexedDB). A live match is not
# kept: closing the page during one replays that fixture from kick-off.
_changed = False


def _mark() -> None:
    global _changed
    _changed = True


def take_save() -> bytes | None:
    """The game to store, once per change: empty bytes if there is none now, None if nothing changed."""
    global _changed
    if not _changed:
        return None
    _changed = False
    if LADDER:
        L = tournament._ladder
        return b"" if L is None else pickle.dumps(L, protocol=pickle.HIGHEST_PROTOCOL)
    season = tournament._tournament
    return b"" if season is None else pickle.dumps(season)


def restore(data) -> None:
    """Pick a stored game up where it was."""
    if LADDER:
        _restore_ladder(_bytes(data))
        return
    season = pickle.loads(_bytes(data))
    _fill_new_fields(season)
    tournament._tournament = season
    if not season.finished:
        fixture = season.user_fixture(season.current_matchday)
        if fixture is None or fixture.played:
            tournament.begin_matchday(season)


def _fill_new_fields(obj, seen: set[int] | None = None) -> None:
    """Give every field added since the season was saved its default. The
    engine's dataclasses use slots, which unpickle field by field and leave a
    newer field unset: a 0.0.8 season lost TeamTactics.wing_attacks in 0.0.9."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            try:
                value = getattr(obj, f.name)
            except AttributeError:
                if f.default is not dataclasses.MISSING:
                    value = f.default
                elif f.default_factory is not dataclasses.MISSING:
                    value = f.default_factory()
                else:
                    continue
                setattr(obj, f.name, value)
            _fill_new_fields(value, seen)
    elif isinstance(obj, dict):
        for value in obj.values():
            _fill_new_fields(value, seen)
    elif isinstance(obj, (list, tuple, set)):
        for value in obj:
            _fill_new_fields(value, seen)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        for value in vars(obj).values():
            _fill_new_fields(value, seen)


def _bytes(data) -> bytes:
    return data.to_bytes() if hasattr(data, "to_bytes") else data


# -- the ladder --------------------------------------------------------------------------------------------------

_tries: dict = {}            # (tag, k) -> times a game failed on a sim worker
RETRIES = 2


def _set_mode(mode: str) -> None:
    from app.ladder import tladder as TL
    if mode not in ("ladder", "league"):
        raise HTTPException(status_code=400, detail=f"unknown mode {mode!r}: ladder or league")
    TL.MODE = mode
    os.environ["TL_MODE"] = mode


def _ladder_save(L) -> None:
    """In place of ladder_live.save: the state goes to IndexedDB through take_save; the folder (in the worker's
    memory) only holds the game's log."""
    os.makedirs(L["folder"], exist_ok=True)
    _mark()


def _restore_ladder(data: bytes) -> None:
    """The stored game into the folder ladder_live loads from, so the first request picks it up as the server
    would after a restart (load_or_create: widen, the user's tactics, a matchday under way begins again)."""
    L = pickle.loads(data)
    _set_mode(L.get("mode", "ladder"))
    folder = _ll().default_dir()
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "state.pkl"), "wb") as f:
        f.write(data)
    tournament._ladder = None
    tournament._tournament = None


def _tag(L) -> tuple[int, int]:
    return (L["season"], L["pending"]["md"])


def _ladder_begin() -> None:
    """In place of tournament._begin_ladder_matchday: the matchday's plan, and its games not in yet to the sim
    workers (league games, the longest, first)."""
    LL = _ll()
    L = tournament._ladder
    LL.plan_matchday(L)
    p = L["pending"]
    job = tournament._SimJob(matchday=p["md"], total=LL.matchday_total(L))
    todo = [k for k in range(len(p["jobs"])) if k != p["user_k"] and p["res"][k] is None]
    todo.sort(key=lambda k: -(p["jobs"][k][3] or 10 ** 9))
    job.done = len(p["jobs"]) - len(todo) - (1 if p["res"][p["user_k"]] is None else 0)
    tournament._sim_job = job
    tag = _tag(L)
    _specs.extend(pickle.dumps(("ladder", tag, k, p["jobs"][k]), protocol=pickle.HIGHEST_PROTOCOL) for k in todo)
    _ladder_try_finish()


def _ladder_result(tag, k: int, r, err) -> None:
    LL = _ll()
    L = tournament._ladder
    job = tournament._sim_job
    if L is None or L.get("pending") is None or _tag(L) != tuple(tag) or L["pending"]["res"][k] is not None:
        return                                       # a game of an earlier matchday or game
    p = L["pending"]
    if err is not None:
        n = _tries[(tuple(tag), k)] = _tries.get((tuple(tag), k), 0) + 1
        if n <= RETRIES:
            _specs.append(pickle.dumps(("ladder", tag, k, p["jobs"][k]), protocol=pickle.HIGHEST_PROTOCOL))
        elif job is not None:
            job.error = f"game {k} of matchday {p['md']} failed {n} times: {err}"
            job.running = False
        return
    p["res"][k] = r
    mt = p["meta"][k]
    if mt[0] == "league":
        L["tournament"].record(LL._fixture(L, p["md"], mt[1], mt[2]), r["h"]["goals"], r["a"]["goals"])
    if job is not None:
        job.done += 1
    _ladder_try_finish()


def _ladder_try_finish() -> None:
    """Every game of the matchday in, the user's too: the learning (as run_matchday does after its pool)."""
    LL = _ll()
    T, TL = LL._mods()
    L = tournament._ladder
    p = None if L is None else L.get("pending")
    if p is None or any(r is None for r in p["res"]):
        return
    errors = sum(1 for r in p["res"] if r.get("error"))
    TL.matchday_done(L, p, p["res"])
    L["pending"] = None
    LL.save(L)
    LL.log(L, f"season {L['season'] + 1} matchday {p['md']} learned ({len(p['res'])} games, errors {errors})")
    job = tournament._sim_job
    if job is not None:
        job.done = job.total
        job.running = False


def _after_finish_match(result):
    """The user's match is in (finish_user put it into the plan): count it, and learn if it was the last game."""
    job = tournament._sim_job
    if LADDER and job is not None and job.running:
        job.done += 1
        _ladder_try_finish()
    return result


def _new_game(query: dict[str, str], body: str | None):
    """The browser's own route: a new game (body {"mode": "ladder" | "league", "club": name}) from the start minds,
    managed by the chosen club; the game kept so far is replaced."""
    LL = _ll()
    req = json.loads(body) if body else {}
    _set_mode(req.get("mode", "ladder"))
    _specs.clear()
    _tries.clear()
    tournament._ladder = None
    tournament._tournament = None
    tournament._sim_job = None
    simulation._state = None
    folder = LL.default_dir()
    os.makedirs(folder, exist_ok=True)
    try:
        L = LL.create(folder, user=req.get("club") or None)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    with open(os.path.join(folder, "state.pkl"), "wb") as f:   # picked up as a saved game (_ensure_ladder)
        pickle.dump(L, f, protocol=pickle.HIGHEST_PROTOCOL)
    result = tournament.state()
    _mark()
    return result


def _has_game() -> bool:
    return tournament._ladder is not None or os.path.exists(os.path.join(_ll().default_dir(), "state.pkl"))


def _state(query: dict[str, str], body: str | None):
    """The game's state; before the first game the page shows its start screen (404: no game yet), where the server
    would make a Ladder game with Freiburg at once."""
    if not _has_game():
        raise HTTPException(status_code=404, detail="no game yet")
    return tournament.state()


def _start_clubs(query: dict[str, str], body: str | None):
    """The clubs a new game can be managed with, per mode, in their leagues (the start minds' placing)."""
    LL = _ll()
    out = {}
    for mode in ("ladder", "league"):
        clubs = LL.start_clubs(mode)
        out[mode] = [] if clubs is None else [dict(name=n, league=d) for n, d in clubs]
    return out


def _start_match(query: dict[str, str], body: str | None):
    """Before the ladder: the user's match, and the matchday's AI fixtures behind it: they run on the other
    workers during it, so full time leaves little to wait for."""
    tournament.start_match()
    if tournament._sim_job is None or not tournament._sim_job.running:
        tournament.begin_matchday(tournament._require())
    return tournament._to_dto(tournament._require())


def install() -> None:
    """Run matchdays through the sim workers. Called by the engine worker, so that importing this module changes
    nothing on a server."""
    if LADDER:
        LL = _ll()
        tournament._begin_ladder_matchday = _ladder_begin
        LL.save = _ladder_save
        LL._on_rust_thread = lambda fn: fn()          # one thread here: the live Rust match lives on it
    else:
        tournament.start_matchday = _queue_matchday


# -- results from the sim workers --------------------------------------------------------------------------------

def sim_live(home: int, away: int, home_goals: int, away_goals: int, tick: int) -> None:
    job = tournament._sim_job
    if job is not None:
        job.live[(home, away)] = (home_goals, away_goals, tick)


def sim_result(data) -> None:
    """A finished AI fixture or ladder game, from a sim worker."""
    obj = pickle.loads(_bytes(data))
    if isinstance(obj, tuple) and obj and obj[0] == "ladder":
        _, tag, k, r, err = obj
        _ladder_result(tag, k, r, err)
        return
    job = tournament._sim_job
    tournament.record_result(tournament._require(), obj)
    _mark()
    job.done += 1
    _finish_if_done(job)


def sim_failed(error: str) -> None:
    job = tournament._sim_job
    if job is None:
        return
    job.error = error
    if not LADDER:
        job.done += 1
        _finish_if_done(job)


def _finish_if_done(job) -> None:
    if job.done >= job.total:
        job.running = False
        job.live = {}


# -- the routes --------------------------------------------------------------------------------------------------

def _routes() -> dict:
    """(method, path) -> the route function, from the same routers the server mounts (app/main.py)."""
    table = {}
    for prefix, router in (("/simulate", simulation.router), ("/tournament", tournament.router)):
        for r in router.routes:
            for m in r.methods:
                table[(m, prefix + r.path)] = r.endpoint
    return table


ROUTES = _routes()
OWN = {("POST", "/tournament/new-game"): _new_game}
if LADDER:
    OWN[("GET", "/tournament/state")] = _state
    OWN[("GET", "/tournament/start-clubs")] = _start_clubs
if not LADDER:
    OWN[("POST", "/tournament/start-match")] = _start_match
AFTER = {("POST", "/tournament/finish-match"): _after_finish_match}


def _convert(text: str, kind):
    args = [a for a in typing.get_args(kind) if a is not type(None)]
    if typing.get_origin(kind) in (typing.Union, types.UnionType) and args:
        kind = args[0]
    if kind in (int, float, bool):
        return kind(text) if kind is not bool else text.lower() in ("1", "true", "yes")
    return text


def _call(fn, query: dict[str, str], body: str | None):
    """The route as FastAPI calls it: a pydantic parameter from the body, the others from the query."""
    try:
        hints = typing.get_type_hints(fn)
    except Exception:
        hints = {}
    kwargs = {}
    for name in inspect.signature(fn).parameters:
        kind = hints.get(name, str)
        if inspect.isclass(kind) and issubclass(kind, BaseModel):
            kwargs[name] = kind.model_validate_json(body or "{}")
        elif name in query:
            kwargs[name] = _convert(query[name], kind)
    return fn(**kwargs)


def handle(method: str, path: str, query: dict[str, str], body: str | None) -> tuple[int, str]:
    """(status, JSON text) for one request, as the server would answer it."""
    query = dict(query)
    own = OWN.get((method, path))
    route = ROUTES.get((method, path))
    if own is None and route is None:
        return 404, _detail("Not Found")
    # Before the first game, the season's pages wait for the start screen: on a server they would make a Ladder
    # game with Freiburg at once.
    if LADDER and own is None and path.startswith("/tournament/") and not _has_game():
        return 404, _detail("no game yet")
    try:
        result = own(query, body) if own is not None else _call(route, query, body)
        after = AFTER.get((method, path))
        if after is not None:
            result = after(result)
    except HTTPException as e:
        return e.status_code, _detail(str(e.detail))
    except ValidationError as e:
        return 422, _detail(str(e))
    # A change to the user's side, its tactics or the game is stored too.
    if method == "POST" and (path.startswith("/tournament/") or path == "/simulate/tactics"):
        _mark()
    if isinstance(result, BaseModel):
        return 200, result.model_dump_json()
    return 200, json.dumps(jsonable_encoder(result))


def _detail(text: str) -> str:
    return json.dumps({"detail": text})
