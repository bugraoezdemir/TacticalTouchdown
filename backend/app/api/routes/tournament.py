"""
Tournament routes.

The season owns the tactics; a match borrows them. Two rules follow, and both
are enforced here rather than in the engine:

  * Starting the user's match builds a GameState FROM the stored tactics.
  * Finishing it writes whatever the user changed back to the store, so a
    season is a tuning arc rather than 14 unrelated games.

The user's live match is held by the simulation router, which already owns a
single `_state`. This router drives that same slot so the existing /simulate
endpoints -- tick, tactics, stats -- keep working unchanged for a tournament
match.
"""
from __future__ import annotations

import threading
from dataclasses import replace

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...db.schemas import (
    DivisionDTO,
    FixtureDTO,
    SeasonDTO,
    SliderChangeDTO,
    SquadPlayerDTO,
    PlayerStatsDTO,
    TournamentPlayerBiasDTO,
    MatchStatsDTO,
    SimJobDTO,
    StrategyDTO,
    StrategyUpdate,
    TeamStatsDTO,
    TableRowDTO,
    TournamentCreate,
    TournamentDTO,
    TournamentTacticsUpdate,
    TournamentTeamDTO,
)
from ...engine.formations import FORMATIONS, SQUAD_SIZE, apply_formation
from ...engine.headless import MatchResult, MatchSpec, iter_simulated, live_score_map
from ...engine.kits import kits_for
from ...engine.tournament import (
    REACTIVE,
    TEAM_COUNT,
    PLAYER_BIAS_FIELDS,
    Fixture,
    Tournament,
    capture_player_biases,
    create_tournament,
    place_slot,
    set_run,
    clear_run,
    reset_runs,
    reset_slots,
    squad_of,
)
from ...engine.constants import PLAYER_BASE_SPEED, PLAYER_SPEED_SCALE
from . import simulation

router = APIRouter()

_tournament: Tournament | None = None
# The fixture whose match is currently loaded into the simulation router.
_live_fixture: Fixture | None = None
# The user's fixture last loaded, kept after full time: the Match tab still
# shows that match, and its sliders are the user's tactics for the next one.
_shown_fixture: Fixture | None = None


class _SimJob:
    """A matchday's AI fixtures, simulated off the request thread.

    Advance used to run `simulate_many` inline, so the HTTP request -- and with
    it the whole UI -- blocked for the ~2.7 minutes a matchday takes. Here the
    work happens on a background thread that owns a process pool, and the
    request returns immediately; the client polls /state to watch scores land.

    The lock guards `done`/`error` only. Results are written into the
    Tournament from the worker thread, which is safe because FastAPI's sync
    endpoints run in a threadpool and every mutation here is a whole-object
    assignment on a distinct fixture -- no two matches touch the same one.
    """

    def __init__(self, matchday: int, total: int) -> None:
        self.matchday = matchday
        self.total = total
        self.done = 0
        self.error: str | None = None
        self.running = True
        self.lock = threading.Lock()
        # (home_id, away_id) -> (home_goals, away_goals, tick), written by the
        # worker processes as goals go in and read by /state.
        self.live: dict = {}

    def dto(self) -> SimJobDTO:
        with self.lock:
            return SimJobDTO(
                running=self.running,
                matchday=self.matchday,
                done=self.done,
                total=self.total,
                error=self.error,
            )


_sim_job: _SimJob | None = None

# -- Personal minds (WP10; app/engine/personal) --------------------------------
# FB_PERSONAL=1: the league is the personal-minds state on disk (FB_PERSONAL_DIR), shared with the headless run
# (scratch/personal/run_headless.py; never both at once). Every match, the user's live one too, is recorded and
# credited; every change to Freiburg's tactics is logged; the season's end is the personal one.
import os as _os

PERSONAL = _os.environ.get("FB_PERSONAL", "0") == "1"
PERSONAL_WORKERS = int(_os.environ.get("FB_PERSONAL_WORKERS", "4"))
_personal: dict | None = None
_live_job: dict | None = None
_live_rec = None
_save_lock = threading.Lock()


# -- The playable training ladder (FB_LADDER=1, 2026-11-30; app/ladder/ladder_live.py) ---------------------------
# 24 clubs in 4 leagues of 6 whose minds learn in training between matchdays and in league games; the user manages
# Freiburg's tactics. The ladder's state replaces the personal league's; every branch below is for this mode only.
LADDER = _os.environ.get("FB_LADDER", "0") == "1"
_ladder: dict | None = None


def _ll():
    from app.ladder import ladder_live as LL
    return LL


def _ensure_ladder() -> None:
    global _tournament, _ladder, _sim_job
    if _ladder is not None:
        return
    LL = _ll()
    _ladder = LL.load_or_create()
    _tournament = _ladder["tournament"]
    simulation.after_tick = _after_live_tick
    if _os.environ.get("FB_LIVE_RUST") == "1":      # the user's match on the Rust engine (2026-12-06)
        simulation.live_tick = LL.live_tick
    if LL.needs_start_judgement(_ladder):            # every club against the engine before the first match
        _sim_job = _SimJob(matchday=0, total=LL.busy_total(_ladder))
        threading.Thread(target=LL.run_judgement, args=(_ladder, "start", _save_lock, _sim_job, _job_over(_sim_job)),
                         daemon=True).start()
    elif _ladder.get("pending") is not None:         # a matchday was under way when the server stopped
        _begin_ladder_matchday()


def _job_over(job):
    def over():
        with job.lock:
            job.running = False
    return over


def _begin_ladder_matchday() -> None:
    global _sim_job
    LL = _ll()
    with _save_lock:
        LL.plan_matchday(_ladder)
        total = LL.matchday_total(_ladder)
    _sim_job = _SimJob(matchday=_ladder["pending"]["md"], total=total)
    threading.Thread(target=LL.run_matchday, args=(_ladder, _save_lock, _sim_job, _job_over(_sim_job)),
                     daemon=True).start()


def _ensure_personal() -> None:
    global _tournament, _personal
    if LADDER:
        _ensure_ladder()
        return
    if not PERSONAL or _personal is not None:
        return
    from ...engine.personal import league as PL
    folder = PL.default_dir()
    if not PL.lock(folder, "live"):
        raise HTTPException(status_code=409, detail="The league is being played headlessly; stop that first")
    _personal = PL.load_or_create(folder)
    _tournament = _personal["tournament"]
    simulation.after_tick = _after_live_tick
    import time as _time
    PL.log(folder, f"[{_time.strftime('%Y-%m-%d %H:%M')}] live (the game) from season {_tournament.season}, "
                   f"matchday {_tournament.current_matchday}")
    # Opened on a matchday whose user match is already played: its other fixtures start now (as browser.restore).
    if not _tournament.finished:
        mine = _tournament.user_fixture(_tournament.current_matchday)
        if mine is None or mine.played:
            begin_matchday(_tournament)


def _save_personal() -> None:
    if _personal is None:
        return
    from ...engine.personal import league as PL
    with _save_lock:
        PL.save(_personal)


def _log_tactics(source: str) -> None:
    if _personal is None:
        return
    from ...engine.personal import league as PL
    if PL.log_tactics(_personal, source):
        _save_personal()


def build_live(tournament: Tournament, fixture: Fixture):
    """The user's match as the season builds it; in personal mode with every player's name and mind, and a
    recorder following it (a rebuild for Reset starts the recording again)."""
    global _live_job, _live_rec
    if LADDER and _ladder is not None:
        with _save_lock:
            return _ll().live_state(_ladder, fixture)
    state = tournament.build_match(fixture)
    if PERSONAL and _personal is not None:
        from ...engine.personal import league as PL
        from ...engine.personal.recorder import Recorder
        PL.apply_personal(state, _personal, fixture.home_id, fixture.away_id)
        if _live_rec is not None:
            _live_rec.detach()
        _live_job = PL.job_for(_personal, fixture)
        _live_rec = Recorder.attach(state)
    return state


def _after_live_tick(state) -> None:
    if LADDER:
        _ll().after_tick(state)
        return
    if _live_rec is not None and _live_rec.state_id == id(state):
        _live_rec.after_tick(state)


def _require() -> Tournament:
    _ensure_personal()
    if _tournament is None:
        raise HTTPException(status_code=400, detail="No tournament; call /create")
    return _tournament


@router.post("/create", response_model=TournamentDTO)
def create(body: TournamentCreate) -> TournamentDTO:
    global _tournament, _live_fixture, _shown_fixture
    if PERSONAL or LADDER:           # the league on disk; nothing to create
        return _to_dto(_require())
    if not 0 <= body.user_team_index < TEAM_COUNT:
        raise HTTPException(
            status_code=400, detail=f"user_team_index must be 0-{TEAM_COUNT - 1}"
        )
    _tournament = create_tournament(
        seed=body.seed, user_team_index=body.user_team_index
    )
    _live_fixture = _shown_fixture = None
    return _to_dto(_tournament)


@router.post("/reset")
def reset() -> dict[str, bool]:
    """Forget the season. A matchday still running finishes unseen."""
    global _tournament, _live_fixture, _sim_job, _shown_fixture
    if PERSONAL or LADDER:           # the evolution is never thrown away from the page
        _live_fixture = _shown_fixture = None
        return {"ok": True}
    _tournament = _live_fixture = _sim_job = _shown_fixture = None
    return {"ok": True}


@router.get("/state", response_model=TournamentDTO)
def state() -> TournamentDTO:
    return _to_dto(_require())


@router.post("/strategy", response_model=TournamentDTO)
def set_strategy(update: StrategyUpdate) -> TournamentDTO:
    """The ladder only (2026-12-03): set the user's club's strategy weights, used by its learning from the next
    training and league games on; saved with the ladder."""
    tournament = _require()
    if not LADDER or _ladder is None:
        raise HTTPException(status_code=400, detail="Strategy exists only in the training ladder")
    if update.team_id != tournament.user_team_id:
        raise HTTPException(status_code=400, detail="Only your own club's strategy is yours to set")
    LL = _ll()
    with _save_lock:
        try:
            LL.set_strategy(_ladder, update.weights)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        LL.save(_ladder)
    return _to_dto(tournament)


@router.post("/tactics", response_model=TournamentDTO)
def set_tactics(update: TournamentTacticsUpdate) -> TournamentDTO:
    """Change a team's STORED tactics. Persists for the rest of the season."""
    tournament = _require()
    try:
        team = tournament.team(update.team_id)
    except KeyError:
        raise HTTPException(
            status_code=404, detail=f"No team {update.team_id}"
        ) from None
    if LADDER and update.team_id != tournament.user_team_id:
        raise HTTPException(status_code=400, detail="In the ladder only your own club's tactics are yours to set")

    tactics = team.tactics
    for field in (
        "shoot", "pass_", "dribble", "pressing", "roaming", "offensiveness",
        "direct", "one_two", "attack_call", "pass_range", "breadth", "compactness",
        "possession", "crossing", "lofted", "risk", "tempo", "press_aggression",
        "man_marking", "wing_attacks", "defensive_depth", "offensive_depth",
    ):
        value = getattr(update, field)
        if value is not None:
            setattr(tactics, field, value)
    if update.formation is not None:
        if update.formation not in FORMATIONS:
            raise HTTPException(
                status_code=400, detail=f"Unknown formation {update.formation!r}"
            )
        if update.formation != tactics.formation:
            tactics.custom_slots = ()   # they belonged to the old shape
            tactics.custom_runs = ()
        tactics.formation = update.formation

    # Custom formation: one player moved, or all put back.
    if update.reset_slots:
        reset_slots(team)
    if update.move_slot is not None:
        try:
            place_slot(team, update.move_slot.slot, update.move_slot.x, update.move_slot.y)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    # Runs (the Team page's arrows).
    if update.reset_runs:
        reset_runs(team)
    if update.clear_run is not None:
        clear_run(team, update.clear_run)
    if update.set_run is not None:
        try:
            set_run(team, update.set_run.slot, update.set_run.x, update.set_run.y)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    # Per-player overrides persist alongside the team sliders. A slot sent with
    # every value None clears it, which is why the entry is dropped rather than
    # stored empty.
    for entry in update.players:
        if not 0 <= entry.slot < SQUAD_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Slot {entry.slot} is outside the squad (0-{SQUAD_SIZE - 1})",
            )
        values = {
            name: getattr(entry, name)
            for name in PLAYER_BIAS_FIELDS
            if getattr(entry, name) is not None
        }
        if values:
            team.preset.player_biases[entry.slot] = values
        else:
            team.preset.player_biases.pop(entry.slot, None)

    # If this team is playing right now, the live match should reflect the
    # change immediately -- the user expects a slider to bite mid-match.
    _push_tactics_to_live_match(tournament, update.team_id)
    if update.team_id == tournament.user_team_id:
        _log_tactics("team page")
    return _to_dto(tournament)


@router.post("/start-match", response_model=TournamentDTO)
def start_match() -> TournamentDTO:
    """Load the user's fixture for the current matchday into the live sim."""
    global _live_fixture
    tournament = _require()
    if tournament.finished:
        raise HTTPException(status_code=400, detail="Season is over")
    fixture = tournament.user_fixture(tournament.current_matchday)
    if fixture is None or fixture.played:
        raise HTTPException(
            status_code=400, detail="No unplayed user fixture on this matchday"
        )
    if LADDER:
        # The matchday's plan first (the minds with the learning's variants); the rest of the matchday runs behind
        # the user's match. Not while the last one is still training, learning or being judged.
        if _sim_job is not None and _sim_job.dto().running and _sim_job.matchday != tournament.current_matchday:
            raise HTTPException(status_code=409, detail="The clubs are still training (or being judged); "
                                                        "watch the progress and try again when it is done")
        if _sim_job is None or not _sim_job.dto().running:
            _begin_ladder_matchday()
    simulation._state = build_live(tournament, fixture)
    # The opponent's manager reacts; the user's side does not, because those
    # sliders belong to the user and the tactics panel owns them.
    #
    # TWO ID SPACES. Tournament teams are 1-18; a live GameState always has
    # home=1 and away=2. Passing the tournament id straight through exempted
    # whichever LIVE side happened to share that number -- so on a matchday
    # where the user played away, their own team reacted and the opponent did
    # not. Resolve through the fixture instead.
    opponent_id = (
        fixture.away_id
        if fixture.home_id == tournament.user_team_id
        else fixture.home_id
    )
    opponent = tournament.team(opponent_id)
    simulation.attach_manager(
        simulation._state,
        _live_user_team_id(tournament, fixture),
        opponent_biases={
            slot: dict(v) for slot, v in opponent.preset.player_biases.items()
        },
        opponent_is_home=fixture.home_id == opponent_id,
        reactive=REACTIVE,
    )
    global _shown_fixture
    _live_fixture = _shown_fixture = fixture
    # Personal minds: the matchday's other fixtures run behind the user's match, as in the browser game
    # (app/browser.py _start_match), so full time leaves little or nothing to wait for.
    if PERSONAL and (_sim_job is None or not _sim_job.dto().running):
        begin_matchday(tournament)
    return _to_dto(tournament)


@router.post("/finish-match", response_model=TournamentDTO)
def finish_match() -> TournamentDTO:
    """Record the live match's score and persist the user's tactics.

    Deliberately requires the match to be FINISHED: recording a score at an
    arbitrary tick would let a losing position be abandoned.
    """
    global _live_fixture
    tournament = _require()
    if _live_fixture is None or simulation._state is None:
        raise HTTPException(status_code=400, detail="No live match")
    if not simulation._state.finished:
        raise HTTPException(status_code=400, detail="Match is not finished")

    live = simulation._state
    tournament.record(
        _live_fixture, live.home_score, live.away_score, live.stats
    )
    # Persist whatever the user tuned during the match: tactics belong to the
    # team, and the user asked for changes to carry forward.
    user = tournament.team(tournament.user_team_id)
    played_as = (
        live.home_team if _live_fixture.home_id == user.team_id else live.away_team
    )
    user.preset.tactics = replace(played_as.tactics)
    # Per-player overrides are part of the same tuning arc as the team sliders,
    # so they persist too -- otherwise a slider set mid-match survives and a
    # player override silently does not.
    user.preset.player_biases = capture_player_biases(played_as)
    global _live_rec
    if LADDER and _ladder is not None:
        with _save_lock:
            _ll().finish_user(_ladder, live)
            _ll().sync_user(_ladder)
    if PERSONAL and _live_rec is not None and _live_job is not None:
        from ...engine.personal import league as PL
        result = PL.finish_match(_live_job, live, _live_rec, source="live")
        _live_rec = None
        with _save_lock:
            PL.record(_personal, result)
        _log_tactics("match")
        _save_personal()
    _live_fixture = None
    return _to_dto(tournament)


@router.post("/next-season", response_model=TournamentDTO)
def next_season() -> TournamentDTO:
    """Promote, relegate, change the lower leagues' tactics by the ladder's
    rules, and draw the new season's fixtures. Only once every match of this season is played."""
    global _live_fixture
    tournament = _require()
    if not tournament.finished:
        raise HTTPException(status_code=400, detail="The season is not over yet")
    if _sim_job is not None and _sim_job.dto().running:
        raise HTTPException(status_code=409, detail="A matchday is still simulating")
    if LADDER:
        with _save_lock:
            try:
                _ll().next_season(_ladder)
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from None
    elif PERSONAL:
        from ...engine.personal import league as PL
        with _save_lock:
            PL.season_end(_personal)
        _save_personal()
    else:
        tournament.start_next_season()
    _live_fixture = None
    return _to_dto(tournament)


@router.post("/advance", response_model=TournamentDTO)
def advance() -> TournamentDTO:
    """Kick off this matchday's AI fixtures and return IMMEDIATELY.

    Blocked while the user's own fixture is unplayed, so the season cannot run
    away from them. Progress is reported on the TournamentDTO's `sim_job`, and
    results appear in the fixture list as each match finishes.
    """
    tournament = _require()
    if LADDER:
        raise HTTPException(status_code=400, detail="In the ladder the matchday runs behind your own match: "
                                                    "play your match")
    if tournament.finished:
        raise HTTPException(status_code=400, detail="Season is over")
    if _sim_job is not None and _sim_job.dto().running:
        raise HTTPException(status_code=409, detail="A matchday is already simulating")

    matchday = tournament.current_matchday
    user_fixture = tournament.user_fixture(matchday)
    if user_fixture is not None and not user_fixture.played:
        raise HTTPException(
            status_code=400,
            detail="Play your match for this matchday first",
        )

    begin_matchday(tournament)
    return _to_dto(tournament)


def begin_matchday(tournament: Tournament) -> None:
    """Start the current matchday's unplayed AI fixtures, if it has any."""
    global _sim_job
    matchday = tournament.current_matchday
    pending = [f for f in tournament.ai_fixtures(matchday) if not f.played]
    if pending:
        _sim_job = _SimJob(matchday=matchday, total=len(pending))
        start_matchday(tournament, pending, _sim_job)


def _start_on_a_thread(
    tournament: Tournament, pending: list[Fixture], job: _SimJob
) -> None:
    threading.Thread(
        target=_run_matchday, args=(tournament, pending, job), daemon=True
    ).start()


# How a matchday's fixtures get run. The browser build has no threads or
# processes and replaces this (app.browser).
start_matchday = _start_on_a_thread


def record_result(tournament: Tournament, result: MatchResult) -> None:
    """Write a finished AI fixture into the season."""
    fixture = next(
        (f for f in tournament.fixtures_for(result.matchday)
         if (f.home_id, f.away_id) == (result.home_id, result.away_id)),
        None,
    )
    if fixture is None:
        return
    tournament.record(fixture, result.home_goals, result.away_goals, result.stats)
    # Persist what the rules changed. Both sides are AI here, so both develop
    # across the season.
    tournament.team(result.home_id).preset.player_biases = {
        slot: dict(v) for slot, v in result.home_player_biases.items()
    }
    tournament.team(result.away_id).preset.player_biases = {
        slot: dict(v) for slot, v in result.away_player_biases.items()
    }


def _run_matchday(
    tournament: Tournament, pending: list[Fixture], job: _SimJob
) -> None:
    """Background worker: simulate the fixtures and record them as they land."""
    if PERSONAL:
        _run_matchday_personal(tournament, pending, job)
        return
    manager = None
    try:
        specs = [_spec_for(tournament, f) for f in pending]
        manager, live = live_score_map()
        with job.lock:
            job.live = live
        # Explicit rather than relying on the default: rival managers reacting
        # in-match is a behavioural choice, and it should be visible at the
        # call site rather than buried in a signature.
        for result in iter_simulated(specs, live=live, reactive=REACTIVE):
            record_result(tournament, result)
            with job.lock:
                job.done += 1
    except Exception as exc:  # surfaced to the user rather than lost in a thread
        with job.lock:
            job.error = str(exc)
    finally:
        with job.lock:
            job.running = False
            job.live = {}
        if manager is not None:
            manager.shutdown()


def _run_matchday_personal(tournament: Tournament, pending: list[Fixture], job: _SimJob) -> None:
    """Personal minds: the matchday's other fixtures through the same recorded, credited runner as headless."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from ...engine.personal import league as PL
    try:
        with _save_lock:
            jobs = [PL.job_for(_personal, f) for f in pending]
        with ProcessPoolExecutor(max_workers=PERSONAL_WORKERS, mp_context=mp.get_context("spawn"),
                                 max_tasks_per_child=1) as pool:
            for fut in as_completed([pool.submit(PL.play_job, j) for j in jobs]):
                result = fut.result()
                with _save_lock:
                    PL.record(_personal, result)
                    PL.save(_personal)
                with job.lock:
                    job.done += 1
        # version 2: the matchday's trials (on the moments of its finished matches), before the matchday counts as done
        with _save_lock:
            plan = PL.trial_plan(_personal, job.matchday)
        if plan:
            with ProcessPoolExecutor(max_workers=PERSONAL_WORKERS, mp_context=mp.get_context("spawn"),
                                     max_tasks_per_child=None) as pool:
                res = PL.replay_trials(plan, pool)
            with _save_lock:
                PL.apply_trials(_personal, plan, res)
                PL.save(_personal)
    except Exception as exc:
        with job.lock:
            job.error = str(exc)
    finally:
        with job.lock:
            job.running = False
            job.live = {}


def _live_user_team_id(tournament: Tournament, fixture: Fixture) -> int:
    """The user's team id IN THE LIVE MATCH (home=1 / away=2).

    `tournament.user_team_id` is a season-long id in 1-18 and means nothing to a
    GameState, whose sides are rebuilt per fixture. Comparing the two directly
    is only correct by coincidence when the numbers happen to match.
    """
    state = simulation._state
    assert state is not None
    if fixture.home_id == tournament.user_team_id:
        return state.home_team.team_id
    return state.away_team.team_id


def _spec_for(tournament: Tournament, fixture: Fixture) -> MatchSpec:
    home = tournament.team(fixture.home_id)
    away = tournament.team(fixture.away_id)
    return MatchSpec(
        match_id=f"md{fixture.matchday}-{home.name}-v-{away.name}",
        seed=tournament.match_seed(fixture),
        home_name=home.name,
        away_name=away.name,
        home_tactics=replace(home.tactics),
        away_tactics=replace(away.tactics),
        matchday=fixture.matchday,
        home_id=fixture.home_id,
        away_id=fixture.away_id,
        # Each side thinks with its own frozen mind ({} = the engine's own).
        home_mind=dict(home.mind) or None,
        away_mind=dict(away.mind) or None,
        # Carry the season's per-player overrides in, so a player who has been
        # adjusting all season starts this match where he left off.
        home_player_biases={
            slot: dict(v) for slot, v in home.preset.player_biases.items()
        },
        away_player_biases={
            slot: dict(v) for slot, v in away.preset.player_biases.items()
        },
    )


def _push_tactics_to_live_match(tournament: Tournament, team_id: int) -> None:
    """Mirror a stored tactics change into the running match, if it applies."""
    if _live_fixture is None or simulation._state is None:
        return
    if team_id not in (_live_fixture.home_id, _live_fixture.away_id):
        return
    stored = tournament.team(team_id).tactics
    live = simulation._state
    target = live.home_team if _live_fixture.home_id == team_id else live.away_team
    restation = (
        target.tactics.formation != stored.formation
        or target.tactics.offensiveness != stored.offensiveness
        or target.tactics.breadth != stored.breadth
        or target.tactics.compactness != stored.compactness
        or target.tactics.custom_slots != stored.custom_slots
    )
    target.tactics = replace(stored)
    for slot, player in enumerate(target.players):
        overrides = tournament.team(team_id).preset.player_biases.get(slot, {})
        for name in PLAYER_BIAS_FIELDS:
            setattr(player, name, overrides.get(name))
    if restation:
        # Safe here for the same reason the /simulate tactics endpoint is: a
        # request handler runs between ticks, never inside one.
        apply_formation(target)


def store_live_tactics(live_team_id: int) -> bool:
    """A Match-tab change to the user's side, written to the season's store at
    once (True), so it carries to the next match whatever happens to this one:
    recorded, replayed with Reset, lost to a reload, or already over. False if
    the change was not to the user's side of their league match on show."""
    tournament, fixture, state = _tournament, _live_fixture or _shown_fixture, simulation._state
    if tournament is None or fixture is None or state is None:
        return False
    home, away = tournament.team(fixture.home_id), tournament.team(fixture.away_id)
    if state.match_id != f"md{fixture.matchday}-{home.name}-v-{away.name}":
        return False                     # a friendly, or another match, is on show
    if fixture.home_id == tournament.user_team_id:
        side = state.home_team
    elif fixture.away_id == tournament.user_team_id:
        side = state.away_team
    else:
        return False
    if side.team_id != live_team_id:
        return False
    user = tournament.team(tournament.user_team_id)
    user.preset.tactics = replace(side.tactics)
    user.preset.player_biases = capture_player_biases(side)
    _log_tactics("match tab")
    return True


@router.get("/evolution")
def evolution() -> dict:
    """Personal minds: every side's players, their ratings season by season, every change to their minds, the
    values they carry now, what each value means, and Freiburg's tactical history."""
    _require()
    if not PERSONAL or _personal is None:
        raise HTTPException(status_code=404, detail="Not a personal-minds league")
    from ...engine.personal import league as PL
    with _save_lock:
        return PL.evolution(_personal)


@router.get("/ladder")
def ladder() -> dict:
    """The training ladder: every club against the engine (full matches, at the start and after every season), its
    leagues, its drafts."""
    _require()
    if not LADDER or _ladder is None:
        raise HTTPException(status_code=404, detail="Not the training ladder")
    with _save_lock:
        return _ll().ladder_view(_ladder)


@router.get("/players")
def players(scope: str = "season") -> dict:
    """The training ladder's players (v0.1.0, task 6.12): one line per squad player with his numbers this season
    (scope=season) or over his career (scope=career), his rating and his past seasons."""
    _require()
    if not LADDER or _ladder is None:
        raise HTTPException(status_code=404, detail="Not the training ladder")
    if scope not in ("season", "career"):
        raise HTTPException(status_code=400, detail="scope is season or career")
    from ...ladder import pstats as PS
    with _save_lock:
        return {"recorded": PS.PSTATS, "season": _ladder["season"] + 1, "matchday": _ladder["md"], "scope": scope,
                "players": PS.table(_ladder, scope)}


def _window_days():
    if not LADDER:
        return None
    from ...ladder import transfers as TR
    return TR.DAYS


def _ladder_page(fn):
    _require()
    if not LADDER or _ladder is None:
        raise HTTPException(status_code=404, detail="Not the training ladder")
    with _save_lock:
        try:
            return fn(_ladder)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0] if exc.args else exc)) from None


@router.get("/roster")
def roster() -> dict:
    """Every player's and club's name with where its page is (task 6.17: names are links everywhere)."""
    from ...ladder import pages
    return _ladder_page(pages.roster)


@router.get("/player")
def player_page(club: int, id: int) -> dict:
    """A player's page (task 6.17): his rating and its parts, skills, mind, statistics and past seasons."""
    from ...ladder import pages
    return _ladder_page(lambda L: pages.player(L, club, id))


@router.get("/club")
def club_page(club: int) -> dict:
    """A club's page (task 6.17): its standing, statistics this season and every past season, and its squad."""
    from ...ladder import pages
    return _ladder_page(lambda L: pages.club(L, club))


class BuyRequest(BaseModel):
    club_index: int
    id: int


class SellRequest(BaseModel):
    id: int


class OfferAnswer(BaseModel):
    index: int
    accept: bool


def _ladder_transfers(action=None):
    _require()
    if not LADDER or _ladder is None:
        raise HTTPException(status_code=404, detail="Not the training ladder")
    from ...ladder import transfers as TR
    with _save_lock:
        if action is not None:
            try:
                action(TR)
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from None
            _ll().save(_ladder)
        return TR.view(_ladder)


@router.get("/transfers")
def transfers() -> dict:
    """The training ladder's transfer window (v0.1.0, task 6.11): money, the window's moves, the offers for the
    user's players, the market while the window is open."""
    return _ladder_transfers()


@router.post("/transfers/buy")
def transfers_buy(req: BuyRequest) -> dict:
    """The user buys a player at his asking price (at most 5 a window; the squad stays within its limits)."""
    return _ladder_transfers(lambda TR: TR.user_buy(_ladder, req.club_index, req.id))


@router.post("/transfers/sell")
def transfers_sell(req: SellRequest) -> dict:
    """The user offers one of his players to the AI clubs: the club that wants him most makes an offer (answered with
    /transfers/offer)."""
    return _ladder_transfers(lambda TR: TR.user_offer(_ladder, req.id))


class BidRequest(BaseModel):
    club_index: int
    id: int
    money: float


@router.post("/transfers/bid")
def transfers_bid(req: BidRequest) -> dict:
    """The user offers money for another club's player (task 6.18): at the asking price he buys him at once; below
    it the club answers in the evening."""
    return _ladder_transfers(lambda TR: TR.user_bid(_ladder, req.club_index, req.id, req.money))


@router.post("/transfers/next-day")
def transfers_next_day() -> dict:
    """The window's next day (task 6.18): the evening's answers, the asking prices move, the next morning's offers."""
    return _ladder_transfers(lambda TR: TR.next_day(_ladder))


@router.post("/transfers/offer")
def transfers_offer(req: OfferAnswer) -> dict:
    """The user accepts or declines an AI club's offer for one of his players."""
    return _ladder_transfers(lambda TR: TR.answer_offer(_ladder, req.index, req.accept))


@router.get("/window")
def transfer_window(season: int | None = None) -> dict:
    """Personal minds: the transfer window after a season (default the last): every move with its price, each side's
    money before and after it, and who was varied or reset."""
    _require()
    if not PERSONAL or _personal is None:
        raise HTTPException(status_code=404, detail="Not a personal-minds league")
    from ...engine.personal import league as PL
    with _save_lock:
        return PL.window_report(_personal, season)


# -- Serialisation ------------------------------------------------------------

def _squad_dto(team) -> list[SquadPlayerDTO]:
    """The team page's view of a squad: the players a match would field."""
    out = []
    tactics = team.preset.tactics
    moved = {s for s, _, _ in tactics.custom_slots}
    runs = {int(s): (float(dx), float(dy)) for s, dx, dy in getattr(tactics, "custom_runs", ())}
    defaults = None
    if moved:
        kept = tactics.custom_slots
        tactics.custom_slots = ()
        try:
            defaults = [pl.assigned_pos.copy() for pl in squad_of(team)]
        finally:
            tactics.custom_slots = kept
    personal = _personal_squad(team.team_id)
    for slot, p in enumerate(squad_of(team)):
        home = defaults[slot] if defaults is not None else p.assigned_pos
        stored = team.preset.player_biases.get(slot, {})
        name, role, rating = personal.get(slot, ("", "", None))
        out.append(SquadPlayerDTO(
            slot=slot,
            position=p.position,
            # Player.speed is m/tick; the page shows the quality it came from.
            speed=round(50.0 + (p.speed - PLAYER_BASE_SPEED) / PLAYER_SPEED_SCALE, 1),
            strength=p.strength,
            intelligence=p.intelligence,
            passing=p.passing,
            shooting=p.shooting,
            dribbling=p.dribbling,
            goalkeeping=p.goalkeeping,
            x=float(p.assigned_pos[0]),
            y=float(p.assigned_pos[1]),
            default_x=float(home[0]),
            default_y=float(home[1]),
            moved=slot in moved,
            run_dx=runs[slot][0] if slot in runs else None,
            run_dy=runs[slot][1] if slot in runs else None,
            overrides={k.removeprefix("bias_"): float(v) for k, v in stored.items()},
            name=name,
            role=role,
            rating=rating,
        ))
    return out


def _tactics_words(team) -> tuple[str, str]:
    """A side's tactics in a few words (formation, and how many sliders are off
    neutral) and in full."""
    from ...engine.tournament import ALL_SLIDERS
    off = [(s, float(getattr(team.tactics, s))) for s in ALL_SLIDERS if abs(float(getattr(team.tactics, s)) - 1.0) > 1e-9]
    label = team.tactics.formation + (f" +{len(off)}" if off else "")
    full = team.tactics.formation + (": " + ", ".join(f"{s.rstrip('_').replace('_', ' ')} {v:.2f}" for s, v in off) if off else ", every slider neutral")
    return label, full


def _to_dto(tournament: Tournament) -> TournamentDTO:
    names = {t.team_id: t.name for t in tournament.teams}
    # Running scores for fixtures being simulated right now. Copied under the
    # lock: the underlying dict is a manager proxy written by other processes.
    live_now: dict = {}
    if _sim_job is not None and _sim_job.running:
        with _sim_job.lock:
            try:
                live_now = dict(_sim_job.live)
            except Exception:
                live_now = {}  # manager gone; fall back to no live scores
    user_fixture = tournament.user_fixture(tournament.current_matchday)
    user_division = tournament.team(tournament.user_team_id).division

    def rows(table) -> list[TableRowDTO]:
        return [
            TableRowDTO(
                position=i + 1,
                team_id=row.team_id,
                name=row.name,
                played=row.played,
                won=row.won,
                drawn=row.drawn,
                lost=row.lost,
                goals_for=row.goals_for,
                goals_against=row.goals_against,
                goal_difference=row.goal_difference,
                points=row.points,
                is_user=row.team_id == tournament.user_team_id,
            )
            for i, row in enumerate(table)
        ]

    table = rows(tournament.table(user_division))
    divisions = [
        DivisionDTO(division=d, name=f"League {d}", table=rows(tournament.table(d)))
        for d in range(1, tournament.divisions + 1)
    ]
    history = [
        SeasonDTO(
            season=record.season,
            divisions=[
                DivisionDTO(division=d, name=f"League {d}", table=rows(t))
                for d, t in sorted(record.tables.items())
            ],
            promoted=list(record.promoted),
            relegated=list(record.relegated),
            changes=[
                SliderChangeDTO(
                    team_id=team_id, name=names[team_id], slider=slider,
                    old=old, new=new, kind=record.notes.get(team_id, ""),
                )
                for team_id, moves in record.changes.items()
                for slider, old, new in moves
            ],
        )
        for record in reversed(tournament.history)
    ]
    return TournamentDTO(
        season=tournament.season,
        divisions=divisions,
        history=history,
        seed=tournament.seed,
        user_team_id=tournament.user_team_id,
        matchdays=tournament.matchdays,
        current_matchday=tournament.current_matchday,
        finished=tournament.finished,
        teams=[
            TournamentTeamDTO(
                team_id=t.team_id,
                name=t.name,
                is_user=t.is_user,
                preset_name=t.preset.name,
                tactics=simulation._tactics_dto(t.tactics),
                player_biases=[
                    TournamentPlayerBiasDTO(slot=slot, **biases)
                    for slot, biases in sorted(t.preset.player_biases.items())
                ],
                kit=simulation._kit_dto(kits_for(t.name)[0]),
                division=t.division,
                division_history=list(t.division_history),
                mind_label=t.mind_label,
                mind_how=t.mind_how,
                tactics_label=_tactics_words(t)[0],
                tactics_how=_tactics_words(t)[1],
                squad=_squad_dto(t),
            )
            for t in tournament.teams
        ],
        fixtures=[
            FixtureDTO(
                matchday=f.matchday,
                home_id=f.home_id,
                away_id=f.away_id,
                home_name=names[f.home_id],
                away_name=names[f.away_id],
                played=f.played,
                home_goals=(
                    f.home_goals
                    if f.played
                    else live_now.get((f.home_id, f.away_id), (0, 0, 0))[0]
                ),
                away_goals=(
                    f.away_goals
                    if f.played
                    else live_now.get((f.home_id, f.away_id), (0, 0, 0))[1]
                ),
                live=not f.played and (f.home_id, f.away_id) in live_now,
                involves_user=tournament.user_team_id in (f.home_id, f.away_id),
                division=f.division,
                stats=_stats_dto(
                    f.stats,
                    tournament.team(f.home_id).tactics.formation,
                    tournament.team(f.away_id).tactics.formation,
                ),
            )
            for f in tournament.fixtures
        ],
        table=table,
        user_match_pending=user_fixture is not None and not user_fixture.played,
        sim_job=_sim_job.dto() if _sim_job is not None else None,
        personal=PERSONAL and _personal is not None,
        ladder=LADDER and _ladder is not None,
        yardstick=LADDER and _ladder is not None and _ll_yardstick(),
        window_open=LADDER and _ladder is not None and bool((_ladder.get("window") or {}).get("open")),
        window_day=(None if not (LADDER and _ladder is not None and (_ladder.get("window") or {}).get("open"))
                    else _ladder["window"].get("day")),
        window_days=_window_days(),
        window_done=LADDER and _ladder is not None and bool((_ladder.get("window") or {}).get("done")),
        user_match_live=(_live_fixture is not None and simulation._state is not None
                         and not simulation._state.finished),
        player_ratings=_player_ratings(),
        strategy=_strategy(),
    )


def _ll_yardstick() -> bool:
    """The ladder's judgement against the engine runs in this game (TL_YARDSTICK=1, the development games; v0.1.0)."""
    from app.ladder import tladder as TL
    return bool(TL.YARDSTICK)


def _player_ratings() -> dict[str, float]:
    """Personal minds: every player's current rating by name (this season so far, else the last season's)."""
    if LADDER and _ladder is not None:
        with _save_lock:
            return _ll().player_ratings(_ladder)
    if not PERSONAL or _personal is None:
        return {}
    from ...engine.personal import league as PL
    with _save_lock:
        rates = PL.current_ratings(_personal)
        return {_personal["players"][pid]["name"]: round(r[0], 2) for pid, r in rates.items() if r[0] is not None}


def _strategy() -> StrategyDTO | None:
    """The ladder's strategy functions and every club's weights (None outside the ladder)."""
    if not LADDER or _ladder is None:
        return None
    with _save_lock:
        return StrategyDTO(**_ll().strategy_view(_ladder))


def _personal_squad(team_id: int) -> dict[int, tuple[str, str, float | None]]:
    if LADDER and _ladder is not None:
        with _save_lock:
            return _ll().squad_view(_ladder, team_id)
    if not PERSONAL or _personal is None:
        return {}
    from ...engine.personal import league as PL
    with _save_lock:
        return PL.squad_view(_personal, team_id)


def _stats_dto(
    stats,
    home_formation: str | None = None,
    away_formation: str | None = None,
) -> MatchStatsDTO | None:
    """Serialise a finished fixture's stats, players included.

    This used to emit only the team totals, so the Matches tab showed "no
    player data recorded" for every fixture -- the counters were collected and
    stored correctly, and then dropped here. The simulation router has its own
    serialiser which I widened when PlayerStatsDTO was added; this one was
    missed. Two serialisers for one DTO is the hazard.

    A finished fixture has no live squad to read names from -- the season keeps
    tactics, not players -- so the position comes from the formation the team
    played and the label from the slot. That is honest about what is known:
    inventing a different name would be worse than a positional one.
    """
    if stats is None:
        return None
    # TeamStats is a slots dataclass, so `vars()` raises -- read the fields by
    # name. dataclasses.asdict would also work but allocates two dicts per call.
    return MatchStatsDTO(
        home=TeamStatsDTO(**{f: getattr(stats.home, f, 0) for f in _STAT_FIELDS}),
        away=TeamStatsDTO(**{f: getattr(stats.away, f, 0) for f in _STAT_FIELDS}),
        home_players=_player_rows(stats.home_players, home_formation),
        away_players=_player_rows(stats.away_players, away_formation),
    )


def _player_rows(bucket: dict, formation: str | None) -> list[PlayerStatsDTO]:
    """Per-player rows for one side, ordered by squad slot."""
    slots = FORMATIONS.get(formation or "", ())
    rows: list[PlayerStatsDTO] = []
    for slot, ps in sorted(bucket.items()):
        position = slots[slot][0] if 0 <= slot < len(slots) else "?"
        rows.append(
            PlayerStatsDTO(
                slot=slot,
                name=f"{position}{slot + 1}",
                position=position,
                **{f: getattr(ps, f) for f in _PLAYER_STAT_FIELDS},
            )
        )
    return rows


_PLAYER_STAT_FIELDS = (
    "passes", "passes_completed", "passes_intercepted", "dribbles",
    "dribbles_lost", "shots", "shots_on_target", "goals", "touches",
)


# Every team stat the DTO carries. Was a hand-kept list that had already
# dropped crosses; a stored fixture missing a newer field reads as 0.
_STAT_FIELDS = tuple(TeamStatsDTO.model_fields)
