"""The frozen-minds game (the user, 2026-11-15): the sides of the mind ladder after its season 131 (WS-FB_next37: the new engine and defending as weighted options), each with its
mind for good; only tactics change; Freiburg is the user's side with the engine's own mind."""
import numpy as np

from app.engine import tournament as T
from app.engine import ladder_start as L
from app.engine.decisions import mind as M


def played(tour, seed=0):
    rng = np.random.default_rng(seed)
    for f in tour.fixtures:
        tour.record(f, int(rng.integers(0, 4)), int(rng.integers(0, 4)))
    return tour


def test_the_game_starts_where_the_mind_ladder_stood_after_season_131():
    tour = T.create_tournament()
    assert tour.season == L.SEASON == 132 and len(tour.teams) == 24 and tour.divisions == 6
    for d in range(1, 7):
        assert sum(t.division == d for t in tour.teams) == 4
    user = tour.team(tour.user_team_id)
    assert user.name == "Freiburg" and user.is_user and user.division == 5 and user.mind == {}
    for t in tour.teams:
        assert t.tactics.formation == "4-4-2" and all(getattr(t.tactics, s) == 1.0 for s in T.ALL_SLIDERS)
        assert t.mind == L.MINDS[t.name]["values"] and t.mind_label and t.mind_how
        assert set(t.mind) <= set(M.PARAMS)
    assert sum(bool(t.mind) for t in tour.teams) >= 20                     # the engine's own mind and its copies apart
    assert tour.matchdays == 6 and len(tour.fixtures) == 72 and not any(f.played for f in tour.fixtures)
    assert [r.season for r in tour.history] == list(range(27, 132))
    last = tour.history[-1]
    assert last.tables[1][0].name == "Augsburg" and last.tables[1][0].points == 3 * last.tables[1][0].won + last.tables[1][0].drawn


def test_every_match_is_played_with_the_two_frozen_minds():
    from app.api.routes import tournament as R
    tour = T.create_tournament()
    seen = set()
    for f in tour.fixtures_for(1):
        home, away = tour.team(f.home_id), tour.team(f.away_id)
        spec = R._spec_for(tour, f)
        assert spec.home_mind == (home.mind or None) and spec.away_mind == (away.mind or None)
        state = tour.build_match(f)                                          # the match the user watches is built the same way
        for team, side in ((home, state.home_team), (away, state.away_team)):
            want = M.make(dict(team.mind) or None)
            assert type(side.mind) is type(want)
            assert (side.mind is None) == (not team.mind)
            if want is not None:
                assert side.mind.off_neutral() == want.off_neutral()
            seen.add(type(side.mind).__name__)
    assert "NoneType" in seen and len(seen) >= 2


def test_a_season_changes_tactics_and_never_a_mind():
    tour = played(T.create_tournament())
    minds = {t.team_id: (dict(t.mind), t.mind_label) for t in tour.teams}
    before = {t.team_id: T.replace(t.tactics) for t in tour.teams}
    tables = {d: tour.table(d) for d in range(1, 7)}
    rec = tour.start_next_season()
    assert tour.season == 133 and not any(f.played for f in tour.fixtures)
    assert len(rec.promoted) == 5 and len(rec.relegated) == 5
    kinds = {"crossed": 0, "varied": 0, "made fresh": 0}
    for d, rows in tables.items():
        for i, row in enumerate(rows):
            team = tour.team(row.team_id)
            assert (dict(team.mind), team.mind_label) == minds[team.team_id], team.name
            assert team.division == d - (1 if i == 0 and d > 1 else 0) + (1 if i == 3 and d < 6 else 0)
            if team.is_user or i <= 1 or team.division <= 3:
                assert team.team_id not in rec.changes and team.tactics == before[team.team_id], team.name
                continue
            note = rec.notes[team.team_id]
            want = {4: "crossed", 5: "varied", 6: "made fresh"}[team.division]
            assert note.startswith(want), (team.name, note)
            kinds[want] += 1
    assert all(kinds.values())
    assert any(t.tactics != before[t.team_id] for t in tour.teams)           # tactics do move
    for _ in range(3):                                                       # and minds stay through further seasons
        played(tour, seed=tour.season)
        tour.start_next_season()
    assert all((dict(t.mind), t.mind_label) == minds[t.team_id] for t in tour.teams)


def test_the_page_gets_each_sides_tactics_and_mind():
    from app.api.routes import tournament as R
    tour = played(T.create_tournament())
    tour.start_next_season()
    dto = R._to_dto(tour)
    assert len(dto.divisions) == 6 and all(len(d.table) == 4 for d in dto.divisions)
    assert len(dto.history) == 106 and dto.history[0].season == 132 and dto.history[-1].season == 27
    by = {t.name: t for t in dto.teams}
    assert by["Freiburg"].mind_label == "engine's own" and by["Freiburg"].tactics_label == "4-4-2"
    assert all(t.mind_label and t.mind_how and t.tactics_label and t.tactics_how for t in dto.teams)
    assert any("+" in t.tactics_label for t in dto.teams)                    # a side whose sliders moved says so
