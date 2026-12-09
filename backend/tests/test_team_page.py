"""The team page's squad view (tournament.squad_of and the route's squad DTO):
the eleven a match would field, at their kick-off stations."""
from app.api.routes import tournament as routes
from app.db.schemas import TournamentCreate, TournamentTacticsUpdate
from app.engine.formations import FORMATIONS


def _user(dto):
    return next(t for t in dto.teams if t.is_user)


def test_every_team_carries_its_eleven_in_its_own_shape():
    dto = routes.create(TournamentCreate(seed=4, user_team_index=2))
    for team in dto.teams:
        shape = FORMATIONS[team.tactics.formation]
        assert [p.position for p in team.squad] == [pos for pos, _, _ in shape]
        assert all(0.0 <= p.x <= 105.0 and 0.0 <= p.y <= 68.0 for p in team.squad)
        assert all(0.0 <= p.speed <= 100.0 for p in team.squad)


def test_a_tactics_change_moves_the_stations_and_shows_overrides():
    dto = routes.create(TournamentCreate(seed=4, user_team_index=2))
    uid = dto.user_team_id
    before = max(p.x for p in _user(dto).squad if p.position != "GK")
    dto = routes.set_tactics(TournamentTacticsUpdate(
        team_id=uid, formation="3-4-3", offensiveness=1.6,
        players=[{"slot": 9, "bias_shoot": 1.8}],
    ))
    me = _user(dto)
    assert me.tactics.formation == "3-4-3" and len(me.squad) == 11
    assert max(p.x for p in me.squad if p.position != "GK") > before
    assert me.squad[9].overrides == {"shoot": 1.8}
    assert all(p.overrides == {} for p in me.squad if p.slot != 9)


# -- Custom stations (the user, 2026-11-07: "update player's default
# locations ... so we can develop custom formations") -------------------------

import pytest
from fastapi import HTTPException

from app.engine.formations import apply_formation


def _custom(seed=4, **tactics):
    dto = routes.create(TournamentCreate(seed=seed, user_team_index=2))
    uid = dto.user_team_id
    if tactics:
        routes.set_tactics(TournamentTacticsUpdate(team_id=uid, **tactics))
    return uid


def test_a_dragged_player_lands_where_dropped_and_keeps_his_role():
    uid = _custom(offensiveness=1.4, breadth=0.8, compactness=1.5)
    dto = routes.set_tactics(TournamentTacticsUpdate(
        team_id=uid, move_slot={"slot": 6, "x": 63.0, "y": 18.0}))
    me = _user(dto)
    p = me.squad[6]
    assert abs(p.x - 63.0) < 0.1 and abs(p.y - 18.0) < 0.1
    assert p.moved and not any(q.moved for q in me.squad if q.slot != 6)
    assert p.position == FORMATIONS[me.tactics.formation][6][0]


def test_a_match_kicks_off_from_the_custom_stations_both_halves():
    uid = _custom()
    routes.set_tactics(TournamentTacticsUpdate(
        team_id=uid, move_slot={"slot": 9, "x": 88.0, "y": 60.0}))
    season = routes._tournament
    fixture = next(f for f in season.fixtures if uid in (f.home_id, f.away_id))
    state = season.build_match(fixture)
    team = state.home_team if fixture.home_id == uid else state.away_team
    station = team.players[9].assigned_pos
    if team.direction == 1:
        assert abs(station[0] - 88.0) < 0.1 and abs(station[1] - 60.0) < 0.1
    else:
        assert abs(station[0] - 17.0) < 0.1 and abs(station[1] - 8.0) < 0.1
    # Half time turns the team round; the custom station turns with it.
    team.direction *= -1
    apply_formation(team)
    assert abs(team.players[9].assigned_pos[0] + station[0] - 105.0) < 0.1
    assert abs(team.players[9].assigned_pos[1] + station[1] - 68.0) < 0.1


def test_a_new_shape_and_a_reset_clear_the_custom_stations():
    uid = _custom()
    routes.set_tactics(TournamentTacticsUpdate(
        team_id=uid, move_slot={"slot": 5, "x": 40.0, "y": 34.0}))
    dto = routes.set_tactics(TournamentTacticsUpdate(team_id=uid, reset_slots=True))
    assert not any(p.moved for p in _user(dto).squad)
    routes.set_tactics(TournamentTacticsUpdate(
        team_id=uid, move_slot={"slot": 5, "x": 40.0, "y": 34.0}))
    other = next(f for f in FORMATIONS if f != _user(routes.state()).tactics.formation)
    dto = routes.set_tactics(TournamentTacticsUpdate(team_id=uid, formation=other))
    assert _user(dto).tactics.custom_slots == []


def test_the_keeper_cannot_be_moved():
    uid = _custom()
    with pytest.raises(HTTPException):
        routes.set_tactics(TournamentTacticsUpdate(
            team_id=uid, move_slot={"slot": 0, "x": 30.0, "y": 34.0}))
