"""The user's tactics carry from match to match (the user, 2026-11-16: "My tactics in freiburg are not persisting from
game to game."). A Match-tab change to the user's side is the season's at once: before the match, during it, after
full time, through Reset and through a reload of the page (the browser build saves the season after it)."""
from fastapi.testclient import TestClient

from app import browser
from app.api.routes import simulation, tournament as R
from app.main import app

client = TestClient(app)


def stored():
    t = R._require()
    return t.team(t.user_team_id).preset


def live_ids():
    t = R._require()
    f = R._live_fixture
    me = R._live_user_team_id(t, f)
    other = simulation._state.away_team.team_id if me == simulation._state.home_team.team_id else simulation._state.home_team.team_id
    return me, other


def start():
    client.post("/tournament/reset")
    assert client.post("/tournament/create", json={"seed": 0, "user_team_index": 0}).status_code == 200
    assert client.post("/tournament/start-match").status_code == 200


def test_a_match_tab_change_is_stored_at_once_and_only_for_the_users_side():
    start()
    me, other = live_ids()
    assert client.post("/simulate/tactics", json={"team_id": me, "pressing": 1.7, "formation": "4-3-3"}).status_code == 200
    assert stored().tactics.pressing == 1.7 and stored().tactics.formation == "4-3-3"
    client.post("/simulate/tactics", json={"team_id": other, "pressing": 0.6})
    assert stored().tactics.pressing == 1.7
    t = R._require()
    opponent = next(x for x in t.teams if x.team_id in (R._live_fixture.home_id, R._live_fixture.away_id) and not x.is_user)
    assert opponent.preset.tactics.pressing != 0.6


def test_reset_replays_the_match_with_the_changed_tactics():
    start()
    me, _ = live_ids()
    client.post("/simulate/tactics", json={"team_id": me, "crossing": 1.8})
    client.post("/simulate/reset")
    side = simulation._state.get_team(live_ids()[0])
    assert side.tactics.crossing == 1.8


def test_a_change_after_full_time_counts_for_the_next_match():
    start()
    me, _ = live_ids()
    client.post("/simulate/tactics", json={"team_id": me, "tempo": 1.4})
    simulation._state.finished = True                     # full time, without playing 90 minutes
    assert client.post("/tournament/finish-match").status_code == 200
    assert stored().tactics.tempo == 1.4
    client.post("/simulate/tactics", json={"team_id": me, "shoot": 1.6})   # the finished match is still on show
    assert stored().tactics.shoot == 1.6 and stored().tactics.tempo == 1.4


def test_a_player_override_set_in_the_match_is_stored():
    start()
    me, _ = live_ids()
    side = simulation._state.get_team(me)
    p = side.players[3]
    entry = {k: None for k in ("bias_shoot", "bias_pass", "bias_dribble", "bias_pressing", "bias_roaming", "bias_offensiveness",
                               "bias_direct", "bias_one_two", "bias_attack_call", "bias_pass_range", "bias_breadth",
                               "bias_compactness", "bias_possession", "bias_crossing", "bias_lofted", "bias_risk", "bias_tempo",
                               "bias_press_aggression", "bias_man_marking", "bias_wing_attacks")}
    entry.update(player_id=p.player_id, bias_shoot=1.5)
    assert client.post("/simulate/tactics", json={"team_id": me, "players": [entry]}).status_code == 200
    assert stored().player_biases.get(3, {}).get("bias_shoot") == 1.5


def test_a_friendly_on_show_does_not_touch_the_season():
    start()
    before = stored().tactics.pressing
    simulation._state = simulation.build_test_state()       # not the league match
    client.post("/simulate/tactics", json={"team_id": simulation._state.home_team.team_id, "pressing": 1.9})
    assert stored().tactics.pressing == before


def test_the_browser_build_saves_the_season_after_a_match_tab_change():
    start()
    me, _ = live_ids()
    browser.take_save()                                      # whatever was pending
    browser._changed = False
    status, _ = browser.handle("POST", "/simulate/tactics", {}, '{"team_id": %d, "risk": 1.3}' % me)
    assert status == 200 and stored().tactics.risk == 1.3
    data = browser.take_save()
    assert data
    import pickle
    season = pickle.loads(data)
    assert season.team(season.user_team_id).preset.tactics.risk == 1.3
