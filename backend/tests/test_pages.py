"""The player and club pages (app/ladder/pages.py, Workplan task 6.17): every name in the game leads to a page."""
import pytest

from tests.isolated import CHILD, inner, run_in_own_process

from app.ladder import ladder_live as LL
from app.ladder import pages


@pytest.fixture(scope="module")
def game(tmp_path_factory):
    return LL.create(str(tmp_path_factory.mktemp("game")), user="Leipzig")


@inner
def test_the_roster_names_every_club_and_player_once(game):
    r = pages.roster(game)
    names = [n for n, _, _ in r["players"]]
    assert len(names) == len(set(names)) > 0
    assert sorted(ci for _, ci in r["clubs"]) == list(range(len(game["clubs"])))
    assert any(n == "Leipzig" for n, _ in r["clubs"])


@inner
def test_each_squad_player_has_a_page_with_skills_and_a_bounded_mind(game):
    r = pages.roster(game)
    name, ci, pid = r["players"][0]
    p = pages.player(game, ci, pid)
    assert p["name"] == name
    assert p["skills"] and all(0 <= s["value"] <= 100 for s in p["skills"])
    mind = p["mind"]
    assert len(mind["kinds"]) == 9
    values = [v["u"] for k in mind["kinds"] for v in k["values"]]
    values += [st["u"] for n in mind["nodes"] for st in n["settings"] if not st["held"]]
    assert values and all(-1.0 - 1e-9 <= u <= 1.0 + 1e-9 for u in values)


@inner
def test_a_club_page_lists_its_squad_and_an_unknown_player_is_not_found(game):
    r = pages.roster(game)
    ci = dict(r["clubs"])["Leipzig"]
    c = pages.club(game, ci)
    assert c["squad"] and {p["position"] for p in c["squad"]} == {"G", "D", "M", "F"}
    with pytest.raises(KeyError):
        pages.player(game, ci, 10_000)


@pytest.mark.skipif(CHILD, reason="the child process runs the tests above")
def test_in_its_own_process():
    run_in_own_process(__file__)
