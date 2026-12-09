"""The player rating anchored in matches against other clubs (app/ladder/prating.py, Workplan task 6.16)."""
from app.ladder import prating as PR
from app.ladder import pstats as PS


def _line(**counts):
    x = PS.blank()
    x.update(apps=10, **counts)
    return x


def test_a_win_moves_both_club_ratings_by_the_same_amount_and_an_upset_more():
    L = {"divs": [[0, 1], [2, 3]]}
    E = PR.elo(L)
    assert E[0] == E[1] == PR.ELO_START and E[2] == PR.ELO_START - PR.ELO_STEP
    PR.elo_game(L, 0, 1, 1, 0)
    favourite = E[0] - PR.ELO_START
    assert favourite > 0 and abs((E[0] - PR.ELO_START) + (E[1] - PR.ELO_START)) < 1e-9
    L2 = {"divs": [[0, 1], [2, 3]]}
    PR.elo_game(L2, 2, 0, 1, 0)                       # the weaker league's club beats the stronger one
    assert PR.elo(L2)[2] - (PR.ELO_START - PR.ELO_STEP) > favourite


def test_a_bigger_win_counts_more():
    a, b = {"divs": [[0, 1]]}, {"divs": [[0, 1]]}
    PR.elo_game(a, 0, 1, 1, 0)
    PR.elo_game(b, 0, 1, 4, 0)
    assert PR.elo(b)[0] > PR.elo(a)[0]


def test_a_forward_who_scores_and_sets_up_ranks_above_one_who_does_not():
    rows = {"a": _line(goals=4, assists=3, xg=3.5, chances=8, shots=20),
            "b": _line(goals=0, assists=0, xg=0.8, chances=2, shots=6),
            "c": _line(goals=1, assists=1, xg=1.5, chances=4, shots=10)}
    z = PR.composite(rows, "F")
    assert z["a"] > z["c"] > z["b"]


def test_the_teams_result_is_not_in_the_rating():
    used = {stat for ws in PR.WEIGHTS.values() for stat, _ in ws}
    assert not used & {"conceded", "clean_sheets"}
    # two defenders alike but for the goals their side let in: the same statistics part
    rows = {"a": _line(won=40, blame=1.0, passes_completed=200, conceded=2, clean_sheets=6),
            "b": _line(won=40, blame=1.0, passes_completed=200, conceded=20, clean_sheets=0),
            "c": _line(won=20, blame=3.0, passes_completed=150)}
    z = PR.composite(rows, "D")
    assert abs(z["a"] - z["b"]) < 1e-9 and z["a"] > z["c"]


def test_a_keepers_share_of_the_goals_against_counts_against_him():
    rows = {"a": _line(blame=0.5, won=10), "b": _line(blame=3.0, won=10)}
    z = PR.composite(rows, "G")
    assert z["a"] > z["b"]
