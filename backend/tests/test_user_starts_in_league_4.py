"""The user's team always starts in League 4 (the user, 2026-11-09)."""
from collections import Counter

from app.engine.tournament import DIVISION_SIZE, DIVISIONS, create_tournament


def test_the_users_team_starts_in_the_lowest_league_whatever_the_draw():
    for seed in range(12):
        for index in (0, 5, 13, 23):
            t = create_tournament(seed=seed, user_team_index=index)
            user = next(team for team in t.teams if team.is_user)
            assert user.division == DIVISIONS and user.division_history == [DIVISIONS]
            # Still four leagues of six.
            assert Counter(team.division for team in t.teams) == {d: DIVISION_SIZE for d in range(1, DIVISIONS + 1)}
