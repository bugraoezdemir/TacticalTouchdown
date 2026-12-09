"""Team kits (engine.kits): the user, 2026-11-05, "give each team distinct
jerseys with own colour combinations. Make sure they are distinguishable on
the pitch.\""""
from app.engine.kits import (
    CITY_KITS, PITCH_CLASH_DE, PITCH_GREENS, colour_distance, kits_clash,
    main_colours, match_kits,
)
from app.engine.tournament import CITY_NAMES, create_tournament


def test_every_city_has_its_own_combination():
    assert set(CITY_KITS) == set(CITY_NAMES)
    home_kits = [kits[0] for kits in CITY_KITS.values()]
    assert len(set(home_kits)) == len(home_kits)


def test_no_shirt_disappears_into_the_grass():
    for name, kits in CITY_KITS.items():
        for kit in kits:
            for colour in main_colours(kit):
                assert min(colour_distance(colour, g) for g in PITCH_GREENS) >= PITCH_CLASH_DE, name


def test_every_pairing_is_told_apart():
    for home in CITY_NAMES:
        for away in CITY_NAMES:
            if home != away:
                a, b = match_kits(home, away)
                assert not kits_clash(a, b), (home, away)


def test_a_league_match_wears_them():
    t = create_tournament(seed=2)
    fixture = t.fixtures[0]
    state = t.build_match(fixture)
    home, away = match_kits(t.team(fixture.home_id).name, t.team(fixture.away_id).name)
    assert state.home_team.kit == home and state.away_team.kit == away
