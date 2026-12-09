"""The transfer window by days (app/ladder/transfers.py, Workplan task 6.18)."""
import random

import pytest

from tests.isolated import CHILD, inner, run_in_own_process

from app.ladder import ladder_live as LL
from app.ladder import transfers as TR


def _game(tmp_path, seed=3):
    L = LL.create(str(tmp_path), user="Leipzig")
    LL.sync_user(L)
    rng = random.Random(seed)
    L["rating_end"] = {(ci, int(x)): rng.random() for ci, c in enumerate(L["clubs"]) for x in c["ids"]}
    L["money"] = {ci: 20.0 for ci in range(len(L["clubs"]))}
    return L


@inner
def test_an_asking_price_falls_to_the_lowest_price_by_the_last_day_and_rises_with_offers():
    m = 1.0 + TR.ASK_START
    seen = []
    for day in range(1, TR.DAYS):
        m = TR._moved(m, 0, day)
        seen.append(m)
    assert all(a > b for a, b in zip(seen, seen[1:])) and abs(seen[-1] - 1.0) < 1e-12
    assert TR._moved(1.2, 3, 2) == pytest.approx(1.2 + 2 * TR.RISE)
    assert TR._moved(1.2, 1, 2) < 1.2


@inner
def test_a_window_runs_its_days_within_the_limits_and_then_stops(tmp_path):
    T, _ = LL._mods()
    L = _game(tmp_path)
    TR.open_window(L)
    w = L["window"]
    assert w["day"] == 1 and w["open"] and not w["done"]
    while not w["done"]:
        TR.next_day(L)
    assert w["day"] == TR.DAYS
    with pytest.raises(ValueError):
        TR.next_day(L)
    moves = [m for m in L["transfers"] if m["season"] == w["season"]]
    assert all(1 <= m["day"] <= TR.DAYS for m in moves)
    assert max(w["buys"].values(), default=0) <= TR.MAX_BUYS and max(w["sells"].values(), default=0) <= TR.MAX_SELLS
    assert all(T.SQUAD_MIN <= len(T.squad(c)) <= T.SQUAD_MAX for c in L["clubs"])
    TR.close_window(L)
    assert not w["open"]


def _market_lot(L, cheap=True):
    v = TR.view(L)
    lots = sorted((m for m in v["market"] if not m["club_sold_out"]), key=lambda m: m["price"])
    return lots[0] if cheap else lots[len(lots) // 2]


@inner
def test_the_asking_price_buys_at_once_and_a_low_offer_waits_for_the_evening(tmp_path):
    L = _game(tmp_path)
    user = L["user"]
    TR.open_window(L)
    m = _market_lot(L)
    TR.user_bid(L, m["club_index"], m["id"], m["price"])
    assert L["transfers"][-1]["to"] == L["clubs"][user]["name"] and L["transfers"][-1]["day"] == 1
    n = _market_lot(L, cheap=False)
    b = TR.user_bid(L, n["club_index"], n["id"], round(0.5 * n["price"], 2))
    assert b["answer"] is None
    with pytest.raises(ValueError):
        TR.user_bid(L, n["club_index"], n["id"], round(0.5 * n["price"], 2))
    TR.next_day(L)
    assert b["answer"] == "declined: too low" and L["window"]["day"] == 2


@inner
def test_starting_the_season_early_plays_the_days_left(tmp_path):
    L = _game(tmp_path)
    TR.open_window(L)
    TR.close_window(L)
    w = L["window"]
    assert w["done"] and w["day"] == TR.DAYS and not w["open"]
    assert all(o["answer"] is not None for o in w["offers"])


@inner
def test_a_window_saved_before_the_days_starts_them_on_day_one(tmp_path):
    L = _game(tmp_path)
    TR.open_window(L)
    w = L["window"]
    for k in ("day", "done", "markup", "interest", "held", "bids", "trend", "seen"):
        w.pop(k)
    assert TR.upgrade_window(L) and w["day"] == 1 and not w["done"]
    assert not TR.upgrade_window(L)
    TR.next_day(L)
    assert w["day"] == 2


@pytest.mark.skipif(CHILD, reason="the child process runs the tests above")
def test_in_its_own_process():
    run_in_own_process(__file__)
