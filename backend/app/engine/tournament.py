"""
Tournament: 24 teams in four leagues, seasons that run on with promotion and
relegation, tactics that persist.

The user, 2026-11-05: four leagues of six, drawn at random; each league plays a
double round-robin; at the end of a season the top three of a league go up and
the bottom three go down; a relegated AI side varies 1..5 of its sliders again
(few_varied_sliders' rule), so over seasons the tactics that win rise.

The engine simulates one match at a time and knows nothing about seasons, so a
tournament is a plain record of teams, fixtures and results plus the code to
turn a fixture into a GameState. Nothing here runs inside `tick`.

Two design points worth stating, because they shape the API:

  * TACTICS ARE OWNED BY THE TEAM, not by a match. Every match is built FROM a
    team's stored tactics and, for the human side, whatever the user changed
    during the match is written back afterwards. Squads are deliberately
    identical for now, so the league table is a pure test of tactics.

  * TACTICS ARE STORED AS A NAMED PRESET. A team currently holds exactly one,
    but the record is a `TacticsPreset` rather than a bare `TeamTactics` so that
    holding several named sets later is a list change, not a migration.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .constants import TACTIC_BIAS_MAX, TACTIC_BIAS_MIN
from .factory import build_test_state
from .formations import FORMATIONS
from .models import GameState, MatchStats, TeamTactics

# German cities, none of them a real club name.
CITY_NAMES: tuple[str, ...] = (
    "Aachen",
    "Augsburg",
    "Berlin",
    "Bielefeld",
    "Bochum",
    "Bonn",
    "Bremen",
    "Dortmund",
    "Dresden",
    "Erfurt",
    "Essen",
    "Freiburg",
    "Hamburg",
    "Hannover",
    "Karlsruhe",
    "Kassel",
    "Kiel",
    "Leipzig",
    "Lubeck",
    "Mainz",
    "Munster",
    "Nurnberg",
    "Rostock",
    "Stuttgart",
)

TEAM_COUNT = len(CITY_NAMES)
# The ladder (the user, 2026-11-14): six leagues of four, League 1 at the top.
DIVISIONS = 6
DIVISION_SIZE = TEAM_COUNT // DIVISIONS
# Up and down per league at the end of a season (the user, 2026-11-14: "1
# promotion and 1 relegation"); the two in the middle stay.
PROMOTED = 1
# The ladder's variations, by the league a side plays in NEXT season: League 4
# is crossed with a side of Leagues 1-2 and nudged, League 5 varies 1..5
# sliders, League 6 becomes a fresh side. A league winner, a runner-up and the
# user's side are never changed (start_next_season).
NUDGE_LOG2 = (0.10, 0.32)        # a nudge moves a slider by 2 ** +-U(...): 7 % .. 25 %
CROSS_MAX = 3                    # sliders taken from the donor
# Only the lowest league varies (the user, 2026-11-07): every AI side that will
# play there next season -- the ones relegated into it and the ones staying --
# varies 1..5 sliders. Above it, tactics are kept however a team does.

# In-match reactions (manager.py: per-player rules) in league matches. Off so
# that a side plays the sliders it was given (the user, 2026-11-05: "switch off
# the reactivity"); FB_TOURNEY_REACTIVE=1 brings them back.
REACTIVE = __import__("os").environ.get("FB_TOURNEY_REACTIVE", "0") == "1"

# The sliders an AI team gets a random value for. `formation` is drawn
# separately because it is a name, not a number.
_RANDOM_SLIDERS: tuple[str, ...] = (
    "shoot",
    "pass_",
    "dribble",
    "pressing",
    "roaming",
    # Team Depth ("offensiveness") is no longer drawn: Defensive depth and
    # Attacking depth (_LATER_SLIDERS) replaced it in the panel; a player's own
    # Depth stays.
    "direct",
    "one_two",
    "attack_call",
    "pass_range",
    "breadth",
    "compactness",
)

# Random tactics are drawn from a normal centred on neutral rather than a
# uniform over the whole clamp range: a uniform draw makes every team an
# extremist on half its sliders, which reads as noise rather than as a
# tactical identity. This keeps most values near 1.0 with occasional strong
# preferences, and the clamp catches the tail.
#
# The normal is in log2 space: a slider is a multiplier, so 0.5 (halve it) is as
# far from neutral as 2.0 (double it). A normal on the straight scale, as before
# (sigma 0.28), put 3.7% of all values at the 0.5 clamp and 0.02% at 2.0 -- a
# strong preference was nearly always a weak one. Sigma 0.5 in log2 keeps one
# sigma at 0.71..1.41 (the old 0.72..1.28 on the low side) and puts ~2.3% at
# each clamp. Still one normal per slider, so a seed's later draws (formation,
# fixtures) are unchanged.
_SLIDER_SIGMA_LOG2 = 0.5


def _slider_draw(rng: np.random.Generator) -> float:
    """A multiplier around 1.0, symmetric in log space, clamped like every slider."""
    value = 2.0 ** float(rng.normal(0.0, _SLIDER_SIGMA_LOG2))
    return min(TACTIC_BIAS_MAX, max(TACTIC_BIAS_MIN, value))


# Every per-player override a Player carries. Kept as a tuple so the preset,
# the API and the write-back all agree on the list -- a field missing from one
# of them is an override that silently fails to persist.
PLAYER_BIAS_FIELDS: tuple[str, ...] = (
    "bias_shoot",
    "bias_pass",
    "bias_dribble",
    "bias_pressing",
    "bias_roaming",
    "bias_offensiveness",
    "bias_direct",
    "bias_one_two",
    "bias_attack_call",
    "bias_pass_range",
    "bias_breadth",
    "bias_compactness",
    "bias_possession",
    "bias_crossing",
    "bias_lofted",
    "bias_risk",
    "bias_tempo",
    "bias_press_aggression",
    "bias_man_marking",
    "bias_wing_attacks",
)


@dataclass(slots=True)
class TacticsPreset:
    """A named set of tactics: the team's sliders AND its per-player overrides.

    Teams hold one today. The name exists so that storing several per team --
    the user's stated next step -- is adding a list, not reshaping the record.

    `player_biases` maps SQUAD SLOT (0-10, the index into the formation) to that
    player's overrides. Deliberately not keyed on player_id: ids are rebuilt for
    every match as 1-11 for the home side and 12-22 for the away side, so the
    same footballer has a different id depending on where the fixture is played.
    Slot is the only identity that survives a rebuild.
    """

    name: str
    tactics: TeamTactics
    player_biases: dict[int, dict[str, float]] = field(default_factory=dict)

    def copy(self) -> "TacticsPreset":
        return TacticsPreset(
            name=self.name,
            tactics=replace(self.tactics),
            player_biases={
                slot: dict(biases) for slot, biases in self.player_biases.items()
            },
        )


@dataclass(slots=True)
class TournamentTeam:
    team_id: int
    name: str
    is_user: bool
    preset: TacticsPreset
    division: int = 1
    # The league it played each season in, oldest first, current one last.
    division_history: list[int] = field(default_factory=list)
    # Its mind: values off the engine's judgement constants (decisions/mind.py),
    # {} = the engine's own mind. Frozen: nothing in the game changes it.
    mind: dict = field(default_factory=dict)
    mind_label: str = ""
    mind_how: str = ""

    @property
    def tactics(self) -> TeamTactics:
        return self.preset.tactics


@dataclass(slots=True)
class Fixture:
    matchday: int          # 1-based
    home_id: int
    away_id: int
    played: bool = False
    division: int = 1
    home_goals: int = 0
    away_goals: int = 0
    # The full counting stats for the match, kept for the whole season. A
    # headless match's GameState is discarded the moment its worker exits, so
    # if the stats are not copied here they are gone: the fixture list is the
    # only durable record of a game the user never watched.
    stats: MatchStats | None = None

    @property
    def involves_user(self) -> bool:
        return False  # filled in by the Tournament, which knows who the user is


@dataclass(slots=True)
class TableRow:
    team_id: int
    name: str
    played: int = 0
    won: int = 0
    drawn: int = 0
    lost: int = 0
    goals_for: int = 0
    goals_against: int = 0

    @property
    def points(self) -> int:
        return self.won * 3 + self.drawn

    @property
    def goal_difference(self) -> int:
        return self.goals_for - self.goals_against


def random_tactics(rng: np.random.Generator) -> TeamTactics:
    """A tactical identity: mostly sensible, with a few real preferences."""
    tactics = TeamTactics()
    for slider in _RANDOM_SLIDERS:
        setattr(tactics, slider, _slider_draw(rng))
    names = sorted(FORMATIONS)
    tactics.formation = names[int(rng.integers(len(names)))]
    return tactics


# Possession is drawn from its OWN generator (see create_tournament), not from
# the shared one: inserting a draw there would shift every later one, and the
# same seed would silently produce different tactics, formations and fixtures.
# Drawn at or above 1.0 because below it the slider has no effect yet -- a
# spread around 1.0 would show variety on half the teams that does nothing.
def random_possession(rng: np.random.Generator) -> float:
    """A possession preference between 1.0 (direct, the default) and 2.0:
    the upper half of the slider draw, folded at neutral."""
    return float(min(TACTIC_BIAS_MAX, 2.0 ** abs(float(rng.normal(0.0, _SLIDER_SIGMA_LOG2)))))


# Crossing and lofted balls mean something on both sides of 1.0, so they are
# spread around it. Their own generator for the same reason as possession.
def random_ball_style(rng: np.random.Generator) -> tuple[float, float]:
    """(crossing, lofted) preferences around 1.0, clamped like every slider."""
    return tuple(_slider_draw(rng) for _ in range(2))


# Sliders added since, on their own generator for the same reason. A new slider
# goes here, or every AI team plays it at neutral.
_LATER_SLIDERS: tuple[str, ...] = ("risk", "tempo", "press_aggression", "man_marking", "wing_attacks",
                                   "defensive_depth", "offensive_depth")


def random_later_sliders(tactics: TeamTactics, rng: np.random.Generator) -> None:
    """Draw the later sliders, spread around 1.0 like the first ones."""
    for slider in _LATER_SLIDERS:
        setattr(tactics, slider, _slider_draw(rng))


def _round_robin(n: int) -> list[list[tuple[int, int]]]:
    """Circle method: n-1 rounds in which every team plays exactly once.

    Indices are 0..n-1 into the team list. Requires n even, which TEAM_COUNT is.
    """
    if n % 2 != 0:
        raise ValueError("round robin needs an even number of teams")
    order = list(range(n))
    rounds: list[list[tuple[int, int]]] = []
    for _ in range(n - 1):
        pairs = [
            (order[i], order[n - 1 - i]) for i in range(n // 2)
        ]
        rounds.append(pairs)
        # Rotate all but the first.
        order = [order[0], order[-1], *order[1:-1]]
    return rounds


def build_fixtures(team_ids: list[int], rng: np.random.Generator) -> list[Fixture]:
    """Double round-robin: every pair meets twice, once at each ground.

    The second half of the season is the first with venues reversed, which is
    what makes it a fair double round-robin rather than two random halves.
    Home/away within the first leg is alternated per round so no team is handed
    a lopsided share of home games early.
    """
    n = len(team_ids)
    rounds = _round_robin(n)
    fixtures: list[Fixture] = []
    for r, pairs in enumerate(rounds):
        for i, (a, b) in enumerate(pairs):
            # Alternate venue by round and by position, else team 0 is always
            # at home in the first leg.
            home, away = (a, b) if (r + i) % 2 == 0 else (b, a)
            fixtures.append(
                Fixture(
                    matchday=r + 1,
                    home_id=team_ids[home],
                    away_id=team_ids[away],
                )
            )
    # Return leg: same pairings, venues swapped.
    first_leg_rounds = len(rounds)
    for fixture in list(fixtures):
        fixtures.append(
            Fixture(
                matchday=fixture.matchday + first_leg_rounds,
                home_id=fixture.away_id,
                away_id=fixture.home_id,
            )
        )
    return fixtures


@dataclass(slots=True)
class SeasonRecord:
    """A finished season: the final tables, who moved, and which sliders the
    varied sides changed, as (slider, old, new)."""
    season: int
    tables: dict[int, list[TableRow]]
    promoted: list[int]
    relegated: list[int]
    changes: dict[int, list[tuple[str, float, float]]] = field(default_factory=dict)
    # What was done to each changed side, in words: "varied", "crossed with
    # Rostock", "made fresh: 4-4-2 to 3-5-2".
    notes: dict[int, str] = field(default_factory=dict)


@dataclass(slots=True)
class Tournament:
    seed: int
    teams: list[TournamentTeam]
    fixtures: list[Fixture]
    user_team_id: int
    season: int = 1
    history: list[SeasonRecord] = field(default_factory=list)

    @property
    def divisions(self) -> int:
        return max((t.division for t in self.teams), default=1)

    @property
    def matchdays(self) -> int:
        return max((f.matchday for f in self.fixtures), default=0)

    def team(self, team_id: int) -> TournamentTeam:
        for candidate in self.teams:
            if candidate.team_id == team_id:
                return candidate
        raise KeyError(f"no team {team_id}")

    def fixtures_for(self, matchday: int) -> list[Fixture]:
        return [f for f in self.fixtures if f.matchday == matchday]

    def user_fixture(self, matchday: int) -> Fixture | None:
        for fixture in self.fixtures_for(matchday):
            if self.user_team_id in (fixture.home_id, fixture.away_id):
                return fixture
        return None

    def ai_fixtures(self, matchday: int) -> list[Fixture]:
        return [
            f
            for f in self.fixtures_for(matchday)
            if self.user_team_id not in (f.home_id, f.away_id)
        ]

    @property
    def current_matchday(self) -> int:
        """The first matchday with anything left to play, else one past the end."""
        for day in range(1, self.matchdays + 1):
            if any(not f.played for f in self.fixtures_for(day)):
                return day
        return self.matchdays + 1

    @property
    def finished(self) -> bool:
        return all(f.played for f in self.fixtures)

    def table(self, division: int | None = None) -> list[TableRow]:
        """Standings, sorted the way a league table is: points, GD, goals, name.
        One league's when `division` is given, else every team's."""
        rows = {
            t.team_id: TableRow(t.team_id, t.name)
            for t in self.teams
            if division is None or t.division == division
        }
        for fixture in self.fixtures:
            if not fixture.played or fixture.home_id not in rows or fixture.away_id not in rows:
                continue
            home, away = rows[fixture.home_id], rows[fixture.away_id]
            home.played += 1
            away.played += 1
            home.goals_for += fixture.home_goals
            home.goals_against += fixture.away_goals
            away.goals_for += fixture.away_goals
            away.goals_against += fixture.home_goals
            if fixture.home_goals > fixture.away_goals:
                home.won += 1
                away.lost += 1
            elif fixture.home_goals < fixture.away_goals:
                away.won += 1
                home.lost += 1
            else:
                home.drawn += 1
                away.drawn += 1
        return sorted(
            rows.values(),
            key=lambda r: (-r.points, -r.goal_difference, -r.goals_for, r.name),
        )

    def match_seed(self, fixture: Fixture) -> int:
        """A stable seed per fixture.

        Derived from the tournament seed and the fixture's identity, so a
        matchday cannot be re-rolled for a better result and a replayed
        tournament reproduces exactly.
        """
        return (
            self.seed * 100_003
            + (self.season - 1) * 7_919_003
            + fixture.matchday * 1_009
            + fixture.home_id * 31
            + fixture.away_id
        ) % (2**31 - 1)

    def build_match(self, fixture: Fixture) -> GameState:
        """A kickoff GameState for this fixture, using both teams' stored tactics."""
        from .kits import match_kits

        home = self.team(fixture.home_id)
        away = self.team(fixture.away_id)
        home_kit, away_kit = match_kits(home.name, away.name)
        state = build_test_state(
            match_id=f"md{fixture.matchday}-{home.name}-v-{away.name}",
            seed=self.match_seed(fixture),
            home_name=home.name,
            away_name=away.name,
            home_tactics=home.tactics,
            away_tactics=away.tactics,
            home_kit=home_kit,
            away_kit=away_kit,
        )
        # Players are built fresh for every fixture, so stored overrides have to
        # be re-applied or they die with the previous match.
        _apply_player_biases(state.home_team, home.preset)
        _apply_player_biases(state.away_team, away.preset)
        from .decisions import mind as _mind
        state.home_team.mind = _mind.make(dict(home.mind) or None)
        state.away_team.mind = _mind.make(dict(away.mind) or None)
        return state

    def record(
        self,
        fixture: Fixture,
        home_goals: int,
        away_goals: int,
        stats: MatchStats | None = None,
    ) -> None:
        """Store a finished result, and its stats when the caller has them.

        `stats` is optional so the table-only tests can record a scoreline
        without fabricating a MatchStats, but both real callers -- the headless
        advance and the user's own finished match -- pass it.
        """
        fixture.home_goals = home_goals
        fixture.away_goals = away_goals
        fixture.played = True
        if stats is not None:
            fixture.stats = stats

    def start_next_season(self) -> SeasonRecord:
        """Close a finished season and open the next, by the ladder's rules (the
        user, 2026-11-14): the winner of each league goes up and the last goes
        down. Then, by the league an AI side will play in NEXT season: League 4
        is crossed with a random side of Leagues 1-2 (1..3 differing sliders
        taken, its own formation kept) and one slider nudged; League 5 varies
        1..5 sliders; League 6 becomes a fresh side. A league winner, a
        runner-up and the user's side are never changed. Each league gets a new
        double round-robin."""
        if not self.finished:
            raise ValueError("the season is not over")
        rng = np.random.default_rng([abs(int(self.seed)), 16, self.season])
        lowest = self.divisions
        tables = {d: self.table(d) for d in range(1, lowest + 1)}
        promoted: list[int] = []
        relegated: list[int] = []
        kept: set[int] = set()
        for d, rows in tables.items():
            for i, row in enumerate(rows):
                team = self.team(row.team_id)
                if i < PROMOTED and d > 1:
                    team.division = d - 1
                    promoted.append(team.team_id)
                elif i >= len(rows) - PROMOTED and d < lowest:
                    team.division = d + 1
                    relegated.append(team.team_id)
                if i <= 1:
                    kept.add(team.team_id)        # the winner and the runner-up keep their tactics
        changes: dict[int, list[tuple[str, float, float]]] = {}
        notes: dict[int, str] = {}
        # In table order of the season just played, so a seed varies the same.
        for row in (r for d in sorted(tables) for r in tables[d]):
            team = self.team(row.team_id)
            if team.is_user or team.team_id in kept or team.division <= lowest - 3:
                continue
            if team.division == lowest:
                was = team.preset.tactics
                now = fresh_tactics(rng)
                team.preset = TacticsPreset(name="Default", tactics=now)
                changes[team.team_id] = [
                    (s, float(getattr(was, s)), float(getattr(now, s))) for s in ALL_SLIDERS
                    if abs(float(getattr(was, s)) - float(getattr(now, s))) > 1e-9
                ]
                notes[team.team_id] = f"made fresh: {was.formation} to {now.formation}"
            elif team.division == lowest - 1:
                changes[team.team_id] = vary_sliders(team.preset.tactics, rng)
                notes[team.team_id] = "varied"
            else:
                # A donor from next season's Leagues 1 and 2 (their tactics never change here).
                donors = [t for t in self.teams if t.division <= 2 and t.team_id != team.team_id]
                donor = donors[int(rng.integers(len(donors)))]
                taken = cross_sliders(team.preset.tactics, donor.preset.tactics, rng)
                changes[team.team_id] = taken + nudge_sliders(team.preset.tactics, rng, count=1)
                notes[team.team_id] = f"crossed with {donor.name}"
        record = SeasonRecord(
            season=self.season, tables=tables, promoted=promoted,
            relegated=relegated, changes=changes, notes=notes,
        )
        self.history.append(record)
        self.season += 1
        for team in self.teams:
            team.division_history.append(team.division)
        self.fixtures = season_fixtures(self.teams, self.seed, self.season)
        return record


def _apply_player_biases(team, preset: TacticsPreset) -> None:
    """Write a preset's stored overrides onto a freshly built squad."""
    for slot, player in enumerate(team.players):
        stored = preset.player_biases.get(slot)
        if not stored:
            continue
        for field_name in PLAYER_BIAS_FIELDS:
            if field_name in stored:
                setattr(player, field_name, stored[field_name])
    # A depth or breadth override moves a station, so the shape has to be
    # rebuilt -- otherwise the override is stored but invisible until something
    # else triggers a restation.
    if any(
        f in biases
        for biases in preset.player_biases.values()
        for f in ("bias_offensiveness", "bias_breadth", "bias_compactness")
    ):
        from .formations import apply_formation

        apply_formation(team)
        # This runs before kick-off, so the moved stations are where the
        # players START, exactly as build_test_state places them -- not a
        # spot they jog to after the whistle. The kick-off taker keeps the
        # centre spot.
        for player in team.players:
            if not player.has_ball:
                player.pos = player.assigned_pos.copy()


def capture_player_biases(team) -> dict[int, dict[str, float]]:
    """Read a squad's overrides back into storable form, keyed by slot.

    Only set values are kept: storing the Nones would be indistinguishable from
    an explicit override at the team default, and clearing one would then never
    take effect.
    """
    captured: dict[int, dict[str, float]] = {}
    for slot, player in enumerate(team.players):
        values = {
            name: getattr(player, name)
            for name in PLAYER_BIAS_FIELDS
            if getattr(player, name) is not None
        }
        if values:
            captured[slot] = values
    return captured


# Few sliders per team (the user, 2026-11-05: "no more complete randomness ...
# choose a random number of parameters up to 5 and only vary them, so I can
# judge things better"). Each AI side varies 1..VARIED_MAX sliders, chosen at
# random from all of them; the rest stay at 1.0. A varied one is set clearly
# off neutral -- 2 ** +-U(VARIED_LOG2_MIN, 1), so 0.5..0.84 or 1.19..2.0 --
# since a draw of 1.05 would show nothing; Possession only upward, as below 1.0
# it does nothing yet. FB_TOURNEY_VARIED=0: every slider drawn, as before.
VARIED_MAX = int(__import__("os").environ.get("FB_TOURNEY_VARIED", "5"))
VARIED_LOG2_MIN = 0.25
ALL_SLIDERS: tuple[str, ...] = _RANDOM_SLIDERS + ("possession", "crossing", "lofted") + _LATER_SLIDERS


def vary_sliders(
    tactics: TeamTactics, rng: np.random.Generator, max_count: int | None = None,
) -> list[tuple[str, float, float]]:
    """Give 1..max_count (VARIED_MAX) random sliders a new value clearly off
    neutral -- 2 ** +-U(VARIED_LOG2_MIN, 1), Possession only upward -- and leave
    the rest as they are. Returns (slider, old, new) for each one changed."""
    top = VARIED_MAX if max_count is None else max_count
    k = int(rng.integers(1, max(1, top) + 1))
    chosen = tuple(str(x) for x in rng.choice(ALL_SLIDERS, size=k, replace=False))
    changed: list[tuple[str, float, float]] = []
    for slider in chosen:
        size = float(rng.uniform(VARIED_LOG2_MIN, 1.0))
        up = slider == "possession" or bool(rng.random() < 0.5)
        value = min(TACTIC_BIAS_MAX, max(TACTIC_BIAS_MIN, 2.0 ** (size if up else -size)))
        changed.append((slider, float(getattr(tactics, slider)), value))
        setattr(tactics, slider, value)
    return changed


def few_varied_sliders(tactics: TeamTactics, rng: np.random.Generator) -> tuple[str, ...]:
    """Set every slider to 1.0 but 1..VARIED_MAX random ones, which are set
    clearly off neutral. Returns the varied ones. The formation is untouched."""
    for slider in ALL_SLIDERS:
        setattr(tactics, slider, 1.0)
    return tuple(slider for slider, _, _ in vary_sliders(tactics, rng))


def cross_sliders(tactics: TeamTactics, donor: TeamTactics, rng: np.random.Generator) -> list[tuple[str, float, float]]:
    """1..CROSS_MAX of the sliders in which the side and the donor differ take
    the donor's value (also the donor's neutral value where the side has an
    odd one). The formation stays the side's own."""
    differ = [s for s in ALL_SLIDERS if abs(float(getattr(tactics, s)) - float(getattr(donor, s))) > 1e-9]
    if not differ:
        return []
    k = min(len(differ), int(rng.integers(1, CROSS_MAX + 1)))
    out: list[tuple[str, float, float]] = []
    for slider in (str(x) for x in rng.choice(differ, size=k, replace=False)):
        old, new = float(getattr(tactics, slider)), float(getattr(donor, slider))
        setattr(tactics, slider, new)
        out.append((slider, old, new))
    return out


def nudge_sliders(tactics: TeamTactics, rng: np.random.Generator, count: int | None = None) -> list[tuple[str, float, float]]:
    """1 or 2 sliders (or `count`) moved a little from where they are."""
    k = int(rng.integers(1, 3)) if count is None else count
    out: list[tuple[str, float, float]] = []
    for slider in (str(x) for x in rng.choice(ALL_SLIDERS, size=k, replace=False)):
        old = float(getattr(tactics, slider))
        low = 1.0 if slider == "possession" else TACTIC_BIAS_MIN      # possession does nothing below 1
        size = float(rng.uniform(*NUDGE_LOG2))
        up = bool(rng.random() < 0.5)
        new = old * 2.0 ** (size if up else -size)
        if new > TACTIC_BIAS_MAX or new < low:                         # at the limit: the other way
            new = old * 2.0 ** (-size if up else size)
        new = min(TACTIC_BIAS_MAX, max(low, new))
        setattr(tactics, slider, new)
        out.append((slider, old, new))
    return out


def fresh_tactics(rng: np.random.Generator) -> TeamTactics:
    """How a new side is made: a random formation, every slider neutral but
    1..5, which are set clearly off neutral."""
    tactics = TeamTactics()
    names = sorted(FORMATIONS)
    tactics.formation = names[int(rng.integers(len(names)))]
    few_varied_sliders(tactics, rng)
    return tactics


def season_fixtures(teams: list[TournamentTeam], seed: int, season: int) -> list[Fixture]:
    """Every league's double round-robin for one season, on shared matchdays.
    The order within a league is shuffled per season, so who meets whom when
    changes from one season to the next."""
    rng = np.random.default_rng([abs(int(seed)), 7, season])
    fixtures: list[Fixture] = []
    for division in sorted({t.division for t in teams}):
        ids = [t.team_id for t in teams if t.division == division]
        ids = [ids[int(i)] for i in rng.permutation(len(ids))]
        for fixture in build_fixtures(ids, rng):
            fixture.division = division
            fixtures.append(fixture)
    fixtures.sort(key=lambda f: (f.matchday, f.division))
    return fixtures


def create_tournament(seed: int = 0, user_team_index: int = 0) -> Tournament:
    """This build's game: the sides of the mind ladder after its season 131, each
    with its mind frozen, and Freiburg (the engine's own mind) as the user's
    side. Only tactics change. `seed` and `user_team_index` are not used."""
    return ladder_tournament()


def ladder_tournament() -> Tournament:
    """The ladder's sides, leagues and tactics at the start of its current
    season (ladder_start.py), all fixtures unplayed, the finished seasons as
    history."""
    from . import ladder_start as L

    teams: list[TournamentTeam] = []
    for index, name in enumerate(CITY_NAMES):
        division, formation, sliders = L.TEAMS[name]
        tactics = TeamTactics()
        tactics.formation = formation
        for slider, value in sliders.items():
            setattr(tactics, slider, float(value))
        mind = L.MINDS[name]
        teams.append(TournamentTeam(
            team_id=index + 1, name=name, is_user=name == L.USER,
            preset=TacticsPreset(name="Default", tactics=tactics),
            division=division, division_history=[division],
            mind=dict(mind["values"]), mind_label=mind["label"], mind_how=mind["how"],
        ))
    ids = {t.name: t.team_id for t in teams}
    history = [
        SeasonRecord(
            season=season,
            tables={d: [TableRow(ids[n], n, w + dr + l, w, dr, l, gf, ga) for n, w, dr, l, gf, ga in rows]
                    for d, rows in tables.items()},
            promoted=[ids[n] for n in up], relegated=[ids[n] for n in down],
            changes={ids[n]: [tuple(m) for m in moves] for n, (_, moves) in changed.items()},
            notes={ids[n]: note for n, (note, _) in changed.items()},
        )
        for season, tables, up, down, changed in L.HISTORY
    ]
    return Tournament(
        seed=L.SEED, teams=teams, fixtures=season_fixtures(teams, L.SEED, L.SEASON),
        user_team_id=ids[L.USER], season=L.SEASON, history=history,
    )


def random_tournament(seed: int = 0, user_team_index: int = 0) -> Tournament:
    """24 teams with German city names in leagues drawn at random; every
    side but the user's gets a random tactical identity, kept until it is
    relegated."""
    rng = np.random.default_rng(seed)
    possession_rng = np.random.default_rng([abs(int(seed)), 1])
    style_rng = np.random.default_rng([abs(int(seed)), 2])
    later_rng = np.random.default_rng([abs(int(seed)), 3])
    varied_rng = np.random.default_rng([abs(int(seed)), 4])
    names = list(CITY_NAMES)
    teams: list[TournamentTeam] = []
    for index, name in enumerate(names):
        is_user = index == user_team_index
        # The user's side starts neutral -- their tactics are theirs to choose,
        # and a randomised starting point would be a hidden handicap.
        tactics = TeamTactics() if is_user else random_tactics(rng)
        if not is_user:
            tactics.possession = random_possession(possession_rng)
            tactics.crossing, tactics.lofted = random_ball_style(style_rng)
            random_later_sliders(tactics, later_rng)
            if VARIED_MAX > 0:
                # The full draw above still runs, so a seed's formations and
                # fixtures are what they were; then all but a few go back to 1.0.
                few_varied_sliders(tactics, varied_rng)
        teams.append(
            TournamentTeam(
                team_id=index + 1,
                name=name,
                is_user=is_user,
                preset=TacticsPreset(name="Default", tactics=tactics),
            )
        )
    order = np.random.default_rng([abs(int(seed)), 5]).permutation(len(teams))
    for place, index in enumerate(order):
        teams[int(index)].division = 1 + place // DIVISION_SIZE
        teams[int(index)].division_history = [teams[int(index)].division]
    # The user's side always starts in the lowest league (the user,
    # 2026-11-09): if the draw put it higher, it swaps places with the first
    # side drawn into League 4, and the rest of the draw stands.
    user = teams[user_team_index]
    if user.division != DIVISIONS:
        other = next(t for t in teams if t.division == DIVISIONS)
        other.division, user.division = user.division, DIVISIONS
        other.division_history = [other.division]
        user.division_history = [user.division]
    fixtures = season_fixtures(teams, seed, 1)
    return Tournament(
        seed=seed,
        teams=teams,
        fixtures=fixtures,
        user_team_id=teams[user_team_index].team_id,
    )


def squad_of(team: TournamentTeam) -> list:
    """The eleven a match would field for this team, built exactly as
    build_match builds them (stored tactics, then the stored per-slot
    overrides), attacking to the right. Their assigned_pos is the station the
    shape gives them at kick-off. Read-only: nothing here touches the team."""
    state = build_test_state(seed=0, kickoff_team=1, home_tactics=team.tactics)
    _apply_player_biases(state.home_team, team.preset)
    return state.home_team.players


def place_slot(team: TournamentTeam, slot: int, x: float, y: float) -> None:
    """Move one of the team's players so his kick-off station (what the Team
    page shows: depth, breadth, compactness and his own overrides applied,
    attacking right) lands on (x, y), or as near as the limits allow.

    What is stored is the slot in formation coordinates, under the sliders --
    so the sliders keep acting on the custom shape. That means inverting the
    station transform, which is solved numerically: a few Newton steps on each
    axis, each slope measured by building the squad again.
    """
    from .formations import clamp_custom, formation_slots

    tactics = team.preset.tactics
    slots = formation_slots(tactics.formation, tactics.custom_slots)
    if not 0 <= slot < len(slots):
        raise ValueError(f"Slot {slot} is outside the squad (0-{len(slots) - 1})")
    if slots[slot][0] == "GK":
        raise ValueError("The keeper's station cannot be moved")
    custom = {s: (sx, sy) for s, sx, sy in tactics.custom_slots}

    def station(bx: float, by: float):
        custom[slot] = (bx, by)
        tactics.custom_slots = tuple((s, cx, cy) for s, (cx, cy) in sorted(custom.items()))
        return squad_of(team)[slot].assigned_pos

    bx, by = clamp_custom(slots[slot][1], slots[slot][2])
    for _ in range(12):
        p = station(bx, by)
        ex, ey = x - float(p[0]), y - float(p[1])
        if abs(ex) < 0.05 and abs(ey) < 0.05:
            break
        q = station(*clamp_custom(bx + 1.0, by + 1.0))
        sx = float(q[0] - p[0]) if bx + 1.0 <= 100.0 else 1.0
        sy = float(q[1] - p[1])
        # A flat slope means a clamp (touchline, goal line): step plainly.
        sx = sx if abs(sx) > 0.2 else 1.0
        sy = sy if abs(sy) > 0.2 else 1.0
        nbx, nby = clamp_custom(bx + ex / sx, by + ey / sy)
        if abs(nbx - bx) < 1e-6 and abs(nby - by) < 1e-6:
            break
        bx, by = nbx, nby
    station(bx, by)


RUN_MIN_M = 2.0


def set_run(team: TournamentTeam, slot: int, x: float, y: float) -> None:
    """Draw one player's run (decisions/runs.py): from his kick-off station,
    as the Team page shows it, to (x, y). Stored as the offset from the
    station, attacking right, so it moves with him and with the shape. A run
    shorter than RUN_MIN_M removes his arrow."""
    from .constants import PITCH_LENGTH, PITCH_WIDTH

    tactics = team.preset.tactics
    squad = squad_of(team)
    if not 0 <= slot < len(squad):
        raise ValueError(f"Slot {slot} is outside the squad (0-{len(squad) - 1})")
    if squad[slot].position == "GK":
        raise ValueError("The keeper does not make runs")
    x = min(max(float(x), 0.0), PITCH_LENGTH)
    y = min(max(float(y), 0.0), PITCH_WIDTH)
    sx, sy = (float(v) for v in squad[slot].assigned_pos)
    runs = {int(s): (dx, dy) for s, dx, dy in getattr(tactics, "custom_runs", ())}
    if ((x - sx) ** 2 + (y - sy) ** 2) ** 0.5 < RUN_MIN_M:
        runs.pop(slot, None)
    else:
        runs[slot] = (round(x - sx, 2), round(y - sy, 2))
    tactics.custom_runs = tuple((s, dx, dy) for s, (dx, dy) in sorted(runs.items()))


def clear_run(team: TournamentTeam, slot: int) -> None:
    tactics = team.preset.tactics
    tactics.custom_runs = tuple(r for r in getattr(tactics, "custom_runs", ()) if int(r[0]) != slot)


def reset_runs(team: TournamentTeam) -> None:
    team.preset.tactics.custom_runs = ()


def reset_slots(team: TournamentTeam) -> None:
    """Back to the formation's own stations."""
    team.preset.tactics.custom_slots = ()
