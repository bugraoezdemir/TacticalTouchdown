"""Players who learn by trying (training mode, first attribute).

Design: WS-FB/workplan/training_mode/DESIGN.md. The user, 2026-11-11: players
improve their DECISIONS from what their own decisions achieved; success is the
decision's own goal, graded by how much it achieved (and failures by what they
cost); start with one attribute, train it in many games with shuffled teams
and varied tactics, and watch how it evolves.

The first attribute is `through_ball_judgement`: when and where a ball in
behind works for this player.

What a player has (PlayerProfile): a German name, two innate traits that do
not train (learning_rate, curiosity) and, per attribute, a table of SITUATION
CELLS -- passer's zone x pressure on him x length of the ball, 12 cells. Each
cell holds what he has learned there, as corrections to the engine's own
estimates:

  dp    -- P: does it come off more (+) or less (-) often than the engine thinks
  dv    -- V: when it comes off, is the chance it makes worth more or less than
           the engine thinks (a share: +0.2 = 20% more)
  cost  -- what a failure here has cost him (the danger of the ball lost)
  n     -- how much experience is behind it

Read (`adjust`), the corrections are weighed by experience, n / (n + PRIOR_N),
and capped, so a player with little experience plays the engine's judgement.
Curiosity raises a cell he has tried little (`CURIOSITY_GAIN`).

Learned (`resolve`), from SURPRISE: the outcome against the engine's own
expectation, at the player's learning rate. Success is judged when the
through ball's runner -- or anyone -- next has the ball, or it goes dead:

  the runner first          success; the chance it made, valued with the
                            engine's own through-ball value at the moment he
                            meets it (on_ball._through_chance: how far out,
                            how free, keeper alone)
  a team-mate first         failure, no cost
  an opponent first         failure; cost = the danger of the ball lost there
  out of play / offside     failure; a share of that danger

Profiles change only when PLAYERS have them (Player.profile); without, the
game is exactly as before.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from .constants import PITCH_LENGTH

ATTRIBUTES = ("through_ball_judgement",)

# The control for measuring: every through ball is logged and judged, but
# nobody learns and nothing is corrected (FB_LEARN_FROZEN=1).
FROZEN = os.environ.get("FB_LEARN_FROZEN", "0") == "1"

PRIOR_N          = 6.0     # experience at which a correction counts half
CURIOSITY_GAIN   = 0.30    # a cell never tried is raised by up to this x curiosity
CAP_DP           = 0.30    # P moves at most this far
CAP_DV           = 0.60    # V moves at most this share either way
COST_WEIGHT      = 1.0     # how much a learned failure cost counts against the option
OUT_COST_SHARE   = 0.3     # a ball out of play / offside costs this share of the danger there
WINDOW_TICKS     = 180     # a through ball not resolved within 6 s is dropped
FORGET_PER_GAME  = 0.97    # between games every correction fades this much toward zero
PRESSED_M        = 4.0     # an opponent this close to the passer: pressed
LONG_M           = 25.0    # (unused since the cells are zone x pressure)
THROUGH_FORWARD_M = 5.0    # a through ball goes at least this far forward
ETA              = 3.0     # tendency step: exp(learning_rate x ETA x advantage) per ball
TENDENCY_MIN, TENDENCY_MAX = 0.5, 2.0


# ── Profiles ──────────────────────────────────────────────────────────────────

@dataclass(slots=True)
class Cell:
    n: float = 0.0
    dp: float = 0.0
    dv: float = 0.0
    cost: float = 0.0


@dataclass(slots=True)
class PlayerProfile:
    name: str
    learning_rate: float = 0.1
    curiosity: float = 1.0
    tables: dict = field(default_factory=dict)      # attribute -> {cell key: Cell}
    # His through-ball tendency per situation, like a personal slider: it
    # multiplies a through ball's score (1.0 = the engine's judgement). Starts
    # at his habit (`start`) everywhere; moved by experience (_learn).
    start: float = 1.0
    tendency: dict = field(default_factory=dict)     # cell key -> [tendency, tries]

    def tendency_of(self, key: str) -> float:
        return self.tendency.setdefault(key, [self.start, 0.0])[0]

    def cell(self, attribute: str, key: str) -> Cell:
        table = self.tables.setdefault(attribute, {})
        c = table.get(key)
        if c is None:
            c = table[key] = Cell()
        return c

    def to_json(self) -> dict:
        return {"name": self.name, "learning_rate": self.learning_rate, "curiosity": self.curiosity,
                "start": self.start, "tendency": self.tendency,
                "tables": {a: {k: [c.n, c.dp, c.dv, c.cost] for k, c in t.items()}
                           for a, t in self.tables.items()}}

    @staticmethod
    def from_json(d: dict) -> "PlayerProfile":
        p = PlayerProfile(d["name"], d["learning_rate"], d["curiosity"])
        p.start = d.get("start", 1.0)
        p.tendency = {k: list(v) for k, v in d.get("tendency", {}).items()}
        p.tables = {a: {k: Cell(*v) for k, v in t.items()} for a, t in d["tables"].items()}
        return p


FIRST_NAMES = (
    "Lukas", "Jonas", "Leon", "Finn", "Elias", "Paul", "Ben", "Felix", "Noah", "Luis",
    "Maximilian", "Moritz", "Tim", "Jan", "Niklas", "Julian", "Philipp", "Tobias", "Florian", "Simon",
    "David", "Fabian", "Sebastian", "Daniel", "Alexander", "Matthias", "Stefan", "Christian", "Markus", "Andreas",
    "Michael", "Thomas", "Johannes", "Dominik", "Patrick", "Kevin", "Marcel", "Dennis", "Sven", "Kai",
    "Lars", "Nils", "Henrik", "Malte", "Till", "Jannik", "Marvin", "Robin", "Benedikt", "Konstantin",
    "Valentin", "Vincent", "Anton", "Emil", "Theo", "Oskar", "Karl", "Friedrich", "Erik", "Hannes",
)
SURNAMES = (
    "Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Wagner", "Becker", "Schulz", "Hoffmann",
    "Schäfer", "Koch", "Bauer", "Richter", "Klein", "Wolf", "Schröder", "Neumann", "Schwarz", "Zimmermann",
    "Braun", "Krüger", "Hofmann", "Hartmann", "Lange", "Schmitt", "Werner", "Schmitz", "Krause", "Meier",
    "Lehmann", "Schmid", "Schulze", "Maier", "Köhler", "Herrmann", "König", "Walter", "Mayer", "Huber",
    "Kaiser", "Fuchs", "Peters", "Lang", "Scholz", "Möller", "Weiß", "Jung", "Hahn", "Schubert",
    "Vogel", "Friedrich", "Keller", "Günther", "Frank", "Berger", "Winkler", "Roth", "Beck", "Lorenz",
    "Baumann", "Franke", "Albrecht", "Schuster", "Simon", "Ludwig", "Böhm", "Winter", "Kraus", "Martin",
    "Krämer", "Vogt", "Stein", "Jäger", "Otto", "Sommer", "Groß", "Seidel", "Heinrich", "Brandt",
)

SQUAD_SIZE = 22


def make_squad(seed: int, size: int = SQUAD_SIZE) -> list[PlayerProfile]:
    """A squad of `size` players with German names, unique in the squad, and
    innate traits drawn per player: learning_rate 0.05..0.20, curiosity 0.5..1.5.
    Players 0 and 1 are the keepers (the first of each XI)."""
    rng = np.random.default_rng([abs(int(seed)), 77])
    names: set[str] = set()
    squad = []
    while len(squad) < size:
        name = f"{FIRST_NAMES[int(rng.integers(len(FIRST_NAMES)))]} {SURNAMES[int(rng.integers(len(SURNAMES)))]}"
        if name in names:
            continue
        names.add(name)
        squad.append(PlayerProfile(name=name,
                                   learning_rate=float(rng.uniform(0.05, 0.20)),
                                   curiosity=float(rng.uniform(0.5, 1.5)),
                                   # His habit: 0.6..1.6, even on a log scale.
                                   start=float(np.exp(rng.uniform(np.log(0.6), np.log(1.6))))))
    return squad


def save_squad(squad: list[PlayerProfile], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump([p.to_json() for p in squad], f, ensure_ascii=False)


def load_squad(path: str) -> list[PlayerProfile]:
    with open(path, encoding="utf-8") as f:
        return [PlayerProfile.from_json(d) for d in json.load(f)]


def forget(squad: list[PlayerProfile]) -> None:
    """Between games every lesson fades a little toward the engine's judgement."""
    for p in squad:
        for table in p.tables.values():
            for c in table.values():
                c.n *= FORGET_PER_GAME
                c.dp *= FORGET_PER_GAME
                c.dv *= FORGET_PER_GAME
                c.cost *= FORGET_PER_GAME


# ── Situations ────────────────────────────────────────────────────────────────

def is_proper_through(cand, player, state) -> bool:
    """A through ball as football means it (the user, 2026-11-11): a ball into
    a team-mate's run, played forward (THROUGH_FORWARD_M), landing behind at
    least one outfield defender who is goal-side of the receiver now."""
    if not (cand.kind == "pass" and cand.is_runway and not cand.is_cross and not cand.is_clearance
            and cand.recipient_id is not None):
        return False
    team = state.get_team(player.team_id)
    if team.direction == 1:
        def d(x):
            return float(x)
    else:
        def d(x):
            return PITCH_LENGTH - float(x)
    if d(cand.target[0]) - d(player.pos[0]) < THROUGH_FORWARD_M:
        return False
    receiver = state.get_player(cand.recipient_id)
    rd, td = d(receiver.pos[0]), d(cand.target[0])
    return any(rd < d(o.pos[0]) < td for o in state.opponents_of(player.team_id) if o.position != "GK")


def through_cell(player, target, state) -> str:
    """zone|pressure for a through ball played by `player` (target unused)."""
    team = state.get_team(player.team_id)
    own_goal_x = 0.0 if team.direction == 1 else PITCH_LENGTH
    up = abs(float(player.pos[0]) - own_goal_x)
    zone = "own" if up < PITCH_LENGTH / 3.0 else ("mid" if up < 2.0 * PITCH_LENGTH / 3.0 else "final")
    near = min((float(np.hypot(*(o.pos - player.pos))) for o in state.opponents_of(player.team_id)),
               default=99.0)
    pressure = "pressed" if near < PRESSED_M else "free"
    return f"{zone}|{pressure}"


# ── Reading what he has learned ───────────────────────────────────────────────

def weight(c: Cell) -> float:
    return c.n / (c.n + PRIOR_N)


def adjust(cand, player, attribute: str, training: bool) -> None:
    """Apply his corrections to a scored candidate (p, v, context already set):
    remember the engine's own P and V on it for the log, then correct P and V,
    charge a learned failure cost, and raise an untried cell by his curiosity
    (fully in training, a third of it in a match)."""
    # Tendency learning (2026-11-11): P and V stay the engine's; his own
    # through-ball tendency in this situation scales the option, as a personal
    # slider would. The frozen control keeps its starting habits.
    cand.raw_p, cand.raw_v = cand.p, cand.v
    cand.context *= player.profile.tendency_of(cand.learn_cell)


# ── The alternative he passed up ─────────────────────────────────────────────

_DECISION: dict = {"key": None, "cands": []}


def begin_decision(player, state) -> None:
    _DECISION["key"] = (player.player_id, state.tick)
    _DECISION["cands"] = []


def note(cand, player, state) -> None:
    if _DECISION["key"] == (player.player_id, state.tick):
        _DECISION["cands"].append(cand)


def alternative(best, player, state) -> float:
    """What the best option other than a through ball was worth (P x V, the
    engine's own estimate, scored in full: the search may have left some at an
    upper bound)."""
    from .decisions.on_ball import score_candidate

    if _DECISION["key"] != (player.player_id, state.tick):
        return float("nan")
    cands = list(_DECISION["cands"])
    seen, alt = set(), 0.0
    for c in cands:
        if c is best or id(c) in seen or c.learn_cell is not None:
            continue
        seen.add(id(c))
        if c.kind == "pass" and c.recipient_id is not None and c.reception == 1.0:
            c.reception = None
        score_candidate(c, player, state)
        if c.learn_cell is None:
            alt = max(alt, c.p * c.v)
    return alt


# ── The log and the lessons ───────────────────────────────────────────────────

@dataclass(slots=True)
class Attempt:
    attribute: str
    passer_id: int
    receiver_id: int | None
    team_id: int
    cell: str
    raw_p: float
    raw_v: float
    struck_tick: int
    from_pos: np.ndarray
    through: bool = False      # beyond the last line: valued as the chance it makes
    alt: float = 0.0           # the best other option's P x V when he chose it
    # Filled in when it is resolved.
    outcome: str = ""          # "runner", "mate", "opponent", "dead", "timeout"
    success: bool = False
    gain: float = 0.0
    cost: float = 0.0
    at: np.ndarray | None = None


def open_attempt(state, player, action) -> None:
    """A through ball has just left his foot (game_loop, on the kick)."""
    cell, raw_p, raw_v, through, alt = action.learn
    state.learn_open.append(Attempt(
        attribute="through_ball_judgement", passer_id=player.player_id,
        receiver_id=action.receiver_id, team_id=player.team_id, cell=cell,
        raw_p=raw_p, raw_v=raw_v, struck_tick=state.tick, from_pos=player.pos.copy(),
        through=through, alt=alt,
    ))


def observe(state) -> None:
    """After possession is resolved each tick: settle the attempts whose ball
    has reached somebody, gone dead, or run out of time."""
    if not state.learn_open:
        return
    owner = state.get_ball_owner()
    dead = state.restart_pause > 0 or getattr(state, "restart_setup", None) is not None
    still = []
    for a in state.learn_open:
        if state.tick - a.struck_tick > WINDOW_TICKS:
            a.outcome = "timeout"
        elif owner is not None and state.tick > a.struck_tick:
            if owner.player_id == a.receiver_id:
                a.outcome, a.success = "runner", True
                a.gain = _chance_now(state, owner, a)
            elif owner.team_id == a.team_id:
                a.outcome = "mate"
            else:
                a.outcome = "opponent"
                a.cost = _danger_of_loss(state, a.team_id, owner.pos)
            a.at = owner.pos.copy()
        elif dead:
            a.outcome = "dead"
            a.cost = OUT_COST_SHARE * _danger_of_loss(state, a.team_id, state.ball.pos)
            a.at = state.ball.pos.copy()
        else:
            still.append(a)
            continue
        if a.outcome != "timeout":
            _learn(state, a)
        state.learn_done.append(a)
    state.learn_open = still


def _chance_now(state, runner, a) -> float:
    """What the ball he has just met is worth, by the same formula the engine
    used to value it before it was played, now with him where he met it and
    the defenders where they are: a ball beyond the last line as the chance it
    makes (on_ball._through_chance), any other ball into space as where it got
    him, times the opponents it took out of the game from where it was played
    (penetration and goal-side, value.py)."""
    from .decisions.candidates import Candidate
    from .decisions.on_ball import _through_chance
    from .constants import BALL_FRICTION_COEFF, PASS_CONTINUATION_DISCOUNT
    from .decisions.value import goalside_value, penetration_value, position_value

    team = state.get_team(runner.team_id)
    goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
    opponents = state.opponents_of(runner.team_id)
    if a.through:
        probe = Candidate(kind="pass", target=runner.pos.copy(), speed=0.0,
                          friction=BALL_FRICTION_COEFF, recipient_id=runner.player_id, is_runway=True)
        return PASS_CONTINUATION_DISCOUNT * max(position_value(runner.pos, goal_x),
                                                _through_chance(probe, state, opponents, goal_x))
    return (PASS_CONTINUATION_DISCOUNT * position_value(runner.pos, goal_x)
            * penetration_value(a.from_pos, runner.pos, opponents, goal_x)
            * goalside_value(a.from_pos, runner.pos, opponents, goal_x))


def _danger_of_loss(state, team_id: int, at) -> float:
    """The danger to `team_id` of the other side having the ball at `at`."""
    from .decisions.value import threat

    team = state.get_team(team_id)
    own_goal_x = 0.0 if team.direction == 1 else PITCH_LENGTH
    return float(threat(np.asarray(at, dtype=float), own_goal_x))


def _learn(state, a: Attempt) -> None:
    passer = next((p for p in state.all_players() if p.player_id == a.passer_id), None)
    if FROZEN or passer is None or getattr(passer, "profile", None) is None:
        return
    if a.alt != a.alt:            # nan: no alternative known
        return
    profile = passer.profile
    entry = profile.tendency.setdefault(a.cell, [profile.start, 0.0])
    # What it achieved (the gain, or minus what the failure cost) against the
    # option he passed up: better, and he tries it a little more here; worse,
    # a little less.
    advantage = (a.gain if a.success else -a.cost) - a.alt
    entry[0] = float(min(TENDENCY_MAX, max(TENDENCY_MIN,
                         entry[0] * np.exp(profile.learning_rate * ETA * advantage))))
    entry[1] += 1.0
