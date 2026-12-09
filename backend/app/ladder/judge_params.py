"""A player's judgement parameters (training engine, 2026-11-22).

Every value is 0 for the engine's own judgement. Per player:
  p:<kind>   shift of the chance he sees for an option of that kind, on the log-odds scale
  v:<kind>   scale of the worth he sees for it, as log2 (+1 = twice, -1 = half)
             kinds: pass_short, pass_long, pass_air, pass_space, cross, dribble_walk, dribble_run, dribble_sprint, shot
             (applied where the option's utility is formed, judgement.seen, as the intelligence dial does)
  g:<gene>   the mind genes that bend a judgement (judgement catalogue, section H), as log2 of the gene (gene 2^x,
             held in 0.5 .. 2): first-time strike doubts, touch jump, aim-off, cross reading, challenger fear, the race to
             a run spot, coming to the ball, a defender's reach doubt and outlet reading, the keeper's sweeping margin
"""
import math

KINDS = ["pass_short", "pass_long", "pass_air", "pass_space", "cross", "dribble_walk", "dribble_run", "dribble_sprint", "shot"]
GENES = ["pace_doubt", "blind_air", "blind_ground", "touch_jump", "aim_off", "cross_blind", "cross_pace", "challenger_fear",
         "race_sureness", "come_to_ball", "reach_doubt", "outlet_read", "gk_sweep", "finisher_freedom"]
NAMES = [f"p:{k}" for k in KINDS] + [f"v:{k}" for k in KINDS] + [f"g:{g}" for g in GENES]
DIM = len(NAMES)
P_CAP, V_CAP, G_CAP = 3.0, 1.5, 1.0
SHORT_M = 15.0

JUDGE = {}           # player_id -> parameter vector (list or array of DIM), for the players who judge for themselves
_ORIG = {}


def clip(theta):
    import numpy as np
    t = np.array(theta, float)
    nk = len(KINDS)
    t[:nk] = np.clip(t[:nk], -P_CAP, P_CAP)
    t[nk:2 * nk] = np.clip(t[nk:2 * nk], -V_CAP, V_CAP)
    t[2 * nk:] = np.clip(t[2 * nk:], -G_CAP, G_CAP)
    return t


def kind_of(c, player):
    if c.kind == "shot":
        return "shot"
    if c.kind == "dribble":
        return "dribble_" + (c.pace if c.pace in ("walk", "run", "sprint") else "run")
    if c.kind != "pass" or c.is_clearance or c.speed <= 0.0:
        return None
    if c.is_cross:
        return "cross"
    if c.is_runway:
        return "pass_space"
    if c.vz > 0.0:
        return "pass_air"
    d = math.hypot(float(c.target[0]) - float(player.pos[0]), float(c.target[1]) - float(player.pos[1]))
    return "pass_short" if d < SHORT_M else "pass_long"


_IX = {k: i for i, k in enumerate(KINDS)}


def mind_for(theta):
    """The player's Mind for the gene part of `theta` (None when every gene is the engine's)."""
    from app.engine.decisions import mind as M
    nk = len(KINDS)
    genes = {g: 2.0 ** float(x) for g, x in zip(GENES, theta[2 * nk:]) if abs(float(x)) > 1e-12}
    return M.Mind(genes) if genes else None


def install():
    if _ORIG:
        return
    from app.engine.decisions import judgement
    _ORIG["seen"] = judgement.seen

    def seen(cand, player):
        p, v = _ORIG["seen"](cand, player)
        th = JUDGE.get(player.player_id)
        if th is None:
            return p, v
        k = kind_of(cand, player)
        if k is None:
            return p, v
        i = _IX[k]
        a, b = float(th[i]), float(th[len(KINDS) + i])
        if a != 0.0 and 0.0 < p < 1.0:
            z = math.log(p / (1.0 - p)) + a
            p = 1.0 / (1.0 + math.exp(-z)) if z > -700.0 else 0.0
        if b != 0.0:
            v = v * 2.0 ** b
        return p, v

    judgement.seen = seen


def apply(state, by_id):
    """Give the players in `by_id` (player_id -> theta) their judgements for this match or attempt."""
    install()
    JUDGE.clear()
    for p in state.all_players():
        th = by_id.get(p.player_id)
        if th is None:
            p.mind = None
            continue
        JUDGE[p.player_id] = th
        p.mind = mind_for(th)
