"""Body pushes (FB_PUSH, needs FB_BODIES): contacts with mass and momentum.

The user, 2026-11-09/10: "Players with momentum can push others in duels ...
For the first versions of collisions, it is just a push of the player in the
direction of the momentum. And he cannot take the ball with himself. So ball
will be free and ball has its current momentum. There should be a small
penalty based on which angle the push comes from. In football, push rarely
comes from behind. Players use their back for shielding." -- and the final
direction is "the vector combination of his own current momentum and the
momentum coming from the push".

What it does, on top of physics.resolve_bodies (which it replaces when on):

* Mass. A player's mass is 1 + PUSH_MASS_SPAN x (strength - 50) / 100, so a
  50-strength man is 1.0 and two equal men meet exactly as before: parted half
  each, the closing speed shared.
* A contact is an inelastic collision along the line between the two centres.
  Each one keeps his own velocity and adds the push divided by his mass, so the
  final direction is the vector sum of his run and the push. A little of the
  sideways motion carries over through friction (PUSH_FRICTION, Coulomb: at most
  that share of the head-on impulse), so a man shouldered while running is
  dragged slightly along.
* Bracing. The ball carrier (owning it, or chasing his own dribble touch) takes
  a push from behind on his back: there his mass counts up to 1 + PUSH_BRACE_BACK
  times, falling to x1 from the side and from the front. Charging into a
  carrier's back mostly bounces the charger.
* The shoulder lean. Two opponents in contact beside a low ball both lean in;
  the heavier (braced) one eases the other off the line, PUSH_LEAN x the
  difference of their masses over their sum, m/tick. Equal men hold each other.
* Off the ball. A carrier who owns the ball and is pushed hard enough
  (push_load, the speed knocked into him, fading by PUSH_LOAD_DECAY a tick,
  reaches PUSH_RELEASE) does not take it with him: it is loose, travelling as it
  was travelling with him (his velocity before the push), and he cannot touch
  it for PUSH_RELEASE_LOCKOUT ticks -- he has just been knocked off it. Who wins
  it then is the ordinary loose-ball contest. A keeper holding it in his hands
  is never pushed off it.

Nothing here decides anything: nobody plans a push yet (off-ball intent is
the next stage, by the user's choice).
"""
from __future__ import annotations

import os

import numpy as np

from . import kinematics
from .constants import BODY_PASSES, BODY_RADIUS, BODY_REACH_HEIGHT

PUSH = kinematics.BODIES and os.environ.get("FB_PUSH", "1") != "0"

PUSH_MASS_SPAN       = 0.5    # mass 0.75 (strength 0) .. 1.25 (strength 100)
PUSH_BRACE_BACK      = 3.0    # carrier hit square in the back counts 4x his mass
PUSH_FRICTION        = 0.3    # sideways impulse <= this x the head-on impulse
PUSH_LEAN            = 0.06   # m/tick at the largest possible mass difference ratio 1
PUSH_LEAN_GAP        = 0.05   # m beyond touching that still counts as in contact
PUSH_LEAN_BALL       = 2.0    # m: the ball within this of the pair makes it a duel
PUSH_LOAD_DECAY      = 0.8    # per tick
PUSH_RELEASE         = 0.05   # m/tick (1.5 m/s) knocked into a carrier frees the ball
PUSH_RELEASE_LOCKOUT = 3      # ticks he cannot touch the ball he was pushed off
INTENT_BRACE         = 1.5    # a man pushing on purpose (push_intent) is set for it

# Measurement (reset by the probe): contacts on the carrier by where they came
# from, releases by the same, lean ticks.
STATS: dict[str, int] = {}


def reset_stats() -> None:
    STATS.clear()
    for k in ("carrier_front", "carrier_side", "carrier_behind",
              "release_front", "release_side", "release_behind", "release_dribble", "lean_ticks", "hard", "intent_won", "intent_lost"):
        STATS[k] = 0


reset_stats()


def mass(strength: float) -> float:
    return 1.0 + PUSH_MASS_SPAN * (float(strength) - 50.0) / 100.0


def front_of(p, state) -> np.ndarray | None:
    """The way the carrier's front is, as a unit vector. His body facing when
    the engine has it (FB_FACING); otherwise the way to the ball -- he keeps
    his body between the ball and the man behind him (a shielding carrier holds
    it on the far side from the presser, a dribbler runs at his touch) -- and
    with the ball at his very feet, the way he is running."""
    if kinematics.FACING and p.facing is not None:
        return p.facing
    # Measured from where he stood when the ball was last put at his feet:
    # this runs right after the movement step, which added his velocity.
    v = state.ball.pos - (p.pos - p.velocity)
    n = float(np.hypot(v[0], v[1]))
    if n > 0.05:
        return v / n
    n = float(np.hypot(p.velocity[0], p.velocity[1]))
    return p.velocity / n if n > 1e-6 else None


def _side_of(facing: np.ndarray | None, toward_other: np.ndarray) -> float:
    """cos of the angle between where he faces and where the other man is:
    1 in front, 0 beside, -1 behind. 0 when he has no facing."""
    if facing is None:
        return 0.0
    return float(np.dot(facing, toward_other))


def _brace(cos_other: float) -> float:
    return 1.0 + PUSH_BRACE_BACK * max(0.0, -cos_other)


def _where(cos_other: float) -> str:
    # front: within 60 deg of his facing; behind: more than 120 deg off it.
    return "front" if cos_other > 0.5 else ("behind" if cos_other < -0.5 else "side")


def _carrier_ids(state) -> set[int]:
    ball = state.ball
    ids = set()
    if ball.owner_id is not None:
        ids.add(ball.owner_id)
    elif ball.state == "in_dribble" and ball.last_dribbler_id is not None:
        ids.add(ball.last_dribbler_id)
    return ids


def resolve(state) -> None:
    """physics.resolve_bodies with masses, bracing, the lean and the release."""
    players = state.all_players()
    n_pl = len(players)
    pos = np.array([p.pos for p in players], dtype=float)
    vel = np.array([p.velocity for p in players], dtype=float)
    before = vel.copy()
    m = np.array([mass(p.strength) for p in players], dtype=float)
    carriers = _carrier_ids(state)
    facing = [front_of(p, state) if p.player_id in carriers else None for p in players]
    is_carrier = [p.player_id in carriers for p in players]
    knocked = np.zeros(n_pl)                 # speed knocked into each, this tick
    seen_pairs: set[tuple[int, int]] = set()
    two_r = 2.0 * BODY_RADIUS
    touched = False

    def eff(i: int, toward_other: np.ndarray) -> tuple[float, float]:
        c = _side_of(facing[i], toward_other) if is_carrier[i] else 0.0
        return m[i] * (_brace(c) if is_carrier[i] else 1.0), c

    for _ in range(BODY_PASSES):
        gap = pos[:, None, :] - pos[None, :, :]
        dist = np.hypot(gap[..., 0], gap[..., 1])
        ii, jj = np.nonzero(np.triu(dist < two_r, k=1))
        if ii.size == 0:
            break
        touched = True
        for i, j in zip(ii.tolist(), jj.tolist()):
            d = pos[i] - pos[j]
            n = float(np.hypot(d[0], d[1]))
            if n >= two_r:
                continue
            if n < 1e-9:
                u = np.array([1.0, 0.0]) if players[i].player_id < players[j].player_id else np.array([-1.0, 0.0])
            else:
                u = d / n                        # from j to i
            mi, ci = eff(i, -u)
            mj, cj = eff(j, u)
            share_i = mj / (mi + mj)             # the lighter one gives way more
            overlap = two_r - n
            pos[i] += u * overlap * share_i
            pos[j] -= u * overlap * (1.0 - share_i)
            rel = vel[i] - vel[j]
            closing = float(np.dot(rel, u))
            if closing < 0.0:
                mred = mi * mj / (mi + mj)
                jn = -closing * mred              # head-on impulse, perfectly inelastic
                vel[i] += u * (jn / mi)
                vel[j] -= u * (jn / mj)
                knocked[i] += jn / mi
                knocked[j] += jn / mj
                tang = rel - closing * u
                tn = float(np.hypot(tang[0], tang[1]))
                if tn > 1e-9 and PUSH_FRICTION > 0.0:
                    jt = min(PUSH_FRICTION * jn, tn * mred)
                    t = tang / tn
                    vel[i] -= t * (jt / mi)
                    vel[j] += t * (jt / mj)
                key = (min(i, j), max(i, j))
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    for k, c in ((i, ci), (j, cj)):
                        if is_carrier[k] and players[i].team_id != players[j].team_id:
                            STATS["carrier_" + _where(c)] += 1
                    if jn / min(mi, mj) >= PUSH_RELEASE:
                        STATS["hard"] += 1
            kinematics.BODY_CONTACTS += 1

    # The shoulder lean: opponents in contact beside a low ball -- or anywhere,
    # when one of them is pushing the other on purpose (push_intent).
    ball = state.ball
    intents = getattr(state, "push_intents", None) or {}
    pushers = {(a, b) for a, b in intents.items()}
    low = ball.height <= BODY_REACH_HEIGHT
    if PUSH_LEAN > 0.0 and (low or pushers):
        gap = pos[:, None, :] - pos[None, :, :]
        dist = np.hypot(gap[..., 0], gap[..., 1])
        ii, jj = np.nonzero(np.triu(dist < two_r + PUSH_LEAN_GAP, k=1))
        for i, j in zip(ii.tolist(), jj.tolist()):
            if players[i].team_id == players[j].team_id:
                continue
            pi, pj = players[i].player_id, players[j].player_id
            i_pushes, j_pushes = (pi, pj) in pushers, (pj, pi) in pushers
            if not (i_pushes or j_pushes):
                mid = (pos[i] + pos[j]) / 2.0
                if not low or float(np.hypot(*(ball.pos - mid))) > PUSH_LEAN_BALL:
                    continue
            if players[i].position == "GK" or players[j].position == "GK":
                continue
            d = pos[i] - pos[j]
            n = float(np.hypot(d[0], d[1]))
            if n < 1e-9:
                continue
            u = d / n
            mi, _ = eff(i, -u)
            mj, _ = eff(j, u)
            # The one who chose the push is set for it.
            mi *= INTENT_BRACE if i_pushes else 1.0
            mj *= INTENT_BRACE if j_pushes else 1.0
            net = PUSH_LEAN * (mj - mi) / (mi + mj)    # > 0: i gives way
            if abs(net) < 1e-9:
                continue
            loser, winner, away = (i, j, u) if net > 0 else (j, i, -u)
            step = abs(net)
            vel[loser] += away * step
            pos[loser] += away * step
            vel[winner] += away * (0.5 * step)          # he follows into the room
            pos[winner] += away * (0.5 * step)
            knocked[loser] += step
            touched = True
            STATS["lean_ticks"] += 1
            if i_pushes or j_pushes:
                pusher = i if i_pushes else j
                STATS["intent_won" if winner == pusher else "intent_lost"] += 1

    if touched:
        for p, x, v in zip(players, pos, vel):
            p.pos = x
            p.velocity = v

    # Knocked off the ball.
    for k, p in enumerate(players):
        p.push_load = p.push_load * PUSH_LOAD_DECAY + knocked[k]
    if getattr(state, "restart_setup", None) is not None or not carriers:
        return
    cid = next(iter(carriers))
    k = next((i for i, q in enumerate(players) if q.player_id == cid), None)
    if k is None:
        return
    carrier = players[k]
    if carrier.position == "GK" or carrier.push_load < PUSH_RELEASE:
        return
    # Where the push that freed it came from: the nearest opponent.
    opp = [q for q in players if q.team_id != carrier.team_id]
    if opp:
        near = min(opp, key=lambda q: float(np.hypot(*(q.pos - carrier.pos))))
        toward = near.pos - carrier.pos
        nn = float(np.hypot(*toward))
        c = _side_of(facing[k], toward / nn) if nn > 1e-9 else 0.0
        STATS["release_" + _where(c)] += 1
    if ball.owner_id == carrier.player_id:
        _release(state, carrier, before[k])
    else:
        # Chasing his own dribble touch: the ball is already rolling on its
        # own; he is knocked off it all the same.
        STATS["release_dribble"] += 1
        carrier.push_load = 0.0
        ball.no_capture_id = carrier.player_id
        ball.no_capture_until = max(ball.no_capture_until, state.tick + PUSH_RELEASE_LOCKOUT)


def _release(state, owner, carried: np.ndarray) -> None:
    """The ball goes on as it was going with him; he is off it."""
    ball = state.ball
    owner.has_ball = False
    owner.push_load = 0.0
    owner.hold_ticks = 0
    owner.first_touch_speed = 0.0
    owner.first_touch_velocity = None
    owner.first_touch_height = 0.0
    ball.owner_id = None
    ball.velocity = np.asarray(carried, dtype=float).copy()
    speed = float(np.hypot(*ball.velocity))
    ball.state = "in_pass" if speed > 1e-9 else "stationary"
    ball.last_toucher_team_id = owner.team_id
    ball.last_passer_id = None
    ball.intended_receiver_id = None
    ball.is_cross = False
    ball.no_capture_id = owner.player_id
    ball.no_capture_until = state.tick + PUSH_RELEASE_LOCKOUT
    state.ball_prev_pos = None
