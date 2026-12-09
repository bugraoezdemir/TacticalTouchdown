"""Situations and options as numbers: what the learner sees (WP8 task 8.3).

The plan: WS-FB/workplan/learning_to_decide/SITUATIONS.md (agreed 2026-11-12).
This module only OBSERVES; it changes no decision.

Frame (every number from the deciding player's side):
  x  metres from his own goal line toward the opponents' goal (0..105)
  y  metres from the centre line, signed by his attacking direction
  velocities in m/s (the engine's m/tick x TICK_RATE), times in seconds.
The opponents' goal is (105, 0), his own (0, 0).

situation_features(player, state, phase)  -> SITUATION_NAMES-long vector
option_features(cands, player, state)     -> (len(cands), OPTION_NAMES-long) array,
                                             one row per option of the pool, every
                                             kind in the same columns (kind one-hot,
                                             unused blocks zero)
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .ball_physics import travel_ticks
from .ball_flight import air_ticks
from .constants import (
    GOAL_BOTTOM_Y,
    GOAL_CENTER_Y,
    GOAL_TOP_Y,
    PENALTY_AREA_DEPTH,
    PITCH_LENGTH,
    PITCH_WIDTH,
    TICK_RATE,
)
from .decisions.interception import control_radius
from .kinematics import reach_ticks
from .models import TeamTactics

HALF_MOUTH = (GOAL_BOTTOM_Y - GOAL_TOP_Y) / 2.0
BOX_HALF_W = 20.16
TACTICS = tuple(f.name for f in dataclasses.fields(TeamTactics)
                if f.type in ("float", float) and f.name not in ("custom_slots", "custom_runs"))


def _frame(direction: int):
    """(point, vector) converters into the decider's frame."""
    d = 1 if direction == 1 else -1

    def pt(p):
        p = np.asarray(p, dtype=float)
        x = p[..., 0] if d == 1 else PITCH_LENGTH - p[..., 0]
        return np.stack([x, (p[..., 1] - GOAL_CENTER_Y) * d], axis=-1)

    def vec(v):
        v = np.asarray(v, dtype=float)
        return np.stack([v[..., 0] * d, v[..., 1] * d], axis=-1) * TICK_RATE
    return pt, vec


def _goal_geom(p):
    """(distance to their goal, angle off its centre line, goal mouth angle)."""
    dx = PITCH_LENGTH - p[..., 0]
    y = p[..., 1]
    dist = np.hypot(dx, y)
    ang = np.arctan2(np.abs(y), np.maximum(dx, 1e-6))
    mouth = np.abs(np.arctan2(y + HALF_MOUTH, np.maximum(dx, 1e-6)) - np.arctan2(y - HALF_MOUTH, np.maximum(dx, 1e-6)))
    return dist, ang, mouth


def _players(ps):
    P = np.array([p.pos for p in ps], dtype=float).reshape(-1, 2)
    V = np.array([p.velocity for p in ps], dtype=float).reshape(-1, 2)
    S = np.array([max(p.speed, 1e-9) for p in ps], dtype=float)
    C = np.array([control_radius(p) for p in ps], dtype=float)
    return P, V, S, C


def _times(P, V, S, C, points):
    """Seconds for each player (columns) to reach each point (rows)."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    t = reach_ticks(P[None, :, :], V[None, :, :], S[None, :], pts[:, None, :], C[None, :])
    return np.asarray(t, dtype=float) / TICK_RATE


# ── The situation ─────────────────────────────────────────────────────────────

SITUATION_NAMES = (
    # S1 his place
    "x", "y", "goal_dist", "goal_angle", "goal_mouth", "own_goal_dist", "touchline_dist", "goal_line_dist",
    # S2 his motion
    "vx", "vy", "speed", "face_x", "face_y", "face_to_goal",
    # S3 on the ball
    "carrier", "first_touch_speed", "first_touch_height", "holding_s",
    # S4 the 3 nearest opponents
    *[f"opp{i}_{k}" for i in range(3) for k in ("rx", "ry", "vx", "vy", "t_reach", "goalside")],
    # S5 the ball
    "ball_x", "ball_y", "ball_vx", "ball_vy", "ball_h",
    # S6 their block, S7 our shape
    "their_deepest", "their_highest", "their_width", "their_goalside_of_ball",
    "our_deepest", "our_highest", "our_width", "our_ahead_of_ball",
    # S8 phase, S9 match
    "possession_s", "just_won", "restart_recent", "score_diff", "minute", "half",
    # S10 instructions
    *[f"tac_{t}" for t in TACTICS], "role_d", "role_m", "role_f", "station_dx", "station_dy", "station_dist",
)


def situation_features(player, state, phase=(0.0, 0.0, 0.0)) -> np.ndarray:
    """The situation as `player` sees it (SITUATION_NAMES). `phase`:
    (seconds since his side's possession began, ball just won 0/1, a restart
    in the last seconds 0/1), kept by the caller."""
    team = state.get_team(player.team_id)
    pt, vec = _frame(team.direction)
    me = pt(player.pos)
    out = []
    dist, ang, mouth = _goal_geom(me)
    out += [me[0], me[1], dist, ang, mouth, math.hypot(me[0], me[1]),
            PITCH_WIDTH / 2.0 - abs(me[1]), PITCH_LENGTH - me[0]]
    v = vec(player.velocity)
    face = player.facing if player.facing is not None else (
        player.velocity if np.hypot(*player.velocity) > 1e-9 else np.array([team.direction, 0.0]))
    f = vec(face) / TICK_RATE
    f = f / max(float(np.hypot(*f)), 1e-9)
    to_goal = np.array([PITCH_LENGTH - me[0], -me[1]])
    to_goal = to_goal / max(float(np.hypot(*to_goal)), 1e-9)
    out += [v[0], v[1], float(np.hypot(*v)), f[0], f[1], float(f @ to_goal)]
    out += [1.0 if player.has_ball else 0.0, player.first_touch_speed * TICK_RATE,
            player.first_touch_height, player.hold_ticks / TICK_RATE]
    opps = state.opponents_of(player.team_id)
    P, V, S, C = _players(opps)
    gap = np.hypot(*(P - player.pos).T)
    near = np.argsort(gap)[:3]
    t_reach = _times(P[near], V[near], S[near], C[near], player.pos)[0]
    for k, j in enumerate(near):
        rp = pt(P[j]) - me
        rv = vec(V[j])
        out += [rp[0], rp[1], rv[0], rv[1], t_reach[k], 1.0 if pt(P[j])[0] > me[0] else 0.0]
    b = pt(state.ball.pos)
    bv = vec(state.ball.velocity)
    out += [b[0], b[1], bv[0], bv[1], float(state.ball.height)]
    their = pt(np.array([o.pos for o in opps if o.position != "GK"]))
    ours = pt(np.array([m.pos for m in team.players if m.position != "GK"]))
    out += [their[:, 0].min(), their[:, 0].max(), their[:, 1].max() - their[:, 1].min(),
            float((their[:, 0] > b[0]).sum())]
    out += [ours[:, 0].min(), ours[:, 0].max(), ours[:, 1].max() - ours[:, 1].min(),
            float((ours[:, 0] > b[0]).sum())]
    out += list(phase)
    mine = state.home_score if team is state.home_team else state.away_score
    theirs = state.away_score if team is state.home_team else state.home_score
    out += [mine - theirs, state.tick / TICK_RATE / 60.0, float(state.half)]
    for t in TACTICS:
        b_ = getattr(player, "bias_" + ("pass" if t == "pass_" else t), None)
        out.append(float(b_ if b_ is not None else getattr(team.tactics, t)))
    role = player.position[:1]
    out += [1.0 if role == "D" or player.position in ("LD", "CD", "RD") else 0.0,
            1.0 if role == "M" else 0.0, 1.0 if role in ("F", "S") else 0.0]
    st = pt(player.assigned_pos) - me
    out += [st[0], st[1], float(np.hypot(*st))]
    return np.asarray(out, dtype=np.float32)


# ── The options ───────────────────────────────────────────────────────────────

KINDS = ("pass_ground", "pass_air", "cross", "through", "dribble", "shot_ground", "shot_air", "hold")
OPTION_NAMES = (
    *[f"kind_{k}" for k in KINDS],
    # O1 the target, O2 the ball
    "t_x", "t_y", "t_goal_dist", "t_goal_angle", "t_goal_mouth", "t_in_box",
    "ball_speed", "ball_vz", "ball_curl", "flight_s", "turn_s",
    # O3 the receiver (the carrier himself for a dribble), O4 his marker
    "r_rx", "r_ry", "r_vx", "r_vy", "r_face_to_target", "r_time_s", "r_offside_margin",
    "m_dist", "m_vx", "m_vy", "m_goalside", "m_gap_rate",
    # O5 the 3 opponents most able to cut the lane: distance to it, speed toward it,
    # time margin (ball's time to their point minus theirs; > 0: they are there first)
    *[f"lane{i}_{k}" for i in range(3) for k in ("dist", "toward", "margin")],
    # O6 the landing contest: the 3 opponents nearest in time, and the keeper, minus the receiver
    "land0", "land1", "land2", "land_keeper",
    # O7 what it leads to
    "t_defenders_goalside", "t_mates_near",
    # O8 the engine's own estimates
    "eng_p", "eng_v", "eng_utility", "eng_context", "eng_plain",
    # shots
    "s_blockers", "s_nearest_blocker", "s_keeper_offset", "s_keeper_time",
    # O9 momentum, in the option's own frame (ALONG the ball's way to the target,
    # ACROSS it; m/s). The user, 2026-11-12: "the more intelligent player is often
    # the player who can beat opponents by using their momentum".
    "c_v_along", "c_v_across",                    # the carrier's own motion
    "b_v_along", "b_v_across",                    # the ball's motion now (a first-time strike, a rolling ball)
    # the 3 opponents who reach the carrier soonest: where they are in that frame,
    # how they move in it, and how fast they close on him
    *[f"near{i}_{k}" for i in range(3) for k in ("along", "across", "v_along", "v_across", "closing")],
    # the 3 lane cutters of O5: their motion along the ball's way (running with it or against it)
    "lane0_v_along", "lane1_v_along", "lane2_v_along",
    # the receiver's speed toward the target and toward goal; his marker's speed toward
    # the target; the first opponent to the target: his speed toward it
    "r_v_to_target", "r_v_to_goal", "m_v_to_target", "land0_v_to_target",
    # shots: the keeper's motion across the shot's line (+ toward it, - away: wrong-footed)
    # and out toward the shooter; the nearest man to the line: his speed toward it
    "s_keeper_v_across", "s_keeper_v_out", "s_blocker_v_toward",
)


# ── O10 physical foresight (workplan 8.5, agreed 2026-11-13) ─────────────────
# The races an option sets up, priced with the engine's own movement (momentum,
# grip, facing: kinematics.reach_ticks with facing) and turns (the braked turn,
# kinematics.turn_ticks). The user: intelligence here is beating opponents with
# their momentum and turns -- for dribbles, passes and shots alike. Margins are
# seconds, + when our side (ball or carrier) is there first, clipped to +-5.
FORESIGHT_NAMES = (
    # the option's path at a quarter, half, three quarters and its end: the first
    # opponent's time there minus ours (a ball in the air: only its landing counts)
    "fs_m25", "fs_m50", "fs_m75", "fs_m100", "fs_min",
    # opponents goal-side of the ball now, beyond the target's line, who cannot
    # reach any point of the path in time: taken out by the option
    "fs_taken_out",
    # the key opponent (smallest margin): his speed and turn rate as shares,
    # whether his run and his facing point at his contest point (cos), and what
    # his momentum and his facing cost him there (s)
    "fs_key_speed", "fs_key_turn", "fs_key_v_cos", "fs_key_face_cos",
    "fs_key_momentum_cost", "fs_key_facing_cost",
    # the carrier: his speed and turn rate as shares
    "fs_c_speed", "fs_c_turn",
    # a dribble: the speed the touch ends at, the time to turn round from it, and
    # the best and mean race of a cut (60-180 degrees off his run) from there
    "fd_end_speed", "fd_turn_round_s", "fd_cut_best", "fd_cut_mean",
    # a pass: what the receiver's facing costs him on the way, and the turn
    # (beyond the cone) he needs at the ball to face the goal
    "fr_facing_cost", "fr_turn_to_goal_s",
    # a shot: the keeper's time to where it crosses the line minus the ball's
    "fk_keeper_margin",
)
OPTION_NAMES = OPTION_NAMES + FORESIGHT_NAMES
_FR = np.array([0.25, 0.5, 0.75, 1.0])
_CUTS = np.radians([60.0, 90.0, 120.0, 180.0, -120.0, -90.0, -60.0])
_CUT_M = 3.5


def _ball_ticks(c, along):
    if c.vz > 0.0:
        return np.array([air_ticks(c.speed, float(a)) for a in along])
    return np.array([min(travel_ticks(c.speed, c.friction, float(a)), 300.0) for a in along])


def _foresight(rows, col, cands, player, state) -> None:
    from . import kinematics as K
    from .constants import DRIBBLE_TOUCH_INTERVAL, KICK_CONE_RAD
    from .decisions.candidates import dribble_top_speed

    team = state.get_team(player.team_id)
    pt, _vec = _frame(team.direction)
    goal = np.array([PITCH_LENGTH if team.direction == 1 else 0.0, GOAL_CENTER_Y])
    opps = state.opponents_of(player.team_id)
    P, V, S, C = _players(opps)
    F = K.faces_of(opps)
    is_gk = np.array([o.position == "GK" for o in opps])
    me_c = control_radius(player)
    top_b = dribble_top_speed(player)
    face_me = K.face_of(player)
    mates = {m.player_id: m for m in team.players}
    ball_x = pt(state.ball.pos)[0]
    goalside_now = (pt(P)[:, 0] > ball_x) & ~is_gk
    c_share = float(np.hypot(*player.velocity)) / max(player.speed, 1e-9)

    def t_opp(points):
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        return np.asarray(reach_ticks(P[None, :, :], V[None, :, :], S[None, :], pts[:, None, :], C[None, :],
                                      facing=None if F is None else F[None, :, :]), dtype=float).reshape(len(pts), -1)

    for i, c in enumerate(cands):
        r = rows[i]
        r[col["fs_c_speed"]] = c_share
        r[col["fs_c_turn"]] = float(K.turn_share(c_share))
        seg = c.target - player.pos
        length = float(np.hypot(*seg))
        if c.kind not in ("pass", "dribble", "shot") or length < 1e-6:
            continue
        pts = player.pos[None, :] + _FR[:, None] * seg[None, :]
        to = t_opp(pts)                                            # (4, n) ticks
        if c.kind == "dribble":
            own = np.asarray(reach_ticks(player.pos[None, :], player.velocity[None, :], np.array([top_b]),
                                         pts, me_c, facing=None if face_me is None else face_me[None, :]),
                             dtype=float).reshape(-1)
        else:
            own = _ball_ticks(c, _FR * length) + c.turn
        first = np.where(is_gk[None, :] & (c.kind != "shot"), np.inf, to).min(axis=1) if c.kind != "shot" else to.min(axis=1)
        m = np.clip((first - own) / TICK_RATE, -5.0, 5.0)
        if c.vz > 0.0:
            m[:-1] = 5.0
        for k, name in enumerate(("fs_m25", "fs_m50", "fs_m75", "fs_m100")):
            r[col[name]] = m[k]
        r[col["fs_min"]] = float(m.min())
        # taken out: goal-side now, beyond the target's line, and late everywhere on the path
        per = (to - own[:, None]) / TICK_RATE                      # (4, n)
        if c.vz > 0.0:
            per[:-1] = 5.0
        late = per.min(axis=0) > 0.0
        beyond = pt(P)[:, 0] < pt(c.target)[0]
        r[col["fs_taken_out"]] = float((goalside_now & beyond & late).sum())
        # the key opponent
        out = ~is_gk if c.kind != "shot" else np.ones(len(opps), bool)
        if out.any():
            mins = np.where(out, per.min(axis=0), np.inf)
            j = int(np.argmin(mins))
            k = int(np.argmin(per[:, j]))
            q = pts[k]
            sh = float(np.hypot(*V[j])) / S[j]
            r[col["fs_key_speed"]] = sh
            r[col["fs_key_turn"]] = float(K.turn_share(sh))
            d = q - P[j]
            dn = max(float(np.hypot(*d)), 1e-9)
            vn = float(np.hypot(*V[j]))
            r[col["fs_key_v_cos"]] = float(V[j] @ d) / (vn * dn) if vn > 1e-9 else 0.0
            if F is not None:
                fj = F[j]
                fn = float(np.hypot(*fj))
                r[col["fs_key_face_cos"]] = float(fj @ d) / (fn * dn) if fn > 1e-9 else 0.0
                plain = float(reach_ticks(P[j], V[j], S[j], q, C[j]))
                r[col["fs_key_facing_cost"]] = (float(to[k, j]) - plain) / TICK_RATE
            still = float(reach_ticks(P[j], np.zeros(2), S[j], q, C[j],
                                      facing=None if F is None else F[j]))
            r[col["fs_key_momentum_cost"]] = (float(to[k, j]) - still) / TICK_RATE
        if c.kind == "dribble":
            u = seg / length
            share = c.pace_share if c.pace_share > 0.0 else 1.0
            v = np.asarray(player.velocity, dtype=float)
            for _ in range(int(DRIBBLE_TOUCH_INTERVAL)):
                v = K.step_velocity(v, u * share * top_b, player.speed)
            es = float(np.hypot(*v)) / max(player.speed, 1e-9)
            r[col["fd_end_speed"]] = es
            r[col["fd_turn_round_s"]] = float(K.turn_ticks(es, math.pi - KICK_CONE_RAD)) / TICK_RATE
            fe = v / max(float(np.hypot(*v)), 1e-9) if es > 0.05 else u
            cs, sn = np.cos(_CUTS), np.sin(_CUTS)
            dirs = np.stack([cs * fe[0] - sn * fe[1], sn * fe[0] + cs * fe[1]], axis=1)
            spots = c.target[None, :] + _CUT_M * dirs
            spots = np.clip(spots, 0.5, [PITCH_LENGTH - 0.5, PITCH_WIDTH - 0.5])
            mine = DRIBBLE_TOUCH_INTERVAL + np.asarray(
                reach_ticks(c.target[None, :], v[None, :], np.array([top_b]), spots, me_c,
                            facing=fe[None, :] if F is not None else None), dtype=float).reshape(-1)
            theirs = np.where(is_gk[None, :], np.inf, t_opp(spots)).min(axis=1)
            cm = np.clip((theirs - mine) / TICK_RATE, -5.0, 5.0)
            r[col["fd_cut_best"]] = float(cm.max())
            r[col["fd_cut_mean"]] = float(cm.mean())
        recv = mates.get(c.recipient_id) if c.recipient_id is not None else None
        if c.kind == "pass" and recv is not None:
            rf = K.face_of(recv)
            if rf is not None:
                a = float(reach_ticks(recv.pos, recv.velocity, max(recv.speed, 1e-9), c.target,
                                      control_radius(recv), facing=rf))
                b = float(reach_ticks(recv.pos, recv.velocity, max(recv.speed, 1e-9), c.target, control_radius(recv)))
                r[col["fr_facing_cost"]] = (a - b) / TICK_RATE
                look = recv.velocity if float(np.hypot(*recv.velocity)) > 0.05 * recv.speed else rf
                rest = K.angle_off(look, goal - c.target) - KICK_CONE_RAD
                rs = float(np.hypot(*recv.velocity)) / max(recv.speed, 1e-9)
                r[col["fr_turn_to_goal_s"]] = float(K.turn_ticks(rs, rest)) / TICK_RATE if rest > 0.0 else 0.0
        if c.kind == "shot" and is_gk.any():
            kk = int(np.nonzero(is_gk)[0][0])
            r[col["fk_keeper_margin"]] = float(np.clip((to[-1, kk] - own[-1]) / TICK_RATE, -5.0, 5.0))


def _kind(c) -> str:
    if c.kind == "hold":
        return "hold"
    if c.kind == "dribble":
        return "dribble"
    if c.kind == "shot":
        return "shot_air" if c.vz > 0.0 else "shot_ground"
    if c.is_cross:
        return "cross"
    if getattr(c, "learn_through", False):
        return "through"
    return "pass_air" if c.vz > 0.0 else "pass_ground"


def option_features(cands, player, state) -> np.ndarray:
    """One row per option (OPTION_NAMES): every kind in the same columns."""
    team = state.get_team(player.team_id)
    pt, vec = _frame(team.direction)
    me = pt(player.pos)
    opps = state.opponents_of(player.team_id)
    P, V, S, C = _players(opps)
    is_gk = np.array([o.position == "GK" for o in opps])
    mates = {m.player_id: m for m in team.players}
    targets = np.array([c.target for c in cands], dtype=float).reshape(-1, 2)
    t_opp = _times(P, V, S, C, targets)                      # (n, 11) seconds
    from .offside import onside_limit
    onside = pt(np.array([onside_limit(state, team), GOAL_CENTER_Y]))[0]
    tf = pt(targets)
    dist, ang, mouth = _goal_geom(tf)
    their_f = pt(P[~is_gk])
    ours_f = pt(np.array([m.pos for m in team.players if m.player_id != player.player_id]))
    rows = np.zeros((len(cands), len(OPTION_NAMES)), dtype=np.float32)
    col = {n: i for i, n in enumerate(OPTION_NAMES)}
    for i, c in enumerate(cands):
        r = rows[i]
        r[col["kind_" + _kind(c)]] = 1.0
        r[col["t_x"]], r[col["t_y"]] = tf[i]
        r[col["t_goal_dist"]], r[col["t_goal_angle"]], r[col["t_goal_mouth"]] = dist[i], ang[i], mouth[i]
        r[col["t_in_box"]] = float(tf[i, 0] >= PITCH_LENGTH - PENALTY_AREA_DEPTH and abs(tf[i, 1]) <= BOX_HALF_W)
        length = float(np.hypot(*(c.target - player.pos)))
        if c.kind in ("pass", "dribble", "shot"):
            r[col["ball_speed"]] = c.speed * TICK_RATE
            r[col["ball_vz"]] = c.vz * TICK_RATE
            r[col["ball_curl"]] = c.curl
            if c.vz > 0.0:
                flight = air_ticks(c.speed, length)
            else:
                flight = travel_ticks(c.speed, c.friction, length)
            r[col["flight_s"]] = min(flight, 300.0) / TICK_RATE
            r[col["turn_s"]] = c.turn / TICK_RATE
        # the receiver: his team-mate, or himself for a dribble and a hold
        recv = mates.get(c.recipient_id) if c.recipient_id is not None else player
        if recv is None:
            recv = player
        rp = pt(recv.pos)
        rv = vec(recv.velocity)
        r[col["r_rx"]], r[col["r_ry"]] = rp - me
        r[col["r_vx"]], r[col["r_vy"]] = rv
        face = recv.facing if recv.facing is not None else recv.velocity
        fn = float(np.hypot(*face))
        to_t = c.target - recv.pos
        tn = float(np.hypot(*to_t))
        r[col["r_face_to_target"]] = float(face @ to_t) / (fn * tn) if fn > 1e-9 and tn > 1e-9 else 0.0
        t_recv = float(reach_ticks(recv.pos, recv.velocity, max(recv.speed, 1e-9), c.target,
                                   control_radius(recv))) / TICK_RATE
        r[col["r_time_s"]] = min(t_recv, 10.0)
        r[col["r_offside_margin"]] = onside - rp[0]
        # his marker: the opponent nearest to him
        g = np.hypot(*(P - recv.pos).T)
        j = int(np.argmin(g))
        r[col["m_dist"]] = g[j]
        mv = vec(V[j]) - rv
        r[col["m_vx"]], r[col["m_vy"]] = mv
        r[col["m_goalside"]] = float(pt(P[j])[0] > rp[0])
        if g[j] > 1e-6:
            r[col["m_gap_rate"]] = float(((P[j] - recv.pos) / g[j]) @ (V[j] - recv.velocity)) * TICK_RATE
        # the lane: each opponent's nearest point on the path from his feet to the target
        if c.kind in ("pass", "dribble", "shot") and length > 1e-6:
            seg = c.target - player.pos
            frac = np.clip(((P - player.pos) @ seg) / (length * length), 0.0, 1.0)
            near = player.pos[None, :] + frac[:, None] * seg[None, :]
            d_lane = np.hypot(*(P - near).T)
            along = frac * length
            if c.vz > 0.0:
                t_ball = np.array([air_ticks(c.speed, a) for a in along]) / TICK_RATE
            else:
                t_ball = np.array([min(travel_ticks(c.speed, c.friction, a), 300.0) for a in along]) / TICK_RATE
            t_cut = np.asarray(reach_ticks(P, V, S, near, C), dtype=float) / TICK_RATE
            margin = t_ball + c.turn / TICK_RATE - t_cut
            toward = np.einsum("ij,ij->i", V, (near - P) / np.maximum(d_lane[:, None], 1e-9)) * TICK_RATE
            for k, jj in enumerate(np.argsort(-margin)[:3]):
                r[col[f"lane{k}_dist"]] = d_lane[jj]
                r[col[f"lane{k}_toward"]] = toward[jj]
                r[col[f"lane{k}_margin"]] = margin[jj]
        # the landing contest
        ts = t_opp[i]
        outfield = np.sort(ts[~is_gk])[:3] - t_recv
        r[col["land0"]], r[col["land1"]], r[col["land2"]] = np.clip(outfield, -10.0, 10.0)
        r[col["land_keeper"]] = float(np.clip(ts[is_gk].min() - t_recv, -10.0, 10.0)) if is_gk.any() else 10.0
        r[col["t_defenders_goalside"]] = float((their_f[:, 0] > tf[i, 0]).sum())
        r[col["t_mates_near"]] = float((np.hypot(*(ours_f - tf[i]).T) < 10.0).sum())
        r[col["eng_p"]], r[col["eng_v"]] = c.p, c.v
        r[col["eng_utility"]], r[col["eng_context"]], r[col["eng_plain"]] = c.utility, c.context, c.plain
        if c.kind == "shot":
            seg = c.target - player.pos
            ln = max(length, 1e-6)
            u = seg / ln
            rel = P[~is_gk] - player.pos
            along = rel @ u
            off = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
            in_cone = (along > 0) & (along < ln) & (off < 1.0 + along * HALF_MOUTH / ln)
            r[col["s_blockers"]] = float(in_cone.sum())
            r[col["s_nearest_blocker"]] = float(off[in_cone].min()) if in_cone.any() else 20.0
            if is_gk.any():
                kp = P[is_gk][0] - player.pos
                r[col["s_keeper_offset"]] = float(abs(kp[0] * u[1] - kp[1] * u[0]))
                r[col["s_keeper_time"]] = float(ts[is_gk].min())
    _momentum(rows, col, cands, player, state, P, V, S, C, is_gk, mates, t_opp)
    _foresight(rows, col, cands, player, state)
    return rows


def _momentum(rows, col, cands, player, state, P, V, S, C, is_gk, mates, t_opp) -> None:
    """O9: motion in each option's own frame (world metres per second; a
    rotation of the pitch frame, so left and right keep their sense)."""
    team = state.get_team(player.team_id)
    goal = np.array([PITCH_LENGTH if team.direction == 1 else 0.0, GOAL_CENTER_Y])
    t_me = np.asarray(reach_ticks(P, V, S, player.pos[None, :], C), dtype=float).reshape(-1)
    near3 = np.argsort(t_me)[:3]
    gap = P - player.pos
    gap_n = np.maximum(np.hypot(*gap.T), 1e-9)
    closing = -np.einsum("ij,ij->i", V - player.velocity, gap / gap_n[:, None]) * TICK_RATE
    bv = np.asarray(state.ball.velocity, dtype=float)
    for i, c in enumerate(cands):
        r = rows[i]
        seg = c.target - player.pos
        length = float(np.hypot(*seg))
        if length > 1e-6:
            u = seg / length
        else:
            g = goal - player.pos
            u = g / max(float(np.hypot(*g)), 1e-9)
        n = np.array([-u[1], u[0]])
        r[col["c_v_along"]] = float(player.velocity @ u) * TICK_RATE
        r[col["c_v_across"]] = float(player.velocity @ n) * TICK_RATE
        r[col["b_v_along"]] = float(bv @ u) * TICK_RATE
        r[col["b_v_across"]] = float(bv @ n) * TICK_RATE
        for k, j in enumerate(near3):
            r[col[f"near{k}_along"]] = float(gap[j] @ u)
            r[col[f"near{k}_across"]] = float(gap[j] @ n)
            r[col[f"near{k}_v_along"]] = float(V[j] @ u) * TICK_RATE
            r[col[f"near{k}_v_across"]] = float(V[j] @ n) * TICK_RATE
            r[col[f"near{k}_closing"]] = float(closing[j])
        if c.kind in ("pass", "dribble", "shot") and length > 1e-6:
            # the same three cutters as O5 (largest time margin on the lane)
            frac = np.clip((gap @ seg) / (length * length), 0.0, 1.0)
            near = player.pos[None, :] + frac[:, None] * seg[None, :]
            along = frac * length
            if c.vz > 0.0:
                t_ball = np.array([air_ticks(c.speed, a) for a in along]) / TICK_RATE
            else:
                t_ball = np.array([min(travel_ticks(c.speed, c.friction, a), 300.0) for a in along]) / TICK_RATE
            t_cut = np.asarray(reach_ticks(P, V, S, near, C), dtype=float) / TICK_RATE
            margin = t_ball + c.turn / TICK_RATE - t_cut
            for k, jj in enumerate(np.argsort(-margin)[:3]):
                r[col[f"lane{k}_v_along"]] = float(V[jj] @ u) * TICK_RATE
        recv = mates.get(c.recipient_id) if c.recipient_id is not None else player
        if recv is None:
            recv = player
        to_t = c.target - recv.pos
        tn = float(np.hypot(*to_t))
        to_g = goal - recv.pos
        gn = max(float(np.hypot(*to_g)), 1e-9)
        if tn > 1e-6:
            r[col["r_v_to_target"]] = float(recv.velocity @ to_t) / tn * TICK_RATE
        r[col["r_v_to_goal"]] = float(recv.velocity @ to_g) / gn * TICK_RATE
        j = int(np.argmin(np.hypot(*(P - recv.pos).T)))
        mt = c.target - P[j]
        mn = float(np.hypot(*mt))
        if mn > 1e-6:
            r[col["m_v_to_target"]] = float(V[j] @ mt) / mn * TICK_RATE
        ts = np.where(is_gk, np.inf, t_opp[i])
        j0 = int(np.argmin(ts))
        ft = c.target - P[j0]
        fn = float(np.hypot(*ft))
        if fn > 1e-6:
            r[col["land0_v_to_target"]] = float(V[j0] @ ft) / fn * TICK_RATE
        if c.kind == "shot" and length > 1e-6:
            if is_gk.any():
                k = int(np.nonzero(is_gk)[0][0])
                side = float(gap[k] @ n)
                # + : moving toward the shot's line; - : away from it
                r[col["s_keeper_v_across"]] = -float(np.sign(side) if side != 0.0 else 1.0) * float(V[k] @ n) * TICK_RATE
                r[col["s_keeper_v_out"]] = -float(V[k] @ u) * TICK_RATE
            out = ~is_gk
            al = gap[out] @ u
            ac = gap[out] @ n
            ok = (al > 0.0) & (al < length)
            if ok.any():
                jj = int(np.argmin(np.where(ok, np.abs(ac), np.inf)))
                sd = float(np.sign(ac[jj]) if ac[jj] != 0.0 else 1.0)
                r[col["s_blocker_v_toward"]] = -sd * float(V[out][jj] @ n) * TICK_RATE


# ── Off the ball, our side has it: the spots ────────────────────────────────

SPOT_NAMES = (
    "is_station",
    "s_x", "s_y", "s_goal_dist", "s_goal_angle", "s_goal_mouth", "s_in_box",
    "d_time_s",                                   # his time to the spot
    "s_ball_dist", "s_lane",                      # the pass to him there, at his arrival (engine)
    "o1_dist", "o1_margin", "o2_margin",          # nearest opponents to the spot: their time minus his
    "mk_dist", "mk_vx", "mk_vy", "mk_margin",     # his marker (nearest to him): his time to the spot minus D's
    "s_offside_margin", "s_station_dist", "s_mate_dist",
    "s_their_goalside", "s_opps_within_5",
)


def spot_features(points, lanes, player, state) -> np.ndarray:
    """One row per spot he could go to (SPOT_NAMES); points[0] is his station
    (the shape anchor), as off_ball._candidate_points lists them."""
    team = state.get_team(player.team_id)
    pt, vec = _frame(team.direction)
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    pf = pt(pts)
    dist, ang, mouth = _goal_geom(pf)
    opps = state.opponents_of(player.team_id)
    P, V, S, C = _players(opps)
    t_opp = _times(P, V, S, C, pts)                                   # (n, 11)
    t_me = np.asarray(reach_ticks(player.pos, player.velocity, max(player.speed, 1e-9), pts,
                                  control_radius(player)), dtype=float).reshape(-1) / TICK_RATE
    d_opp = np.hypot(pts[:, None, 0] - P[None, :, 0], pts[:, None, 1] - P[None, :, 1])
    near = np.argsort(d_opp, axis=1)
    rows = np.zeros((len(pts), len(SPOT_NAMES)), dtype=np.float32)
    col = {n: i for i, n in enumerate(SPOT_NAMES)}
    rows[0, col["is_station"]] = 1.0
    rows[:, col["s_x"]], rows[:, col["s_y"]] = pf[:, 0], pf[:, 1]
    rows[:, col["s_goal_dist"]], rows[:, col["s_goal_angle"]], rows[:, col["s_goal_mouth"]] = dist, ang, mouth
    rows[:, col["s_in_box"]] = (pf[:, 0] >= PITCH_LENGTH - PENALTY_AREA_DEPTH) & (np.abs(pf[:, 1]) <= BOX_HALF_W)
    rows[:, col["d_time_s"]] = np.minimum(t_me, 10.0)
    rows[:, col["s_ball_dist"]] = np.hypot(*(pts - state.ball.pos).T)
    rows[:, col["s_lane"]] = np.asarray(lanes, dtype=float).reshape(-1)
    idx = np.arange(len(pts))
    rows[:, col["o1_dist"]] = d_opp[idx, near[:, 0]]
    rows[:, col["o1_margin"]] = np.clip(t_opp[idx, near[:, 0]] - t_me, -10, 10)
    rows[:, col["o2_margin"]] = np.clip(t_opp[idx, near[:, 1]] - t_me, -10, 10)
    g = np.hypot(*(P - player.pos).T)
    mk = int(np.argmin(g))
    mv = vec(V[mk]) - vec(player.velocity)
    rows[:, col["mk_dist"]] = g[mk]
    rows[:, col["mk_vx"]], rows[:, col["mk_vy"]] = mv[0], mv[1]
    rows[:, col["mk_margin"]] = np.clip(t_opp[:, mk] - t_me, -10, 10)
    from .offside import onside_limit
    onside = pt(np.array([onside_limit(state, team), GOAL_CENTER_Y]))[0]
    rows[:, col["s_offside_margin"]] = onside - pf[:, 0]
    rows[:, col["s_station_dist"]] = np.hypot(*(pts - pts[0]).T)
    mates = np.array([m.pos for m in team.players if m.player_id != player.player_id], dtype=float)
    rows[:, col["s_mate_dist"]] = np.min(np.hypot(pts[:, None, 0] - mates[None, :, 0],
                                                  pts[:, None, 1] - mates[None, :, 1]), axis=1)
    their = pt(P[[o.position != "GK" for o in opps]])
    rows[:, col["s_their_goalside"]] = (their[None, :, 0] > pf[:, None, 0]).sum(1)
    rows[:, col["s_opps_within_5"]] = (d_opp < 5.0).sum(1)
    return rows


# ── Off the ball, their side has it: the defending pool ─────────────────────

DEF_KINDS = ("press", "loose", "mark", "hold", "mark_other", "cut", "recover")
DEF_NAMES = (
    *[f"kind_{k}" for k in DEF_KINDS],
    "rules_allow",                                # today's rules would allow it
    "d_x", "d_y", "d_own_goal_dist",              # where it takes him (his frame)
    "d_time_s", "d_ball_dist",
    "o_rx", "o_ry", "o_vx", "o_vy", "o_own_goal_dist", "o_outlet_rank",   # the man it is about
    "c_target_dist", "c_own_goal_dist",           # the carrier
    "mates_near_target", "mates_engaged", "left_free", "ball_own_goal_dist",
)


def defend_features(pool, player, state, engaged=()) -> np.ndarray:
    """One row per option of a defender's pool (off_ball.DefOption; DEF_NAMES).
    Distances to OUR goal: his own goal line is x = 0 in his frame."""
    team = state.get_team(player.team_id)
    pt, vec = _frame(team.direction)
    me = pt(player.pos)
    owner = state.get_ball_owner()
    opps = {o.player_id: o for o in state.opponents_of(player.team_id)}
    mates = [m for m in team.players if m.player_id != player.player_id]
    mate_pos = np.array([m.pos for m in mates], dtype=float)
    ball = state.ball.pos
    targets = np.array([o.action.target_pos for o in pool], dtype=float)
    t_me = np.asarray(reach_ticks(player.pos, player.velocity, max(player.speed, 1e-9), targets,
                                  control_radius(player)), dtype=float).reshape(-1) / TICK_RATE
    carrier = owner if owner is not None and owner.team_id != player.team_id else None
    if carrier is not None:
        others = sorted((o for o in opps.values() if o.position != "GK" and o.player_id != carrier.player_id),
                        key=lambda o: float(np.hypot(*(o.pos - carrier.pos))))
        rank = {o.player_id: k for k, o in enumerate(others)}
    else:
        rank = {}
    # Who would be left free if he leaves: their men within 10 m of him with no
    # other team-mate of his within 4 m.
    left = 0
    for o in opps.values():
        if o.position == "GK" or float(np.hypot(*(o.pos - player.pos))) > 10.0:
            continue
        if not (np.hypot(*(mate_pos - o.pos).T) < 4.0).any():
            left += 1
    tf = pt(targets)
    rows = np.zeros((len(pool), len(DEF_NAMES)), dtype=np.float32)
    col = {n: i for i, n in enumerate(DEF_NAMES)}
    bf = pt(ball)
    for i, o in enumerate(pool):
        r = rows[i]
        r[col["kind_" + o.kind]] = 1.0
        r[col["rules_allow"]] = 1.0 if o.eligible else 0.0
        r[col["d_x"]], r[col["d_y"]] = tf[i]
        r[col["d_own_goal_dist"]] = float(np.hypot(*tf[i]))
        r[col["d_time_s"]] = min(t_me[i], 10.0)
        r[col["d_ball_dist"]] = float(np.hypot(*(targets[i] - ball)))
        man = opps.get(o.opponent_id) if o.opponent_id is not None else None
        if man is not None:
            mp = pt(man.pos)
            r[col["o_rx"]], r[col["o_ry"]] = mp - me
            r[col["o_vx"]], r[col["o_vy"]] = vec(man.velocity)
            r[col["o_own_goal_dist"]] = float(np.hypot(*mp))
            r[col["o_outlet_rank"]] = rank.get(man.player_id, 10)
        if carrier is not None:
            r[col["c_target_dist"]] = float(np.hypot(*(targets[i] - carrier.pos)))
            r[col["c_own_goal_dist"]] = float(np.hypot(*pt(carrier.pos)))
        r[col["mates_near_target"]] = float((np.hypot(*(mate_pos - targets[i]).T) < 3.0).sum())
        r[col["mates_engaged"]] = float(len(engaged))
        r[col["left_free"]] = float(left)
        r[col["ball_own_goal_dist"]] = float(np.hypot(*bf))
    return rows
