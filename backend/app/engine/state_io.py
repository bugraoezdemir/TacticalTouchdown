"""The canonical form of a Python match state (WP11 phase 0): what fb_engine's bridge must load and give back.

export(state) -> nested dicts/lists of plain values; diff(a, b) -> the first differences with their paths.
Caches that are rebuilt on demand (player lookups, mind_now/mind_at, keyed-luck counters) are left out; anything
the port does not carry yet (learning attempts, adapting in the game, soft choices, a player profile) must be empty,
or export() refuses loudly.
"""
import numpy as np

V2 = lambda v: None if v is None else [float(v[0]), float(v[1])]  # noqa: E731


def _opt_int(v):
    return None if v is None else int(v)


def _opt_float(v):
    return None if v is None else float(v)


# Genes are appended at the end (mind.GENES), and a Rust engine refuses a mind with genes it does not know. So each
# engine is sent the genes it knows: N_GENES of a build (2026-12-06 on), 107 for any build before (the gene count
# before intercept_guess). Genes beyond a build's count have nothing to act on in it.
_ENGINE_GENES_BEFORE_COUNT = 107
_ENGINE_GENES = {}


def engine_gene_count() -> int:
    if "n" not in _ENGINE_GENES:
        from app.engine.decisions import mind as M
        n = len(M.GENE_NAMES)
        try:
            import fb_engine
            n = min(n, int(getattr(fb_engine, "N_GENES", _ENGINE_GENES_BEFORE_COUNT)))
        except ImportError:
            pass
        _ENGINE_GENES["n"] = n
    return _ENGINE_GENES["n"]


def mind_desc(m):
    if m is None:
        return None
    from app.engine.decisions import mind as M
    n = engine_gene_count()
    if getattr(m, "split", False):
        known = set(M.GENE_NAMES[:n])
        return {"params": [[k, float(v)] for k, v in m.params.items() if k.split(":", 1)[0] in known]}
    return {"genes": [float(m.genes[g]) for g in M.GENE_NAMES[:n]]}


def mind_key(holder, m):
    """mind._here's cache on a player or team: (tick, variant key) when a split mind's variant is cached."""
    now = getattr(holder, "mind_now", None)
    at = int(getattr(holder, "mind_at", -1))
    if now is None or m is None or not getattr(m, "split", False):
        return at, None
    for k, v in m._made.items():
        if v is now:
            return at, [int(k[0]), int(k[1])]
    # A pickled MindSet loses its cache of variants (its __reduce__ keeps only the params): find a key whose variant
    # has the same genes -- any such key gives the same values.
    for place in range(45):
        for moment in range(-4, 5):
            if m.variant(place, moment).genes == now.genes:
                return at, [place, moment]
    raise ValueError("mind_now is not a variant of the holder's mind")


def _call(c):
    if c is None:
        return None
    return {"sender_id": int(c.sender_id), "team_id": int(c.team_id), "emitted_tick": int(c.emitted_tick),
            "spot": V2(c.spot), "ahead": _opt_float(c.ahead), "arrived_tick": _opt_int(c.arrived_tick),
            "best_gap": float(c.best_gap), "best_tick": int(c.best_tick), "via": V2(c.via), "behind": V2(c.behind)}


def _shape(c):
    if c is None:
        return None
    return {"caller_id": int(c.caller_id), "made_tick": int(c.made_tick), "heard_tick": int(c.heard_tick),
            "ball": V2(c.ball), "line": float(c.line), "back": float(c.back), "length": float(c.length),
            "across": float(c.across), "width": float(c.width), "centre_y": float(c.centre_y),
            "outlet_id": _opt_int(c.outlet_id), "previous": _shape(c.previous), "narrow": float(c.narrow)}


BIAS = ["shoot", "pass", "dribble", "pressing", "roaming", "offensiveness", "direct", "one_two", "attack_call",
        "pass_range", "breadth", "compactness", "possession", "crossing", "lofted", "risk", "tempo", "press_aggression",
        "man_marking", "wing_attacks"]
TACTICS = ["shoot", "pass_", "dribble", "pressing", "roaming", "offensiveness", "defensive_depth", "offensive_depth",
           "direct", "one_two", "attack_call", "pass_range", "breadth", "compactness", "possession", "crossing", "lofted",
           "risk", "tempo", "press_aggression", "man_marking", "wing_attacks"]


def player(p):
    if p.profile is not None:
        raise ValueError(f"player {p.player_id} has a learning profile: not carried by the port yet")
    ta = p.turn_aim
    if ta is not None:
        kind, rec, tgt, lofted, cross, tick = ta
        ta = {"kind": str(kind), "recipient": _opt_int(rec), "target": V2(tgt), "lofted": bool(lofted),
              "cross": bool(cross), "tick": int(tick)}
    dh = p.dribble_heading
    if dh is not None:
        dh = {"unit": V2(dh[0]), "tick": int(dh[1])}
    rs = p.runway_signal
    if rs is not None:
        rs = {"sender_id": int(rs.sender_id), "target_pos": V2(rs.target_pos), "emitted_tick": int(rs.emitted_tick)}
    return {
        "player_id": int(p.player_id), "team_id": int(p.team_id), "name": p.name, "position": p.position,
        "tactical": p.tactical, "pos": V2(p.pos), "velocity": V2(p.velocity), "speed": float(p.speed),
        "strength": float(p.strength), "intelligence": float(p.intelligence), "passing": float(p.passing),
        "goalkeeping": float(p.goalkeeping), "assigned_pos": V2(p.assigned_pos),
        "marking_target_id": _opt_int(p.marking_target_id), "has_ball": bool(p.has_ball), "runway_signal": rs,
        "attack_call": _call(p.attack_call), "join_cooldown_until": int(p.join_cooldown_until),
        "shooting": float(p.shooting), "dribbling": float(p.dribbling),
        "last_off_ball_target": V2(p.last_off_ball_target), "meet_target": V2(p.meet_target),
        "coming_to_strike": int(p.coming_to_strike), "leapt_at": int(p.leapt_at), "leap_y": float(p.leap_y),
        "marking_id": _opt_int(p.marking_id), "facing": V2(p.facing), "hold_ticks": int(p.hold_ticks),
        "turn_aim": ta, "dribble_heading": dh, "prev_move_target": V2(p.prev_move_target),
        "first_touch_speed": float(p.first_touch_speed), "first_touch_velocity": V2(p.first_touch_velocity),
        "first_touch_height": float(p.first_touch_height), "push_load": float(p.push_load),
        "anticipation": float(getattr(p, "anticipation", 1.0)),
        "bias": [_opt_float(getattr(p, "bias_" + b)) for b in BIAS], "mind": mind_desc(p.mind),
        "mind_at": _held(p)[0], "mind_key": _held(p)[1],
    }


_TEAM_OF = {}


def _held(p):
    """A player's cache holds a variant of HIS mind, or of his team's when he has none."""
    m = p.mind if p.mind is not None else _TEAM_OF.get(p.team_id)
    return mind_key(p, m)


def team(t):
    tc = t.tactics
    return {"team_id": int(t.team_id), "name": t.name, "players": [int(p.player_id) for p in t.players],
            "direction": int(t.direction),
            "tactics": {"v": [float(getattr(tc, n)) for n in TACTICS], "formation": tc.formation,
                        "custom_slots": [[int(a), float(b), float(c)] for a, b, c in tc.custom_slots],
                        "custom_runs": [[int(a), float(b), float(c)] for a, b, c in tc.custom_runs]},
            "commit_ticks": int(t.commit_ticks), "commit_from_x": float(t.commit_from_x),
            "commit_rest": int(t.commit_rest), "mind": mind_desc(t.mind),
            "mind_at": mind_key(t, t.mind)[0], "mind_key": mind_key(t, t.mind)[1], "in_possession": bool(t.in_possession),
            "won_tick": int(t.won_tick), "lost_tick": int(t.lost_tick)}


def _stats(s):
    from dataclasses import fields
    return {f.name: int(getattr(s, f.name)) for f in fields(s)}


def rng_state(g):
    st = g.bit_generator.state
    ss = g.bit_generator.seed_seq
    ent = ss.entropy
    ent = [int(ent)] if isinstance(ent, (int, np.integer)) else [int(x) for x in ent]
    if getattr(ss, "spawn_key", ()):
        raise ValueError("state.rng has a spawn key: not carried")
    return {"state": int(st["state"]["state"]), "inc": int(st["state"]["inc"]), "has_uint32": bool(st["has_uint32"]),
            "uinteger": int(st["uinteger"]), "entropy": ent}


def export(state):
    b = state.ball
    if state.learn_open or state.learn_done or state.adapt is not None:
        raise ValueError("learning attempts / adapting in the game: not carried by the port yet")
    for k in ("_hold", "_hold_event", "_hold_live", "_hold_sig", "_soft_gate", "_soft_prev"):
        if getattr(state, k, None):
            raise ValueError(f"state.{k} is set: that feature is not carried by the port yet")
    _TEAM_OF.clear()
    _TEAM_OF.update({state.home_team.team_id: state.home_team.mind, state.away_team.team_id: state.away_team.mind})
    dbm = state.dead_ball_motion
    pp = state.pending_places
    rsu = state.restart_setup
    sw = state.shot_watch
    return {
        "tick": int(state.tick),
        "ball": {"pos": V2(b.pos), "velocity": V2(b.velocity), "state": b.state, "owner_id": _opt_int(b.owner_id),
                 "last_toucher_team_id": _opt_int(b.last_toucher_team_id), "last_passer_id": _opt_int(b.last_passer_id),
                 "last_pass_tick": int(b.last_pass_tick), "last_dribbler_id": _opt_int(b.last_dribbler_id),
                 "last_shooter_id": _opt_int(b.last_shooter_id),
                 "offside_suspects": sorted(int(x) for x in b.offside_suspects),
                 "intended_receiver_id": _opt_int(b.intended_receiver_id), "dribble_meet": V2(b.dribble_meet),
                 "dribble_meet_tick": int(b.dribble_meet_tick), "no_capture_id": _opt_int(b.no_capture_id),
                 "no_capture_until": int(b.no_capture_until), "restart_taker_id": _opt_int(b.restart_taker_id),
                 "restart_kind": b.restart_kind, "struck_from": V2(b.struck_from), "pass_target": V2(b.pass_target),
                 "struck_error": V2(getattr(b, "struck_error", None)),
                 "struck_tick": int(b.struck_tick), "height": float(b.height), "vz": float(b.vz),
                 "curl": float(b.curl), "is_cross": bool(b.is_cross), "cross_team_id": _opt_int(b.cross_team_id),
                 "cross_tick": int(b.cross_tick), "shot_from_cross": bool(b.shot_from_cross),
                 "to_runner": bool(b.to_runner)},
        "players": [player(p) for p in state.all_players()],
        "home": team(state.home_team), "away": team(state.away_team),
        "match_id": str(state.match_id), "half": int(state.half),
        "first_kickoff_team_id": _opt_int(state.first_kickoff_team_id), "finished": bool(state.finished),
        "rng": rng_state(state.rng), "restart_pause": int(state.restart_pause),
        "kickoff_pending": bool(state.kickoff_pending),
        "pending_places": None if pp is None else {"places": [[int(k), V2(v)] for k, v in pp[0].items()],
                                                    "ball": V2(pp[1])},
        "pending_places_at": int(state.pending_places_at),
        "dead_ball_motion": None if dbm is None else {"velocity": V2(dbm[0]), "height": float(dbm[1]),
                                                       "vz": float(dbm[2])},
        "gk_hold_ticks": int(state.gk_hold_ticks),
        "restart_setup": None if rsu is None else {
            "kind": rsu.kind, "team_id": int(rsu.team_id), "taker_id": int(rsu.taker_id), "spot": V2(rsu.spot),
            "started_tick": int(rsu.started_tick), "goal_x": _opt_float(rsu.goal_x),
            "ready_tick": _opt_int(rsu.ready_tick), "arrived_tick": _opt_int(rsu.arrived_tick)},
        "possession_team_id": _opt_int(state.possession_team_id),
        "restart_waits": [[str(k), int(t), bool(f)] for k, t, f in state.restart_waits],
        "rules_restart": bool(getattr(state, "rules_restart", False)),
        "rules_end": bool(getattr(state, "rules_end", False)),
        "one_pass": bool(getattr(state, "one_pass", False)),
        "aerial": bool(getattr(state, "aerial", False)),
        "woodwork": bool(getattr(state, "woodwork", False)),
        "pass_race": bool(getattr(state, "pass_race", False)),
        "pass_race_old_team": int(getattr(state, "pass_race_old_team", 0)),
        "half_over": int(getattr(state, "half_over", 0)),
        "reaction": bool(getattr(state, "reaction", False)),
        "react_player_ticks": int(getattr(state, "react_player_ticks", 15)),
        "react_ball_ticks": int(getattr(state, "react_ball_ticks", 8)),
        "seen": [[int(t), [list(r) for r in ps], list(bl), _opt_int(o)] for t, ps, bl, o in getattr(state, "seen", [])],
        "push_intents": [[int(k), int(v)] for k, v in state.push_intents.items()],
        "training": bool(state.training), "home_score": int(state.home_score), "away_score": int(state.away_score),
        "stats": {"home": _stats(state.stats.home), "away": _stats(state.stats.away),
                  "home_players": [[int(k), _stats(v)] for k, v in sorted(state.stats.home_players.items())],
                  "away_players": [[int(k), _stats(v)] for k, v in sorted(state.stats.away_players.items())]},
        "events": [{"kind": e.kind, "tick": int(e.tick), "team_id": _opt_int(e.team_id), "team_name": e.team_name,
                    "player_name": e.player_name, "detail": e.detail} for e in state.events],
        "shape_calls": [[int(k), _shape(v)] for k, v in state.shape_calls.items()],
        "shape_calls_waiting": [[int(k), _shape(v)] for k, v in state.shape_calls_waiting.items()],
        "shot_watch": None if sw is None else {
            "shooter_id": int(sw.shooter_id), "team_id": int(sw.team_id), "tick": int(sw.tick),
            "predicted_on": bool(sw.predicted_on), "score": [int(sw.score[0]), int(sw.score[1])],
            "deflected": bool(sw.deflected)},
        "tiebreak_rank": None if state._tiebreak_rank is None else [[int(k), int(v)] for k, v in state._tiebreak_rank.items()],
        "ball_prev_pos": V2(state.ball_prev_pos),
    }


def _arr(v):
    return None if v is None else np.array((float(v[0]), float(v[1])))


def _mind_of_desc(d, keep):
    """The mind object for a description: `keep` when it describes the same mind (minds do not change in a match)."""
    if d is None:
        return None
    if mind_desc(keep) == d:
        return keep
    from app.engine.decisions import mind as M
    if "params" in d:
        return M.MindSet({k: v for k, v in d["params"]})
    return M.Mind(dict(zip(M.GENE_NAMES, d["genes"])))


def _set_held(holder, own, team_mind, at, key):
    """mind._here's cache: the variant of the mind the holder decides with, for tick `at` (None: nothing kept)."""
    holder.mind_at = int(at)
    m = own if own is not None else team_mind
    if key is None or m is None or not getattr(m, "split", False):
        holder.mind_now = None
    else:
        holder.mind_now = m.variant(int(key[0]), int(key[1]))


def _shape_back(d):
    if d is None:
        return None
    from app.engine.decisions.shape_call import ShapeCall
    return ShapeCall(caller_id=d["caller_id"], made_tick=d["made_tick"], heard_tick=d["heard_tick"], ball=_arr(d["ball"]),
                     line=d["line"], back=d["back"], length=d["length"], across=d["across"], width=d["width"],
                     centre_y=d["centre_y"], outlet_id=d["outlet_id"], previous=_shape_back(d["previous"]),
                     narrow=d["narrow"])


def load_into(template, c, inplace=False):
    """A Python GameState for the canonical form `c` (the inverse of export): a deep copy of `template` -- the same
    match (its names, kits, tactics, minds) at any moment -- with every carried field set from `c`. Caches rebuilt on
    demand stay as the copy has them; the per-tick mind caches are set from mind_at / mind_key. Check:
    parity/check_load.py (export(load_into(...)) == c, and Python continues from it as Rust does)."""
    import copy
    from app.engine.models import MatchEvent, PlayerStats, TeamStats
    from app.engine.restart_runs import RestartSetup
    from app.engine.shot_stats import ShotWatch
    from app.engine.signals import AttackCall, RunwaySignal
    # inplace (2026-12-06, the live match on the Rust engine, FB_LIVE_RUST): set the template itself, so everything
    # holding it (the page's player list, the ladder's observer) follows; every carried field is set either way
    s = template if inplace else copy.deepcopy(template)
    s.tick = c["tick"]
    b, cb = s.ball, c["ball"]
    for k in ("state", "owner_id", "last_toucher_team_id", "last_passer_id", "last_pass_tick", "last_dribbler_id",
              "last_shooter_id", "intended_receiver_id", "dribble_meet_tick", "no_capture_id", "no_capture_until",
              "restart_taker_id", "restart_kind", "struck_tick", "height", "vz", "curl", "is_cross", "cross_team_id",
              "cross_tick", "shot_from_cross", "to_runner"):
        setattr(b, k, cb[k])
    for k in ("pos", "velocity", "dribble_meet", "struck_from", "pass_target"):
        setattr(b, k, _arr(cb[k]))
    b.struck_error = _arr(cb.get("struck_error"))                # absent before 2026-12-02 (evening)
    b.offside_suspects = frozenset(cb["offside_suspects"])
    teams = {s.home_team.team_id: s.home_team, s.away_team.team_id: s.away_team}
    for t, ct in ((s.home_team, c["home"]), (s.away_team, c["away"])):
        if [p.player_id for p in t.players] != ct["players"] or t.tactics.formation != ct["tactics"]["formation"]:
            raise ValueError("load_into: the template is another match")
        t.direction = ct["direction"]
        for k in ("commit_ticks", "commit_from_x", "commit_rest", "in_possession", "won_tick", "lost_tick"):
            setattr(t, k, ct[k])
        t.mind = _mind_of_desc(ct["mind"], t.mind)
    for t, ct in ((s.home_team, c["home"]), (s.away_team, c["away"])):
        _set_held(t, None, t.mind, ct["mind_at"], ct["mind_key"])
    for cp in c["players"]:
        p = s.get_player(cp["player_id"])
        for k in ("name", "position", "tactical", "speed", "strength", "intelligence", "passing", "goalkeeping",
                  "marking_target_id", "has_ball", "join_cooldown_until", "shooting", "dribbling", "coming_to_strike",
                  "leapt_at", "leap_y", "marking_id", "hold_ticks", "first_touch_speed", "first_touch_height", "push_load"):
            setattr(p, k, cp[k])
        for k in ("pos", "velocity", "assigned_pos", "last_off_ball_target", "meet_target", "facing", "prev_move_target",
                  "first_touch_velocity"):
            setattr(p, k, _arr(cp[k]))
        rs = cp["runway_signal"]
        p.runway_signal = None if rs is None else RunwaySignal(rs["sender_id"], _arr(rs["target_pos"]), rs["emitted_tick"])
        ac = cp["attack_call"]
        p.attack_call = None if ac is None else AttackCall(
            sender_id=ac["sender_id"], team_id=ac["team_id"], emitted_tick=ac["emitted_tick"], spot=_arr(ac["spot"]),
            ahead=ac["ahead"], arrived_tick=ac["arrived_tick"], best_gap=ac["best_gap"], best_tick=ac["best_tick"],
            via=_arr(ac["via"]), behind=_arr(ac["behind"]))
        ta = cp["turn_aim"]
        p.turn_aim = None if ta is None else (ta["kind"], ta["recipient"], _arr(ta["target"]), ta["lofted"], ta["cross"],
                                              ta["tick"])
        dh = cp["dribble_heading"]
        p.dribble_heading = None if dh is None else (_arr(dh["unit"]), dh["tick"])
        for name, v in zip(BIAS, cp["bias"]):
            setattr(p, "bias_" + name, v)
        p.anticipation = float(cp.get("anticipation", 1.0))
        p.mind = _mind_of_desc(cp["mind"], p.mind)
        _set_held(p, p.mind, teams[p.team_id].mind, cp["mind_at"], cp["mind_key"])
    s.match_id, s.half = c["match_id"], c["half"]
    s.first_kickoff_team_id, s.finished = c["first_kickoff_team_id"], c["finished"]
    r = c["rng"]
    bg = s.rng.bit_generator
    if [int(x) for x in np.atleast_1d(bg.seed_seq.entropy)] != [int(x) for x in r["entropy"]]:
        raise ValueError("load_into: the template's generator was seeded otherwise")
    st = bg.state
    st["state"]["state"], st["state"]["inc"] = r["state"], r["inc"]
    st["has_uint32"], st["uinteger"] = int(r["has_uint32"]), r["uinteger"]
    bg.state = st
    s.restart_pause, s.kickoff_pending = c["restart_pause"], c["kickoff_pending"]
    pp = c["pending_places"]
    s.pending_places = None if pp is None else ({int(k): _arr(v) for k, v in pp["places"]}, _arr(pp["ball"]))
    s.pending_places_at = c["pending_places_at"]
    dbm = c["dead_ball_motion"]
    s.dead_ball_motion = None if dbm is None else (_arr(dbm["velocity"]), dbm["height"], dbm["vz"])
    s.gk_hold_ticks = c["gk_hold_ticks"]
    rsu = c["restart_setup"]
    s.restart_setup = None if rsu is None else RestartSetup(
        kind=rsu["kind"], team_id=rsu["team_id"], taker_id=rsu["taker_id"], spot=_arr(rsu["spot"]),
        started_tick=rsu["started_tick"], goal_x=rsu["goal_x"], ready_tick=rsu["ready_tick"], arrived_tick=rsu["arrived_tick"])
    s.possession_team_id = c["possession_team_id"]
    s.restart_waits = [(k, t, f) for k, t, f in c["restart_waits"]]
    s.rules_restart = bool(c.get("rules_restart", False))       # absent in states saved before 2026-12-02
    s.rules_end = bool(c.get("rules_end", False))
    s.one_pass = bool(c.get("one_pass", False))                   # absent before 2026-12-03 (evening)
    s.aerial = bool(c.get("aerial", False))                       # absent before 2026-12-03 (night)
    s.woodwork = bool(c.get("woodwork", False))                   # absent before 2026-12-08
    s.pass_race = bool(c.get("pass_race", False))                 # absent before 2026-12-05
    s.pass_race_old_team = int(c.get("pass_race_old_team", 0))    # absent before 2026-12-06
    s.half_over = int(c.get("half_over", 0))
    s.reaction = bool(c.get("reaction", False))                   # absent before 2026-12-02 (evening)
    s.react_player_ticks = int(c.get("react_player_ticks", 15))   # absent before 2026-12-03
    s.react_ball_ticks = int(c.get("react_ball_ticks", 8))
    s.seen = [(int(t), [tuple(float(x) for x in r) for r in ps], tuple(float(x) for x in bl), o)
              for t, ps, bl, o in c.get("seen", [])]
    s.push_intents = {int(k): int(v) for k, v in c["push_intents"]}
    s.training, s.home_score, s.away_score = c["training"], c["home_score"], c["away_score"]
    sd = c["stats"]
    s.stats.home, s.stats.away = TeamStats(**sd["home"]), TeamStats(**sd["away"])
    s.stats.home_players = {int(k): PlayerStats(**v) for k, v in sd["home_players"]}
    s.stats.away_players = {int(k): PlayerStats(**v) for k, v in sd["away_players"]}
    s.events = [MatchEvent(e["kind"], e["tick"], e["team_id"], e["team_name"], e["player_name"], e["detail"])
                for e in c["events"]]
    s.shape_calls = {int(k): _shape_back(v) for k, v in c["shape_calls"]}
    s.shape_calls_waiting = {int(k): _shape_back(v) for k, v in c["shape_calls_waiting"]}
    sw = c["shot_watch"]
    s.shot_watch = None if sw is None else ShotWatch(shooter_id=sw["shooter_id"], team_id=sw["team_id"], tick=sw["tick"],
                                                    predicted_on=sw["predicted_on"], score=tuple(sw["score"]),
                                                    deflected=sw["deflected"])
    tr = c["tiebreak_rank"]
    s._tiebreak_rank = None if tr is None else {int(k): int(v) for k, v in tr}
    s.ball_prev_pos = _arr(c["ball_prev_pos"])
    return s


def diff(a, b, path="", out=None, limit=20):
    """Differences between two canonical states: [(path, a, b)], floats compared bit for bit."""
    if out is None:
        out = []
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in list(a) + [k for k in b if k not in a]:
            if k not in a or k not in b:
                out.append((f"{path}.{k}", a.get(k, "<missing>"), b.get(k, "<missing>")))
            else:
                diff(a[k], b[k], f"{path}.{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path + ".len", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out, limit)
    elif isinstance(a, float) and isinstance(b, float):
        if np.float64(a).tobytes() != np.float64(b).tobytes():
            out.append((path, a, b))
    elif type(a) is not type(b) or a != b:
        out.append((path, a, b))
    return out
