"""Recording and credits of one match, live or headless (personal minds, WP10).

A Recorder attaches to a GameState (attach) and is fed after every tick (after_tick); at full time finish()
works out the credits and save() writes the recording. The engine's hooks (the carrier's decision, the defenders'
choices) are installed once per process and pass each call to the recorder of the match it belongs to, so a live
match and others can run side by side.

RECORDING: frames every FRAME_EVERY ticks (10 a second): each player's position, velocity and facing, the ball's
position, velocity and height, its owner, each defender's defending choice (kind, the opponent aimed at); events:
kicks (raw velocity, vz, curl, receiver, target), possession changes, shots (the engine's position value and the
shot model's value), goals, saves, blocks; every carrier decision (the engine's TOP_K best candidates by utility,
raw parameters, the one chosen); spells; every credit.

CREDITS (the user, 2026-11-19). V = the value function (data/value_v0.json): the side's expected goals minus the
opponent's over the next 15 s from the situation of the player on the ball, computed every tick he has it.
  dribble/hold  the carrier: V when he releases or loses it minus V when he got it.
  pass          completed: dV = V at the reception - V at the release, to the passer AND to the receiver.
  loss          dV = -(their V at the gain) - our V at the release, charged to the player who lost it; the winner
                gets -dV (interception, tackle, recovery).
  shot          the shot's value (shot model) - V when he shot; a block earns the blocker the shot's value; the
                keeper gets the shot's value if he saved it, the shot's value minus 1 if it went in.
  chain         every credit of an action also reaches the earlier players of the same possession, halved per link.
  defending     pressers, chokers and cutters of the player who lost the ball share half the winner's credit; on a
                completed pass that gains value the defenders marking or cutting toward the receiver share minus
                half of the gain (with none, the nearest takes minus a quarter); a carrier's gain on the ball costs
                the defenders pressing him half of it.
  dead ball     out of play counts as a loss to the side that restarts (no winner); our own restart starts anew."""
import json
import os

import numpy as np

from . import shots as S

FRAME_EVERY = 3
CHAIN = 0.5
TOP_K = 20
# Outcome credits (the user, 2026-11-20), on top of the value-based ones:
GOAL_CHAIN = (1.0, 0.5, 0.25)    # a goal's luck (1 - its chance) to the scorer, the assister, the one before him
LOSS_WEIGHT = 2.0                # the player who loses the ball is charged twice the value lost
QUICK_LOSS_TICKS = 30            # lost within 1 s of getting it: a bad pass ...
BAD_PASS = 0.5                   # ... the passer is charged half the value lost on top of his chain share
CLEAN_SHEET, CONCEDED = 0.3, 0.1  # keeper and back four (slots 0-4): + for a clean sheet, - for every goal let in
TOKEN_F = 22
DEF_KINDS = {"press": 1, "choke": 2, "cut": 3, "mark": 4, "hold": 5, "recover": 6, "loose": 7, "cover": 8}
KICK_KINDS = {"stationary": 0, "in_pass": 1, "in_shot": 2, "in_dribble": 3}
CAND_KINDS = {"pass": 1, "dribble": 2, "shot": 3, "hold": 4}
DATA = S.DATA

_REG: dict = {}             # id(state) -> Recorder
_PICKED: dict = {}          # id(state) -> the candidate the engine picked this decision
_INSTALLED = [False]


def install():
    """The engine's hooks, once per process; each passes to the recorder of its own match."""
    if _INSTALLED[0]:
        return
    from ..decisions import def_pool, on_ball
    orig_action, orig_decide, prev_hook = on_ball._action_from, on_ball._decide, def_pool.HOOK

    def action_from(best, player, state):
        _PICKED[id(state)] = best
        return orig_action(best, player, state)

    def decide(candidates, player, state):
        _PICKED.pop(id(state), None)
        action = orig_decide(candidates, player, state)
        rec = _REG.get(id(state))
        if rec is not None and candidates:
            rec.on_decision(candidates, _PICKED.get(id(state)), player, state)
        return action

    def dhook(player, state, pool, chosen, utility):
        rec = _REG.get(id(state))
        if rec is not None:
            rec.def_choice[player.player_id] = (state.tick, DEF_KINDS.get(chosen.kind, 9), chosen.opponent_id)
        if prev_hook is not None:
            prev_hook(player, state, pool, chosen, utility)

    on_ball._action_from, on_ball._decide = action_from, decide
    def_pool.HOOK = dhook
    _INSTALLED[0] = True


class _Value:
    def __init__(self, path=os.path.join(DATA, "value_v0.json")):
        v = json.load(open(path))
        self.mu, self.sd, self.w = (np.array(v[k], float) for k in ("mu", "sd", "w"))
        self.b = float(v["b"])

    def __call__(self, player, state):
        from .. import situations as SIT
        x = np.asarray(SIT.situation_features(player, state), float)
        return float(((x - self.mu) / self.sd) @ self.w + self.b)


_MODELS: dict = {}


def _models():
    if not _MODELS:
        _MODELS.update(value=_Value(), shot=S.ShotModel(), cal=S.Calibration())
    return _MODELS


class Recorder:
    def __init__(self, state):
        install()
        m = _models()
        self.value, self.shot_model, self.cal = m["value"], m["shot"], m["cal"]
        self.players = list(state.home_team.players) + list(state.away_team.players)
        self.order = {p.player_id: i for i, p in enumerate(self.players)}
        self.def_choice = {}
        self.decisions = []
        self.frames = dict(pos=[], vel=[], face=[], ball=[], owner=[], dkind=[], dopp=[], tick=[])
        self.ev = dict(kick=[], own=[], shot=[], goal=[], save=[], block=[])
        self.spells = []
        self.cur = dict(pid=None, v=0.0, T=None, Tpid=None, dead=False, poss=0, last_team=None, struck=None,
                        shots=(0, 0), goals=(0, 0), saves=(0, 0), blocked=(0, 0), shot_open=None, block_cand=None)
        self.state_id = id(state)
        _REG[id(state)] = self
        self.credits = None

    @classmethod
    def attach(cls, state):
        return cls(state)

    def detach(self):
        _REG.pop(self.state_id, None)
        _PICKED.pop(self.state_id, None)

    # -- hooks -------------------------------------------------------------------------------------------------
    def on_decision(self, candidates, best, player, state):
        from ..constants import TICK_RATE
        u = [float(c.utility) if getattr(c, "utility", None) is not None else -1e9 for c in candidates]
        keep = sorted(range(len(candidates)), key=lambda i: -u[i])[:TOP_K]
        k = next((i for i, c in enumerate(candidates) if c is best), -1)
        if k >= 0 and k not in keep:
            keep[-1] = k
        self.decisions.append((state.tick, self.order.get(player.player_id, -1), keep.index(k) if k in keep else -1, [
            (CAND_KINDS.get(c.kind, 9), float(c.target[0]), float(c.target[1]),
             float(getattr(c, "speed", 0.0) or 0.0) * TICK_RATE, float(getattr(c, "vz", 0.0) or 0.0),
             float(getattr(c, "curl", 0.0) or 0.0), u[i] if u[i] > -1e8 else float("nan"))
            for i, c in ((i, candidates[i]) for i in keep)]))

    def _tokens(self, player, state):
        from .. import situations as SIT
        team = state.get_team(player.team_id)
        pt, vec = SIT._frame(team.direction)
        other = state.away_team if team is state.home_team else state.home_team
        players = list(team.players) + list(other.players)
        T = np.zeros((len(players) + 1, TOKEN_F), np.float32)
        for i, p in enumerate(players):
            mate = p.team_id == player.team_id
            pp, vv = pt(p.pos), vec(p.velocity)
            T[i, 0:4] = [pp[0], pp[1], vv[0], vv[1]]
            T[i, 8:12] = [float(mate), float(not mate), float(p.position == "GK"), float(p.player_id == player.player_id)]
        bp, bv = pt(state.ball.pos), vec(state.ball.velocity)
        T[-1, 0:4] = [bp[0], bp[1], bv[0], bv[1]]
        T[-1, 13] = 1.0
        return T

    def after_tick(self, state):
        from ..constants import PITCH_LENGTH, TICK_RATE
        from ..decisions.value import shot_value
        t, b, cur, ev, spells = state.tick, state.ball, self.cur, self.ev, self.spells
        if (state.restart_pause > 0 or state.pending_places is not None or state.kickoff_pending) \
                and b.owner_id != cur["pid"]:
            cur["dead"] = True
        if b.struck_tick != cur["struck"] and cur["pid"] is not None:
            cur["struck"] = b.struck_tick
            ev["kick"].append((t, self.order.get(cur["pid"], -1), KICK_KINDS.get(b.state, 9),
                               float(b.velocity[0]) * TICK_RATE, float(b.velocity[1]) * TICK_RATE,
                               float(b.vz) * TICK_RATE, float(b.curl),
                               self.order.get(b.intended_receiver_id, -1) if b.intended_receiver_id is not None else -1,
                               float(b.pass_target[0]) if b.pass_target is not None else np.nan,
                               float(b.pass_target[1]) if b.pass_target is not None else np.nan))
        if b.owner_id is not None:
            owner = state.get_player(b.owner_id)
            v = self.value(owner, state)
            if b.owner_id != cur["pid"]:
                ev["own"].append((t, self.order.get(b.owner_id, -1), owner.team_id))
                if cur["pid"] is not None and spells and spells[-1][3] < 0:
                    spells[-1][3], spells[-1][5] = t, cur["v"]
                if cur["dead"] or cur["last_team"] != owner.team_id:
                    cur["poss"] += 1
                spells.append([b.owner_id, owner.team_id, t, -1, v, None, "dead" if cur["dead"] else "", cur["poss"]])
                cur["pid"], cur["last_team"], cur["dead"] = b.owner_id, owner.team_id, False
            elif spells and spells[-1][3] >= 0 and spells[-1][0] == b.owner_id:
                spells[-1][3] = -1          # his own touch again: the same spell goes on
            cur["v"] = v
            goal_x = PITCH_LENGTH if state.get_team(owner.team_id).direction == 1 else 0.0
            if abs(goal_x - float(owner.pos[0])) < 40.0:
                cur["T"], cur["Tpid"] = self._tokens(owner, state), owner.player_id
        elif cur["pid"] is not None and spells and spells[-1][3] < 0:
            spells[-1][3], spells[-1][5] = t, cur["v"]
        hs, as_ = state.stats.home, state.stats.away
        for side, team, n in ((0, state.home_team, hs.shots), (1, state.away_team, as_.shots)):
            for _ in range(n - cur["shots"][side]):
                goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
                xg = float(shot_value(np.array([float(b.pos[0]), float(b.pos[1])]), goal_x))
                shooter = -1
                for cand in (b.last_shooter_id, cur["pid"]):
                    if cand is not None and state.get_player(cand).team_id == team.team_id:
                        shooter = cand
                        break
                row = np.array([t, team.team_id, float(b.pos[0]), float(b.pos[1]), float(b.height), goal_x, xg])
                q = (self.shot_model.predict(S.features(cur["T"], row)) if cur["T"] is not None and cur["Tpid"] == shooter
                     else self.cal(xg))
                ev["shot"].append((t, team.team_id, shooter, float(b.pos[0]), float(b.pos[1]), float(b.height), xg, q))
                cur["shot_open"] = (len(ev["shot"]) - 1, team.team_id, np.array(b.velocity, float))
                cur["block_cand"] = None
        cur["shots"] = (hs.shots, as_.shots)
        if cur["shot_open"] is not None and b.state == "in_shot":
            k, team_id, v0 = cur["shot_open"]
            v1 = np.array(b.velocity, float)
            n0, n1 = np.hypot(*v0), np.hypot(*v1)
            if n0 > 1e-6 and n1 > 1e-6 and float(v0 @ v1) / (n0 * n1) < 0.94 and cur["block_cand"] is None:
                near = [p for p in self.players if p.team_id != team_id and p.position != "GK"]
                dd = [float(np.hypot(*(p.pos - b.pos))) for p in near]
                if near and min(dd) < 2.0:
                    cur["block_cand"] = (k, near[int(np.argmin(dd))].player_id)
            cur["shot_open"] = (k, team_id, v1)
        for side, n in ((0, hs.shots_blocked), (1, as_.shots_blocked)):
            if n > cur["blocked"][side] and cur["block_cand"] is not None:
                ev["block"].append((t, cur["block_cand"][0], cur["block_cand"][1]))
                cur["block_cand"] = None
        cur["blocked"] = (hs.shots_blocked, as_.shots_blocked)
        for side, team, n in ((0, state.home_team, hs.saves), (1, state.away_team, as_.saves)):
            if n > cur["saves"][side]:
                gk = next(p for p in team.players if p.position == "GK")
                ev["save"].append((t, gk.player_id, len(ev["shot"]) - 1))
        cur["saves"] = (hs.saves, as_.saves)
        for side, team, n in ((0, state.home_team, hs.goals), (1, state.away_team, as_.goals)):
            for _ in range(n - cur["goals"][side]):
                ev["goal"].append((t, team.team_id, len(ev["shot"]) - 1))
        cur["goals"] = (hs.goals, as_.goals)
        if t % FRAME_EVERY == 0:
            f = self.frames
            f["tick"].append(t)
            f["pos"].append([p.pos for p in self.players])
            f["vel"].append([p.velocity * TICK_RATE for p in self.players])
            f["face"].append([p.facing if p.facing is not None else (0.0, 0.0) for p in self.players])
            f["ball"].append([b.pos[0], b.pos[1], b.velocity[0] * TICK_RATE, b.velocity[1] * TICK_RATE, b.height])
            f["owner"].append(self.order.get(b.owner_id, -1) if b.owner_id is not None else -1)
            dk, do = [], []
            for p in self.players:
                c = self.def_choice.get(p.player_id)
                fresh = c is not None and t - c[0] <= FRAME_EVERY
                dk.append(c[1] if fresh else 0)
                do.append(self.order.get(c[2], -1) if fresh and c[2] is not None else -1)
            f["dkind"].append(dk)
            f["dopp"].append(do)

    # -- full time ----------------------------------------------------------------------------------------------
    def finish(self, state, full_time=True):
        """Close the last spell, work out the credits. Returns per side (11 slots) the totals and by kind.
        full_time: also the clean sheet / goals let in of the keeper and back four (not for a replayed moment)."""
        if self.spells and self.spells[-1][3] < 0:
            self.spells[-1][3], self.spells[-1][5] = state.tick, self.cur["v"]
        self.credits = assign_credits(self.spells, self.ev, self.frames, self.order)
        half = len(self.order) // 2
        if full_time:
            for side, against in ((0, state.away_score), (1, state.home_score)):
                amount, kind = (CLEAN_SHEET, "clean_sheet") if against == 0 else (-CONCEDED * against, "conceded")
                for slot in range(5):
                    self.credits.append((state.tick, side * half + slot, amount, kind))
        total = np.zeros((2, half))
        by_kind = {}
        for _, idx, amount, kind in self.credits:
            side, slot = divmod(idx, half)
            total[side, slot] += amount
            by_kind.setdefault(kind, np.zeros((2, half)))[side, slot] += amount
        self.detach()
        q = {1: 0.0, 2: 0.0}
        for s in self.ev["shot"]:
            q[int(s[1])] += float(s[7])
        return dict(credit=total.tolist(), by_kind={k: v.tolist() for k, v in by_kind.items()},
                    xg=[q[1], q[2]], n_credits=len(self.credits))

    def save(self, path, meta):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        kinds = sorted({c[3] for c in self.credits or []})
        d = self.decisions
        np.savez_compressed(
            path, tick=np.array(self.frames["tick"], np.int32), pos=np.array(self.frames["pos"], np.float16),
            vel=np.array(self.frames["vel"], np.float16), face=np.array(self.frames["face"], np.float16),
            ball=np.array(self.frames["ball"], np.float16), owner=np.array(self.frames["owner"], np.int8),
            dkind=np.array(self.frames["dkind"], np.int8), dopp=np.array(self.frames["dopp"], np.int8),
            kicks=np.array(self.ev["kick"], np.float32).reshape(-1, 10),
            own=np.array(self.ev["own"], np.int32).reshape(-1, 3),
            shots=np.array([(s[0], s[1], self.order.get(s[2], -1)) + tuple(s[3:]) for s in self.ev["shot"]],
                           np.float32).reshape(-1, 8),
            goals=np.array(self.ev["goal"], np.int32).reshape(-1, 3),
            saves=np.array([(s[0], self.order.get(s[1], -1), s[2]) for s in self.ev["save"]], np.int32).reshape(-1, 3),
            blocks=np.array([(b[0], b[1], self.order.get(b[2], -1)) for b in self.ev["block"]], np.int32).reshape(-1, 3),
            dec_head=np.array([(x[0], x[1], x[2]) for x in d], np.int32).reshape(-1, 3),
            dec_n=np.array([len(x[3]) for x in d], np.int16),
            dec_rows=np.array([c for x in d for c in x[3]], np.float32).reshape(-1, 7),
            spells=np.array([[self.order.get(s[0], -1), s[1], s[2], s[3], s[4], s[5] if s[5] is not None else np.nan, s[7]]
                             for s in self.spells], np.float32).reshape(-1, 7),
            credits=np.array([(c[0], c[1], c[2], kinds.index(c[3])) for c in self.credits or []],
                             np.float32).reshape(-1, 4),
            credit_kinds=np.array(kinds), meta=json.dumps(meta))


def assign_credits(spells, ev, frames, order):
    """[(tick, player index, amount, kind)]; player index = place in home + away players (side = index // 11)."""
    credits = []
    blocked = {b[1]: b[2] for b in ev["block"]}
    saved = {s[2] for s in ev["save"]}
    scored = {g[2] for g in ev["goal"]}
    shots_by = {}
    for i, s in enumerate(ev["shot"]):
        shots_by.setdefault(s[2], []).append((s[0], i))
    ftick = np.array(frames["tick"]) if frames["tick"] else np.zeros(0)
    n = len(order)
    half = n // 2
    dkind = np.array(frames["dkind"]).reshape(-1, n)
    dopp = np.array(frames["dopp"]).reshape(-1, n)
    fpos = np.array(frames["pos"], float).reshape(-1, n, 2)
    inv = {v: k for k, v in order.items()}

    def give(t, pid, amount, kind):
        if pid in order and amount != 0.0 and np.isfinite(amount):
            credits.append((t, order[pid], float(amount), kind))

    def chain(t, links, amount, kind):
        f = CHAIN
        for pid in links:
            give(t, pid, amount * f, kind + "_chain")
            f *= CHAIN

    def frame_at(t):
        return max(int(np.searchsorted(ftick, t, side="right")) - 1, 0)

    def defenders_on(t, target_pid, kinds, window=2):
        if target_pid not in order or not len(ftick):
            return []
        j, tgt, out = frame_at(t), order[target_pid], set()
        for jj in range(max(0, j - window), j + 1):
            out.update(int(i) for i in np.where(np.isin(dkind[jj], kinds) & (dopp[jj] == tgt))[0])
        return [inv[i] for i in out]

    def nearest_opponent(t, pid):
        if pid not in order or not len(ftick):
            return None
        j, me = frame_at(t), order[pid]
        cand = [i for i in range(n) if i // half != me // half and i % half != 0]
        d = [float(np.hypot(*(fpos[j, i] - fpos[j, me]))) for i in cand]
        return inv[cand[int(np.argmin(d))]] if cand else None

    links, poss = [], None
    for k, s in enumerate(spells):
        pid, team, t_in, t_out, v_in, v_out, _start, p_id = s
        v_out = v_in if v_out is None else v_out
        if p_id != poss:
            poss, links = p_id, []
        gain = v_out - v_in
        give(t_out, pid, gain, "dribble")
        chain(t_out, links, gain, "dribble")
        if gain != 0.0:
            press = defenders_on(t_out, pid, [DEF_KINDS["press"], DEF_KINDS["choke"]])
            for d in press:
                give(t_out, d, -0.5 * gain / len(press), "def_press")
        shot = None
        for ts, i in shots_by.get(pid, []):
            if t_in <= ts <= t_out + 3:
                shot = i
        nxt = spells[k + 1] if k + 1 < len(spells) else None
        if shot is not None:
            q = float(ev["shot"][shot][7])
            give(t_out, pid, q - v_out, "shot")
            chain(t_out, links, q - v_out, "shot")
            if shot in scored:
                luck = 1.0 - q
                for who, w, kind in zip([pid] + links[:2], GOAL_CHAIN, ("goal", "assist", "assist2")):
                    give(t_out, who, luck * w, kind)
            if shot in blocked:
                give(t_out, blocked[shot], q, "def_block")
            if shot in scored or shot in saved:
                gk = inv.get((2 - team) * half)          # the other side's slot 0
                if gk is not None:
                    give(t_out, gk, (q - 1.0) if shot in scored else q, "keeper")
        elif nxt is not None:
            q_pid, q_team, q_tin, q_vin, dead = nxt[0], nxt[1], nxt[2], nxt[4], nxt[6] == "dead"
            if q_team == team and not dead:
                dv = q_vin - v_out
                give(q_tin, pid, dv, "pass")
                give(q_tin, q_pid, dv, "receive")
                chain(q_tin, links, dv, "pass")
                if dv > 0:
                    resp = defenders_on(q_tin, q_pid, [DEF_KINDS["mark"], DEF_KINDS["cut"], DEF_KINDS["choke"]])
                    if resp:
                        for d in resp:
                            give(q_tin, d, -0.5 * dv / len(resp), "def_mark")
                    else:
                        d = nearest_opponent(q_tin, q_pid)
                        if d is not None:
                            give(q_tin, d, -0.25 * dv, "def_mark")
            elif q_team != team:
                dv = -q_vin - v_out
                give(q_tin, pid, LOSS_WEIGHT * dv, "loss")
                chain(q_tin, links, dv, "loss")
                if links and t_out - t_in <= QUICK_LOSS_TICKS and dv < 0:
                    give(q_tin, links[0], BAD_PASS * dv, "bad_pass")
                if not dead:
                    give(q_tin, q_pid, -dv, "win")
                    pressers = [d for d in defenders_on(t_out, pid, [DEF_KINDS["press"], DEF_KINDS["choke"],
                                                                      DEF_KINDS["cut"]]) if d != q_pid]
                    for d in pressers:
                        give(q_tin, d, -0.5 * dv / len(pressers), "def_press")
        links.insert(0, pid)
    return credits
