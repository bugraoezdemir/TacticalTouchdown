"""What the ball is worth, and what each player's actions are worth, in goals (2026-11-30, the training league, step 1).

The user: reward players by "known tokens of success" (goals, expected goals, assists, expected assists, through
balls by the opponents they beat, time in the final third; for defending the inverse, tackles, blocks, interventions),
with weights that adapt for all roles. Here every token is measured in one unit, goals:

THE VALUE OF THE BALL for the side that has it, V = the expected goals it creates in the next H ticks (10 s) minus
the expected goals the opponents create in them, by
    x  = metres from its own goal line along its attack (0 .. 105)   7 bands of 15 m
    y  = metres from the middle of the pitch across                  3 bands (0-10, 10-22, 22+)
    n  = outfield opponents goal-side of the ball                     6 bands (0-1, 2, 3, 4-5, 6-7, 8+)
measured from matches (a cell's mean pulled toward its (x, y) mean and that toward its x mean when it has few
events). Refitted as the minds change.

THE CREDIT of a player, for each spell he has the ball (from the tick he gains it to the tick the next player gains it):
    the value when it ends - the value when he gained it, where the end is
        a team-mate gains it                  V(team-mate's moment)               (his carry and his pass, through
                                                                                    balls included: fewer opponents
                                                                                    ahead = more value)
        an opponent gains it                  -V(opponent's moment)               (a loss costs him)
        he shoots                             the shot's expected goals
and a player who wins the ball from the opponents gets the swing: V(his moment) + the value the opponents would have
had there (an interception, tackle, block or keeper's catch). Events come from night/arena.play (job[5]).
"""
import json
import os

H = 300                     # ticks (10 s at 30 Hz)
X_EDGES = [15, 30, 45, 60, 75, 90]
Y_EDGES = [10, 22]
N_BANDS = [0, 0, 1, 2, 3, 3, 4, 4, 5]          # n -> band (8+ -> 5)
K = 30.0                    # shrinkage: events worth of the parent's mean


def _band(v, edges):
    for k, e in enumerate(edges):
        if v < e:
            return k
    return len(edges)


def cell(x, y, n):
    return _band(x, X_EDGES), _band(y, Y_EDGES), N_BANDS[min(int(n), 8)]


def targets(ev, sh):
    """Per gain event, the xG difference in the next H ticks for the side that gained it."""
    out = []
    for (t, pid, team, x, y, n, nl) in ev:
        v = 0.0
        for (ts, who, steam, xg) in sh:
            if t <= ts < t + H:
                v += xg if steam == team else -xg
        out.append(v)
    return out


def fit(samples):
    """samples: [(x, y, n, target)] -> table (nested lists [xb][yb][nb] of values; plus counts)."""
    nx, ny, nn = len(X_EDGES) + 1, len(Y_EDGES) + 1, 6
    s = [[[0.0] * nn for _ in range(ny)] for _ in range(nx)]
    c = [[[0] * nn for _ in range(ny)] for _ in range(nx)]
    sx, cx = [0.0] * nx, [0] * nx
    sxy = [[0.0] * ny for _ in range(nx)]
    cxy = [[0] * ny for _ in range(nx)]
    tot, ntot = 0.0, 0
    for x, y, n, v in samples:
        a, b, d = cell(x, y, n)
        s[a][b][d] += v
        c[a][b][d] += 1
        sxy[a][b] += v
        cxy[a][b] += 1
        sx[a] += v
        cx[a] += 1
        tot += v
        ntot += 1
    g = tot / max(ntot, 1)
    V = [[[0.0] * nn for _ in range(ny)] for _ in range(nx)]
    for a in range(nx):
        mx = (sx[a] + K * g) / (cx[a] + K)
        for b in range(ny):
            mxy = (sxy[a][b] + K * mx) / (cxy[a][b] + K)
            for d in range(nn):
                V[a][b][d] = (s[a][b][d] + K * mxy) / (c[a][b][d] + K)
    return {"V": V, "count": c, "n": ntot, "mean": g}


def value(table, x, y, n):
    a, b, d = cell(x, y, n)
    return table["V"][a][b][d]


RUN_PER_MAN = 0.15          # (extra) a receiver's share of the value a pass created, per opponent he got beyond ...
RUN_OPEN = 0.5              # ... and per unit of the open chance where he received it
RUN_MAX = 0.6               # his share at most
FORCE_SHARE = 0.4           # (extra) the share of a ball won that goes to the men who closed the one who lost it


FINAL_THIRD = 35.0          # (clear) metres from a side's own goal line
HALF = 52.5
CLEAR_FAR = 15.0            # a clearance takes the ball at least this far upfield, or out over the touchline
TOUCHLINE = 33.0            # |y| from the middle at a throw-in
CLEAR_PRESS_W = 0.03        # the danger a close opponent adds (goals): his full weight within 3 m, half within 6 m
CLEAR_STAY_TICKS = 90       # "stays there a few seconds"


def clearance(ev, extra, k, start):
    """The credit of the clearance ending spell k, or None when it was a lost ball (2026-12-02, the user: "Clearance of
    the ball from a danger zone is not lost ball. A successful clearance can even gain credit ... Clearance that takes
    the ball into opponent side and let it stay there a few seconds is high value. Clearance into corners or out of
    touchline in my own final third is zero value. Clearance out of touchline in my half but not in my final third can
    have some value. Also adds to the value is the scale of danger. When the ball is in my third and there are pressing
    opponents, the clearance value increases.").
    A clearance: the spell began in his own final third and the opponents got the ball at least CLEAR_FAR further
    upfield or at the touchline. Its danger D = how bad the ball was there (minus its value, when negative) + the
    pressure on him. Its worth: D where the ball reached the opponents' half and stayed there CLEAR_STAY_TICKS; half of D
    in their half when it came back sooner, or out over the touchline in his own half beyond his final third; a quarter
    of D picked up in his own half beyond his final third; nothing in his own final third (a corner, a throw-in there)."""
    t0, pid, team, x, y, n, nl = ev[k]
    if x >= FINAL_THIRD:
        return None
    t2, _, team2, x2, y2, _, _ = ev[k + 1]
    xo = 105.0 - x2                                  # where they got it, measured from his own goal line
    if xo - x < CLEAR_FAR and y2 < TOUCHLINE:
        return None                                  # lost near where he was: a lost ball, not a clearance
    press = (extra[k].get("press", 99.0) if extra is not None and k < len(extra) else 99.0)
    d = max(0.0, -start) + CLEAR_PRESS_W * (1.0 if press <= 3.0 else 0.5 if press <= 6.0 else 0.0)
    if xo < FINAL_THIRD:
        return 0.0
    if xo < HALF:
        return 0.5 * d if y2 >= TOUCHLINE else 0.25 * d
    # in their half: did it stay there? (every gain within CLEAR_STAY_TICKS after, seen from his side)
    for j in range(k + 2, len(ev)):
        tj, _, tmj, xj, _, _, _ = ev[j]
        if tj > t2 + CLEAR_STAY_TICKS:
            break
        ours = xj if tmj == team else 105.0 - xj
        if ours < HALF:
            return 0.5 * d
    return d


def spells(ev, sh, table, floor=None, extra=None, clear=False):
    """[(pid, kind, credit)] per spell, kind = pass | loss | shot | end; and [(pid, 'win', credit)] per ball won.
    floor (2026-12-01, Workplan 10.22; one number per gain event, or None): the value of the ball at a gain is never
    below it (the open chance of shooting from there), so a player handed an open shot who passes it back or loses it
    pays what the moment was worth, and the one who handed it to him earns it.
    extra (2026-12-02, Workplan 10.23, the user: "the more opponents a runner beats when he has received a through
    ball, the greater the credit. Players who manage to meet the ball deep in final third, or in a position that makes
    goal-facing opportunity should be rewarded even if no goals arise"; one dict per gain, or None): a pass that adds
    value shares it with its receiver, RUN_PER_MAN for every opponent he got beyond and RUN_OPEN x the open chance where
    he received it, at most RUN_MAX (the passer keeps the rest, so the pass is worth what it was); a ball won shares
    FORCE_SHARE with the men who closed the one who lost it."""
    out = []
    shots = sorted(sh)

    def at(k):
        """The value of the ball at gain event k for the side that gained it."""
        _, _, _, x, y, n, _ = ev[k]
        v = value(table, x, y, n)
        if floor is not None and k < len(floor) and floor[k] is not None:
            v = max(v, floor[k])
        return v

    for k, (t, pid, team, x, y, n, nl) in enumerate(ev):
        start = at(k)
        t_next = ev[k + 1][0] if k + 1 < len(ev) else None
        shot = next((s for s in shots if s[0] >= t and (t_next is None or s[0] < t_next) and s[2] == team), None)
        if shot is not None:
            out.append((pid, "shot", shot[3] - start))
            nxt = ev[k + 1] if k + 1 < len(ev) else None
            if nxt is not None and nxt[2] != team:
                out.append((nxt[1], "win", at(k + 1)))     # a save or block: no swing
            continue
        if t_next is None:
            continue
        _, pid2, team2, x2, y2, n2, nl2 = ev[k + 1]
        if pid2 == pid:
            continue
        x = extra[k + 1] if extra is not None and k + 1 < len(extra) else {}
        if team2 == team:
            g = at(k + 1) - start
            if g > 0.0 and "beaten" in x:
                op = floor[k + 1] if floor is not None and k + 1 < len(floor) and floor[k + 1] is not None else 0.0
                s = min(RUN_MAX, RUN_PER_MAN * max(x["beaten"], 0) + RUN_OPEN * op)
                out.append((pid, "pass", (1.0 - s) * g))
                out.append((pid2, "run", s * g))
            else:
                out.append((pid, "pass", g))
        else:
            mine = at(k + 1)
            theirs = value(table, 105.0 - x2, y2, nl2)          # the ball where it was lost, had they kept it
            if clear:
                c = clearance(ev, extra, k, start)
                if c is not None:
                    out.append((pid, "clear", c))               # a clearance is not a lost ball
                else:
                    out.append((pid, "loss", min(0.0, -mine - start)))     # a lost ball never earns
            else:
                out.append((pid, "loss", -mine - start))
            w = mine + theirs
            forcers = x.get("forcers") or []
            if forcers:
                out.append((pid2, "win", (1.0 - FORCE_SHARE) * w))
                for f in forcers:
                    out.append((f, "force", FORCE_SHARE * w / len(forcers)))
            else:
                out.append((pid2, "win", w))
    return out


def credit(ev, sh, table, floor=None, extra=None, clear=False):
    """Each player's credit in the match, in goals: {pid: value}. clear (2026-12-02): clearances by clearance(), and
    a lost ball never earns."""
    c = {}
    for pid, _, v in spells(ev, sh, table, floor, extra, clear):
        c[pid] = c.get(pid, 0.0) + v
    return c


def save(table, path):
    json.dump(table, open(path, "w"))


def load(path):
    return json.load(open(path))


def measure(workers, matches):
    """Engine against engine, full matches: fit the value of the ball and print what kinds of action are worth."""
    import sys
    import numpy as np
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0, os.getcwd())
    os.environ["FB_ARENA_RUST"] = "1"
    from app.ladder import arena as A
    jobs = [(185_000_000 + j, ("engine",), ("engine",), None, ("default", "default"), {"events": True})
            for j in range(matches)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(A.play, jobs, chunksize=1))
    samples = []
    for r in res:
        for e, v in zip(r["ev"], targets(r["ev"], r["sh"])):
            samples.append((e[3], e[4], e[5], v))
    table = fit(samples)
    here = os.path.dirname(os.path.abspath(__file__))
    save(table, os.path.join(here, "value_engine.json"))
    print(f"{matches} engine matches, {len(samples)} moments a side gained the ball; mean value {table['mean']:+.4f}")
    print("value of the ball (expected goals in the next 10 s, for minus against), middle band (y < 10 m):")
    print("x from own goal | 0-1 ahead | 2 | 3 | 4-5 | 6-7 | 8+")
    for a in range(len(X_EDGES) + 1):
        lo = 0 if a == 0 else X_EDGES[a - 1]
        print(f"{lo:3d}-{lo + 15:3d} m | " + " | ".join(f"{table['V'][a][0][d]:+.3f} ({table['count'][a][0][d]})"
                                                     for d in range(6)))
    kinds = {}
    for r in res:
        for pid, kind, v in spells(r["ev"], r["sh"], table):
            kinds.setdefault(kind, []).append(v)
        for (t, pid, team, x, y, n, nl), nxt in zip(r["ev"], r["ev"][1:]):
            if nxt[2] == team and nxt[1] != pid and n - nxt[5] >= 2:
                kinds.setdefault("pass beating 2+", []).append(value(table, nxt[3], nxt[4], nxt[5]) - value(table, x, y, n))
    print("what actions are worth (goals): kind | count a match | mean | total a match")
    for k, v in sorted(kinds.items()):
        print(f"  {k} | {len(v) / matches:.1f} | {np.mean(v):+.4f} | {np.sum(v) / matches:+.3f}")


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "measure":
        measure(int(sys.argv[2]), int(sys.argv[3]))
