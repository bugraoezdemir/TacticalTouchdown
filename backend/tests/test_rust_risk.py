"""The pass-risk races in Rust (2026-11-17, speed: interception.RUST_RISK) give what the Python races give, on real
match states: single routes (passes, shots with the keeper's dive, a ball not struck, the passer's reading, the
shooter's reading of the keeper) and lofted balls (both parts of the lane, the keeper's reach in his area).
Run in its own process: the engine's switches (FB_INERTIA, FB_GRIP, FB_RUST) are read at import."""
import os
import subprocess
import sys

import pytest

CHECK = r"""
import os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
from app.engine import headless, kinematics
from app.engine.models import TeamTactics
from app.engine.decisions import interception as I
if not I._rust_risk_on():
    print("SKIP"); sys.exit(0)
rng = np.random.default_rng(3)
diffs = []

def compare(state):
    for team in (state.home_team, state.away_team):
        opps = list(state.opponents_of(team.team_id))
        for _ in range(30):
            o = rng.uniform([5, 5], [100, 63]); t = rng.uniform([5, 5], [100, 63])
            speed = float(rng.uniform(0.3, 1.1)); delay = float(rng.choice([0.0, 0.0, 6.0]))
            struck = bool(rng.random() < 0.8); read = bool(rng.random() < 0.3); shot = bool(rng.random() < 0.3)
            shift = float(rng.normal()) if rng.random() < 0.2 else None
            excl = {opps[0].player_id} if rng.random() < 0.2 else set()
            kw = dict(exclude_ids=excl, is_shot=shot, delay_ticks=delay, struck=struck, read=read, keeper_shift=shift)
            I.RUST_RISK = True; a = I.route_survival(o, t, speed, 0.005, opps, **kw)
            I.RUST_RISK = False; b = I.route_survival(o, t, speed, 0.005, opps, **kw)
            diffs.append(abs(a - b))
            vh, vz = float(rng.uniform(0.4, 0.9)), float(rng.uniform(0.15, 0.45)); upto = float(rng.choice([1.0, 0.85]))
            I.RUST_RISK = True; a = I.lofted_survival(o, t, vh, vz, opps, exclude_ids=excl, upto=upto, delay_ticks=delay)
            I.RUST_RISK = False; b = I.lofted_survival(o, t, vh, vz, opps, exclude_ids=excl, upto=upto, delay_ticks=delay)
            diffs.append(abs(a - b))
    I.RUST_RISK = True

orig = headless.tick
def tick(state):
    orig(state)
    if state.tick % 150 == 0:
        compare(state)
headless.tick = tick
spec = headless.MatchSpec(match_id="rust-risk", seed=9, home_name="H", away_name="A", home_tactics=TeamTactics(),
                          away_tactics=TeamTactics(), matchday=1, home_id=1, away_id=2)
headless.simulate(spec, 1200, None, False)
print(len(diffs), max(diffs))
"""


def test_rust_races_equal_python_on_match_states():
    env = dict(os.environ, FB_INERTIA="1", FB_GRIP="1", FB_RUST="1")
    out = subprocess.run([sys.executable, "-c", CHECK], env=env, capture_output=True, text=True, timeout=900,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out.returncode == 0, out.stderr[-2000:]
    if out.stdout.strip() == "SKIP":
        pytest.skip("fb_core built without struck lanes")
    n, worst = out.stdout.split()
    assert int(n) > 500
    assert float(worst) < 1e-9
