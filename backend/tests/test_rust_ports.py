"""The decision loops moved into fb_core (2026-11-17, speed; workplan 8.13) play exactly as the Python they replace:
a seeded stretch of play with every Rust port on and with every one off gives the same score, counts and the
ball's path tick by tick. And fb_core's py_hypot is Python's math.hypot bit for bit (the C library's hypot is
not: about one pair in six differs in the last bit)."""
import hashlib
import math
import os
import subprocess
import sys

import numpy as np
import pytest

OFF = dict(FB_RUST_RISK="0", FB_SUPPORT_RUST="0", FB_FIRST_REACH_RUST="0", FB_ZONAL_RUST="0", FB_RECEPTION_RUST="0",
           FB_POOL_RUST="0", FB_RUNWAY_RUST="0")

PLAY = r"""
import hashlib, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
from app.engine import headless, game_loop
from app.engine.models import TeamTactics
h = hashlib.sha1()
orig = game_loop.tick
def tick(state, *a, **k):
    r = orig(state, *a, **k)
    h.update(np.round(np.asarray(state.ball.pos, float), 9).tobytes())
    return r
game_loop.tick = tick
if getattr(headless, "tick", None) is orig:
    headless.tick = tick
spec = headless.MatchSpec(match_id="ports", seed=int(sys.argv[1]), home_name="H", away_name="A",
                          home_tactics=TeamTactics(), away_tactics=TeamTactics(), matchday=1, home_id=1, away_id=2)
r = headless.simulate(spec, int(sys.argv[2]), None, False)
s = r.stats
print(s.home.goals, s.away.goals, s.home.shots, s.away.shots, s.home.passes, s.away.passes, h.hexdigest())
"""


def _play(seed: int, ticks: int, extra: dict) -> str:
    env = dict(os.environ, FB_INERTIA="1", FB_GRIP="1", FB_RUST="1", **extra)
    out = subprocess.run([sys.executable, "-c", PLAY, str(seed), str(ticks)], env=env, capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), timeout=900)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip()


def _ports_built() -> bool:
    try:
        import fb_core
    except ImportError:
        return False
    return all(hasattr(fb_core.Reach, m) for m in ("support_spot", "first_reach", "first_in_pitch", "reception_race",
                                                   "value_space", "runway_leads")) \
        and hasattr(fb_core, "zonal_pairs") and hasattr(fb_core, "def_pool_core")


@pytest.mark.skipif(not _ports_built(), reason="fb_core without the ported loops")
@pytest.mark.parametrize("physics", ["0", "1"])
def test_ports_play_exactly_as_python(physics):
    on = _play(11, 1500, {"FB_TOUCH_PHYSICS": physics})
    off = _play(11, 1500, {"FB_TOUCH_PHYSICS": physics, **OFF})
    assert on == off


@pytest.mark.skipif(not _ports_built(), reason="fb_core without py_hypot")
def test_py_hypot_is_math_hypot():
    import fb_core
    rng = np.random.default_rng(1)
    for scale in (1.0, 1e-3, 1e-9, 1e-310):
        a = rng.uniform(-110, 110, 200_000) * scale
        b = rng.uniform(-70, 70, 200_000)
        got = fb_core.py_hypot_many(a, b)
        want = np.array([math.hypot(x, y) for x, y in zip(a.tolist(), b.tolist())])
        assert np.array_equal(got, want)
