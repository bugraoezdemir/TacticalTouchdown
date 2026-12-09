"""The user's Runway note, 2026-11-05: a low lofted through ball over the line,
slow enough to catch (candidates._clipped_runway, FB_CLIP_RUNWAY)."""
import numpy as np

from app.engine.ball_flight import step
from app.engine.constants import CLIP_PEAK_MAX_M, CLIP_PEAK_MIN_M, HEADER_HEIGHT
from app.engine.decisions import candidates as cd
from app.engine.factory import build_test_state


def _runner(state, speed_share=0.9):
    team = state.home_team
    mate = next(p for p in team.players if p.position != "GK")
    mate.pos = np.array([60.0, 30.0])
    mate.velocity = np.array([float(team.direction), 0.0]) * mate.speed * speed_share
    return mate


def test_a_clip_clears_a_head_lands_short_and_bounces_on_to_him():
    assert cd.CLIP_RUNWAY
    state = build_test_state()
    mate = _runner(state)
    # Clearing a head takes ~1.45 s in the air, so his run must be longer.
    origin = np.array([50.0, 30.0])
    lead = mate.pos + mate.velocity / np.linalg.norm(mate.velocity) * 15.0
    clip = cd._clipped_runway(origin, lead, mate)
    assert clip is not None
    vh, vz = clip
    way = (lead - origin) / np.linalg.norm(lead - origin)
    pos, vel, h, v = origin.copy(), way * vh, 0.0, vz
    peak, landed, at_lead = 0.0, None, None
    for n in range(1, 200):
        pos, vel, h, v = step(pos, vel, h, v, 0.0)
        peak = max(peak, h)
        if landed is None and h <= 0.0:
            landed = float(np.dot(pos - origin, way))
        if at_lead is None and np.dot(pos - lead, way) >= 0.0:
            at_lead = n
            break
    assert HEADER_HEIGHT < peak and CLIP_PEAK_MIN_M - 0.3 <= peak <= CLIP_PEAK_MAX_M + 0.2
    assert landed is not None and landed < np.linalg.norm(lead - origin) - 1.0
    t_run = cd._ticks_to(mate, lead)
    assert at_lead is not None and abs(at_lead - t_run) <= 8      # there about when he is
    assert vh * 30.0 <= 18.0 + 1e-6                                 # not a rocket


def test_a_long_ball_is_not_clipped_low():
    state = build_test_state()
    mate = _runner(state)
    lead = mate.pos + mate.velocity / np.linalg.norm(mate.velocity) * 15.0
    assert cd._clipped_runway(np.array([30.0, 30.0]), lead, mate) is None


def test_no_clip_for_a_run_too_short_to_fly_over():
    state = build_test_state()
    mate = _runner(state)
    origin = np.array([45.0, 30.0])
    lead = mate.pos + mate.velocity / np.linalg.norm(mate.velocity) * 1.0
    assert cd._clipped_runway(origin, lead, mate) is None
