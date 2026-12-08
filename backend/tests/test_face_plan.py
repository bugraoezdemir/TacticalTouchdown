"""The plan knows his facing (kinematics.FACE_PLAN): a turn costs time in every race."""
import math

import numpy as np
import pytest

from app.engine import kinematics as k
from app.engine.constants import FACE_RUN_SHARE

pytestmark = pytest.mark.skipif(not (k.FACE_PLAN and k.GRIP), reason="needs FB_INERTIA=1 FB_GRIP=1 with facing")
TOP = 7.0 / 30.0


def _real(q, speed, facing, reach=1.0):
    """Ticks the game's own movement takes to get within reach of q."""
    pos, vel, face = np.zeros(2), np.array([speed * TOP, 0.0]), np.array(facing, dtype=float)
    for n in range(1, 900):
        desired = k.pursuit_velocity(pos, vel, q, TOP, reach)
        look = desired if np.hypot(*desired) > FACE_RUN_SHARE * TOP else q - pos
        desired = k.facing_cap(desired, face, TOP)
        vel = k.step_velocity(vel, desired, TOP)
        pos = pos + vel
        face = k.turn_toward(face, look, k.turn_rate(float(np.hypot(*vel)), TOP))
        if np.hypot(*(q - pos)) <= reach:
            return n
    return 999


def test_standing_facing_away_costs_the_turn():
    q = np.array([-15.0, 0.0])
    ahead = float(k.reach_ticks(np.zeros(2), np.zeros(2), TOP, q, 1.0, facing=np.array([-1.0, 0.0])))
    away = float(k.reach_ticks(np.zeros(2), np.zeros(2), TOP, q, 1.0, facing=np.array([1.0, 0.0])))
    # next30: 8 rad/s standing, so a standing turn round costs ~4 ticks (was ~7)
    assert away > ahead + 2.0
    assert away == pytest.approx(_real(q, 0.0, (1.0, 0.0)), abs=1.5)


def test_facing_his_run_adds_nothing():
    q = np.array([10.0, 6.0])
    vel = np.array([0.8 * TOP, 0.0])
    plain = float(k.reach_ticks(np.zeros(2), vel, TOP, q, 1.0))
    assert float(k.reach_ticks(np.zeros(2), vel, TOP, q, 1.0, facing=np.array([1.0, 0.0]))) == pytest.approx(plain)


def test_backpedalling_he_must_turn_to_go_forward():
    """Moving at 0.4 of his top while facing back the way he came."""
    q = np.array([15.0, 0.0])
    vel = np.array([0.4 * TOP, 0.0])
    plain = float(k.reach_ticks(np.zeros(2), vel, TOP, q, 1.0))
    faced = float(k.reach_ticks(np.zeros(2), vel, TOP, q, 1.0, facing=np.array([-1.0, 0.0])))
    real = _real(q, 0.4, (-1.0, 0.0))
    assert abs(real - faced) < abs(real - plain)
    assert abs(real - faced) < 3.0


def test_rows_of_players_take_rows_of_facings():
    P = np.array([[0.0, 0.0], [0.0, 5.0]])
    F = np.array([[1.0, 0.0], [-1.0, 0.0]])
    q = np.array([[-12.0, 0.0], [-12.0, 5.0]])
    t = k.reach_ticks(P, np.zeros((2, 2)), np.array([TOP, TOP]), q, np.array([1.0, 1.0]), facing=F)
    assert t[0] > t[1] + 2.0      # the turn round (~4 ticks at 8 rad/s)


def test_the_table_knows_a_turn_at_speed():
    """At full pace, the plan within 1.5 ticks of the real run for any angle."""
    for deg in (45, 90, 135):
        q = 15.0 * np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
        pred = float(k.reach_ticks(np.zeros(2), np.array([TOP, 0.0]), TOP, q, 1.0, facing=np.array([1.0, 0.0])))
        assert _real(q, 1.0, (1.0, 0.0)) == pytest.approx(pred, abs=1.5)
