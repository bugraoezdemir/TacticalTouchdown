"""Expected goals that see a shot's circumstances (fitted by scratch/shot_model.py on 3142 logged shots;
cross-validated log loss 0.509 against 0.535 for the calibrated position-only value), and the calibration of the
engine's position-only value (scratch/xg_calibration.json). Features from the shooter's frame one tick before the
shot: x from his own goal toward the goal he attacks, y across."""
import json
import math
import os

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
GOAL_X, POST_Y = 105.0, 3.66
T_X, T_Y, T_OPP, T_KEEP, T_CARR = 0, 1, 9, 10, 11


def _seg_dist(p, a, b):
    ab, ap = b - a, p - a
    t = np.clip((ap @ ab) / max(ab @ ab, 1e-9), 0.0, 1.0)
    return float(np.hypot(*(ap - t * ab)))


def _in_triangle(p, a, b, c):
    def s(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = s(p, a, b), s(p, b, c), s(p, c, a)
    return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))


def features(T, shot):
    """T: the shooter's snapshot (23, 22) one tick before; shot: (tick, team, x, y, h, goal_x, engine xg)."""
    ball = T[-1, :2].astype(float)
    goal = np.array([GOAL_X, 0.0])
    p1, p2 = np.array([GOAL_X, -POST_Y]), np.array([GOAL_X, POST_Y])
    dist = max(float(np.hypot(*(goal - ball))), 0.5)
    a1, a2 = math.atan2(p1[1] - ball[1], p1[0] - ball[0]), math.atan2(p2[1] - ball[1], p2[0] - ball[0])
    angle = abs(a2 - a1)
    opp = T[:-1][(T[:-1, T_OPP] > 0.5) & (T[:-1, T_KEEP] < 0.5)]
    keeper = T[:-1][(T[:-1, T_OPP] > 0.5) & (T[:-1, T_KEEP] > 0.5)]
    carrier = T[:-1][T[:-1, T_CARR] > 0.5]
    n_block = sum(_in_triangle(o[:2], ball, p1, p2) for o in opp)
    ahead = [o for o in opp if o[0] > ball[0] - 1.0]
    line_gap = min((_seg_dist(o[:2].astype(float), ball, goal) for o in ahead), default=20.0)
    if len(keeper):
        k = keeper[0, :2].astype(float)
        k_line, k_goal, k_ball = _seg_dist(k, ball, goal), float(np.hypot(*(k - goal))), float(np.hypot(*(k - ball)))
    else:
        k_line, k_goal, k_ball = 10.0, 10.0, dist
    press = min((float(np.hypot(*(o[:2] - ball))) for o in opp), default=20.0)
    xg = min(max(float(shot[6]), 1e-3), 1 - 1e-3)
    return np.array([math.log(dist), angle, float(shot[4]), math.log(xg / (1 - xg)), n_block, min(line_gap, 20.0),
                     min(k_line, 20.0), min(k_goal, 30.0), min(k_ball, 40.0), min(press, 20.0),
                     float(np.hypot(*T[-1, 2:4])), float(np.hypot(*carrier[0, 2:4])) if len(carrier) else 0.0])


class ShotModel:
    def __init__(self, path=os.path.join(DATA, "shot_model.json")):
        p = json.load(open(path))
        self.mu, self.sd, self.w = (np.array(p[k]) for k in ("mu", "sd", "w"))

    def predict(self, f):
        x = np.concatenate([[1.0], (np.asarray(f) - self.mu) / self.sd])
        return float(1.0 / (1.0 + math.exp(-float(x @ self.w))))


class Calibration:
    def __init__(self, path=os.path.join(DATA, "xg_calibration.json")):
        c = json.load(open(path))
        self.a, self.b = float(c["a"]), float(c["b"])

    def __call__(self, xg):
        p = min(max(float(xg), 1e-3), 1 - 1e-3)
        return 1.0 / (1.0 + math.exp(-(self.a + self.b * math.log(p / (1 - p)))))
