"""
On-ball decisions: enumerate every option, score each as P x V x C, take the best.

This replaces a priority cascade in which a shot scoring 0.35 beat a pass
scoring 0.99 because shots were simply tested first. Because P, V and C are all
bounded and mean the same thing for every action, the argmax is meaningful:
utility is an expected goal-probability contribution, comparable across kinds.
"""
from __future__ import annotations
from ..ball_physics import nominal_pass_speeds as _nps

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from .. import soft as _soft
from .. import hold as _hold

_HOLD_NOW = {"held": None, "pick": None}

from . import mind as _mind
from . import runs as _runs
from ..constants import (
    PASS_RANGE_EXPONENT,
    PASS_RANGE_PIVOT_M,
    ANGLE_GAIN_MAX,
    ANGLE_GAIN_NEED_BELOW,
    ANGLE_GAIN_WEIGHT,
    BALL_OVERRUN_DIST,
    MIN_PASS_DIST,
    PASS_UNVIABLE_PENALTY,
    GK_SAFE_PASS_FLOOR,
    GK_SAFETY_EXPONENT,
    PASS_VIABILITY_FLOOR,
    SHOT_DECISIVENESS,
    DRIBBLE_CONTEST_FLOOR,
    DRIBBLE_CONTEST_RADIUS,
    DRIBBLE_CONTEST_WEIGHT,
    DRIBBLE_LOOKAHEAD_FACTOR,
    DRIBBLE_ROOM_FLOOR,
    DRIBBLE_ROOM_RADIUS,
    DRIBBLE_CONTINUATION_DISCOUNT,
    OUT_OF_PLAY_FLOOR,
    PITCH_WIDTH,
    TOUCHLINE_MARGIN,
    RECEPTION_GRACE_TICKS,
    RECEPTION_TAU,
    RECEPTION_FROM_FRACTION,
    THROUGH_BEYOND_M,
    THROUGH_SHOT_FROM_M,
    RECEPTION_HORIZON_TICKS,
    PITCH_WIDTH,
    HOLD_CONTEST_RADIUS,
    HOLD_LOSS_PER_PRESSER,
    HOLD_PATIENCE_TICKS,
    HOLD_VALUE_DISCOUNT,
    PASS_CONTINUATION_DISCOUNT,
    BALL_FRICTION_COEFF,
    LOOKAHEAD_CLOSING,
    LOOKAHEAD_EXPAND,
    LOOKAHEAD_WEIGHT,
    OUTFIELD_CONTROL_RADIUS,
    SHOT_FRICTION_COEFF,
    SHOT_SPEED,
    PITCH_LENGTH,
    POSSESSION_LOSS_BASE,
    POSSESSION_LOSS_THREAT,
    SHIELD_AWARENESS,
    SHIELD_EDGE_MARGIN,
    SHIELD_SPEED_FRACTION,
)
from ..constants import CONTROL_HEIGHT, CROSS_FINISH_FACTOR, GK_REACH_HEIGHT, HEADER_HEIGHT
from ..constants import CROSS_FREE_FLOOR, CROSS_FREE_TAU
from ..constants import CROSSBAR_HEIGHT, GOAL_BOTTOM_Y, GOAL_TOP_Y, LOFT_ANGLE_ERROR_GAIN, LOFT_SHOT_VALUE
from ..constants import SHOT_CURL_ERROR_MAX, SHOT_ERROR_MAX_RAD, SHOT_LIFT_ERROR_MAX
from ..constants import DIRECT_RUN_M
from ..constants import PASS_SPEED_MAX as _GROUND_LANE_SPEED
from ..constants import WING_INNER_M, WING_OUTER_M, WING_TILT_GAIN
from ..constants import IDLE_FREE_TICKS, IDLE_GAIN_MAX, IDLE_MAX_TICKS, IDLE_MIN_GAP, IDLE_PACE_SHARE
from .. import kinematics
from .. import learning as _learning
from ..ball_flight import air_pace, air_ticks, bend_start, height_after, trajectory, turned, within_reach
from ..ball_physics import nominal_pass_speed, travel_ticks
from ..geometry import distance, normalize
from ..kinematics import reach_ticks
from ..models import GameState, Player
from . import pace as _pace
from . import adapt as _adapt
from .candidates import Candidate, build_candidates, pass_race_on
from .interception import (
    control_radius,
    lofted_shot_survival,
    lofted_survival,
    route_survival,
    route_survival_many,
)
from .interception import LANE_READ, shift_logit
from ..constants import RISK_TAU as _RISK_TAU_PASS
from .. import value_map as _vm
from . import judgement as _judgement
from ..constants import (READ_SHOT_AIR_A, READ_SHOT_AIR_B, READ_SHOT_GROUND_A, READ_SHOT_GROUND_B,
                         VALUE_GAMMA_DRIBBLE, VALUE_GAMMA_PASS, VALUE_LOSS_WEIGHT)
from ..constants import (READ_CROSS_A, READ_CROSS_B, READ_CROSS_VALUE, READ_DRIBBLE_A, READ_DRIBBLE_B,
                         READ_KEEPER_GROUND, READ_KEEPER_LOFTED)
from .tunables import (
    context_multiplier,
    crossing_bias,
    lofted_bias,
    risk_bias,
    tempo_bias,
    wing_attacks_bias,
    pass_range_bias,
    possession_bias,
    direct_bias,
    tactical_bias,
)
from .value import (
    clear_path_bonus,
    goalside_value,
    penetration_value,
    position_value,
    shot_value,
    threat,
)
from .zones import classify_zone


@dataclass(slots=True)
class OnBallAction:
    # "control": trying to trap a ball that arrived too fast (see control.py).
    action_type: Literal["shot", "pass", "dribble", "hold", "control"]
    velocity: np.ndarray                     # ball velocity to apply
    runway_signal_target: np.ndarray | None  # only set for runway passes
    signal_recipient_id: int | None          # teammate to signal
    signal_runners: tuple[int, ...] = ()     # everyone told to run onto it
    # The carrier's own step this tick, for a shielding hold. Holding is not
    # standing still: he turns away from the presser and keeps the ball alive.
    move: np.ndarray | None = None
    # Who a pass is FOR, to-feet passes included. Runway passes carry this as
    # signal_recipient_id; a to-feet pass used to carry nobody, so while it was
    # in flight nothing knew who was meant to take it.
    receiver_id: int | None = None
    touch: float | None = None   # a dribble's solved touch length
    # A fast ball taken on with one touch: its chance of coming off; APPLY
    # rolls it (game_loop). None for any other action.
    touch_p: float | None = None
    vz: float = 0.0              # upward launch speed of a lofted ball
    curl: float = 0.0            # how much a bent shot turns, rad/tick
    # Where a pass is played TO (his feet, or where his run takes him); the
    # receiver times his run to it.
    pass_point: np.ndarray | None = None
    is_cross: bool = False
    # A hold to turn: the way he turns his body toward, with the ball, to
    # play a pass or shot outside his kick cone (kinematics.FACING).
    face: np.ndarray | None = None
    # ...and the kick he turns for (aim_of), kept in APPLY as Player.turn_aim.
    aim: tuple | None = None
    # He saw the gap: his side commits (decisions.commit), set in APPLY.
    commit: bool = False
    # A through ball by a player who learns: (cell, engine P, engine V), so
    # the kick opens an attempt (learning.open_attempt).
    learn: tuple | None = None


def _pass_range_factor(dist: float, bias: float) -> float:
    """Preference multiplier for a pass of this length.

    Symmetric about PASS_RANGE_PIVOT_M and about bias 1.0: a ball at the pivot
    always scores exactly 1.0, and at bias 1.0 every length scores 1.0, so the
    middle of the slider really does express no preference. Longer balls scale
    with `bias` and shorter ones with its reciprocal -- log(ratio) changes sign
    at the pivot, which is what makes the pair reciprocal without a branch.

    Raising the slider therefore does not make the team pass MORE; it moves
    which lengths win the argmax. The exponent is fractional so this stays a
    tilt on P x V rather than an override of it.
    """
    # Neutral is the default and by far the commonest setting, and at exactly
    # 1.0 this returns 1.0 for every distance (1**x == 1). Short-circuiting it
    # skips a math.log per pass candidate per tick -- pure waste on a hot path,
    # since the result is provably the identity. Pinned by
    # test_neutral_setting_has_no_preference_at_any_distance.
    if bias == 1.0 or dist <= 1e-9 or bias <= 0.0:
        return 1.0
    return float(bias ** (PASS_RANGE_EXPONENT * math.log(dist / PASS_RANGE_PIVOT_M)))


def direct_factor(run: float, direct: float) -> float:
    """Preference multiplier for a pass the receiver must run `run` metres to:
    Direct ** (1 - 2 x min(1, run / DIRECT_RUN_M)). Above 1.0 a ball to his feet
    gains and one he must chase loses by the reciprocal; 1.0 at 10 m, and for
    every pass at Direct 1.0."""
    if direct == 1.0 or direct <= 0.0:
        return 1.0
    return float(direct ** (1.0 - 2.0 * min(1.0, run / DIRECT_RUN_M)))


def _receiver_run(cand: Candidate, player: Player, state: GameState) -> float:
    """How far the man it is for must go to the ball's target, from where he is
    now; the nearest teammate's distance when it is for nobody in particular."""
    if cand.recipient_id is not None:
        return distance(state.get_player(cand.recipient_id).pos, cand.target)
    return min((distance(m.pos, cand.target) for m in state.teammates_of(player.player_id)),
               default=0.0)


def score_candidate(cand: Candidate, player: Player, state: GameState) -> Candidate:
    """Fill in p / v / context / utility for one option."""
    team = state.get_team(player.team_id)
    attacking_goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
    opponents = state.opponents_of(player.team_id)

    if cand.kind == "hold":
        # Holding keeps what you already have, discounted for making no
        # progress. P is not 1.0: standing still with the ball invites pressure,
        # and the closer the nearest opponent the likelier you are dispossessed.
        # Without this, holding is a risk-free option that beats every pass with
        # P < 1, and carriers freeze whenever the pitch is congested.
        #
        # P was `nearest / 8 m` -- a guess, never measured, and badly wrong: it
        # scored shielding at 0.19 with a man 1.5 m away, so a pressed carrier
        # NEVER held (0% of pressured actions) and was pushed into forced
        # passes. Measured by forcing carriers to hold for 0.5 s at random under
        # pressure: the ball was still ours 1.5 s later 80% of the time, at
        # <1.5 m and at 1.5-3 m alike -- better than the passes (70%) and
        # dribbles (61%) they chose instead.
        #
        # So model what actually decides it: dispossession is a strength
        # contest, and holding is lost to the combined strength of opponents
        # close enough to join it. One presser of equal strength -> 0.80.
        contest = sum(
            o.strength / max(player.strength, 1e-9)
            for o in opponents
            if distance(player.pos, o.pos) <= HOLD_CONTEST_RADIUS
        )
        cand.p = 1.0 / (1.0 + HOLD_LOSS_PER_PRESSER * contest)
        # ...for a SHORT wait. Shielding erodes the longer it goes on: forced
        # 0.5 s holds kept the ball 80% of the time, sustained holding only
        # 69%, and with no decay a carrier whose options were all mediocre
        # could stand on the ball indefinitely.
        cand.p *= math.exp(-player.hold_ticks / HOLD_PATIENCE_TICKS)
        cand.v = position_value(player.pos, attacking_goal_x) * HOLD_VALUE_DISCOUNT
        if _vm.on(player.team_id):
            cand.v = _vm.map_value(player.pos, attacking_goal_x) * HOLD_VALUE_DISCOUNT
    elif _race_pass(cand, state, player.team_id):
        # The new pass decision (GameState.pass_race): no lane -- the one race below is the whole contest.
        cand.p = 1.0
    elif cand.is_cross:
        # A cross is contested where it arrives, receiver against defenders,
        # and that is the reception race's job. The lane counted the same
        # defenders again with nobody contesting them and scored every cross
        # P = 0, so it covers only the flight before the arrival.
        end = player.pos + (cand.target - player.pos) * RECEPTION_FROM_FRACTION
        if cand.vz > 0.0:
            cand.p = lofted_survival(player.pos, cand.target, cand.speed, cand.vz, opponents,
                                     upto=RECEPTION_FROM_FRACTION, delay_ticks=cand.turn)
        else:
            cand.p = route_survival(player.pos, end, cand.speed, cand.friction, opponents,
                                    delay_ticks=cand.turn)
    elif cand.kind == "shot" and cand.vz > 0.0:
        cand.p = lofted_shot_survival(player.pos, cand.target, cand.speed, cand.vz, opponents, cand.curl,
                                      delay_ticks=cand.turn,
                                      keeper_shift=READ_KEEPER_LOFTED if LANE_READ else None)
    elif cand.vz > 0.0:
        # Lofted: only cut out where it is low enough (see lofted_survival).
        # A through ball's too, drop and all: stopped where the race starts
        # (_lane_end) its drop was never counted, it scored as if nobody could
        # meet it, and 82-88% of through balls from midfield went in the air.
        cand.p = lofted_survival(player.pos, cand.target, cand.speed, cand.vz, opponents,
                                 delay_ticks=cand.turn)
    elif cand.lane is not None:
        cand.p = cand.lane              # worked out with the others (_batch_lanes)
    else:
        cand.p = route_survival(
            player.pos, _lane_end(cand, player, state), cand.speed, cand.friction, opponents,
            is_shot=cand.kind == "shot",
            # A dribble touch stays at his feet, where a presser can tackle;
            # only a struck ball gets past the man beside him.
            struck=cand.kind != "dribble",
            delay_ticks=cand.turn,
            read=_reads(cand),
            # His reading of the keeper (READ_KEEPER_GROUND).
            keeper_shift=READ_KEEPER_GROUND if (LANE_READ and cand.kind == "shot") else None,
        )
    if cand.kind != "hold":
        if cand.kind == "pass":
            # A pass succeeds only if a TEAMMATE ends up with it. Surviving the
            # flight is necessary but not sufficient: the ball also has to be
            # won at the far end. Scoring only the flight is why balls were
            # played into space nobody claimed.
            reception = (cand.reception if cand.reception is not None
                         else _pass_race(cand, player, state, opponents)["p"] if _race_pass(cand, state, player.team_id)
                         else _reception_probability(cand, player, state, opponents))
            if LANE_READ and cand.is_cross and cand.vz > 0.0:
                # His reading of a lofted cross (READ_CROSS_*): the target's
                # first touch, from the race where it lands -- the whole P;
                # the flight told nothing more, and the first-time strike is
                # its V's (_cross_strike).
                cand.p = shift_logit(reception, READ_CROSS_A, READ_CROSS_B)
            else:
                cand.p *= reception
                # ...and he has to be able to control it at the pace it arrives.
                # This is the passer weighting the ball: faster always survives
                # the lane better, so without it every pass drifted to its
                # hardest option and receivers took 24 m/s balls like gentle ones.
                cand.p *= _receivable_pace(cand, player, state)
        if cand.kind == "dribble":
            # route_survival over a 3 m touch barely notices anyone, so count
            # the opponents who could realistically contest the carry.
            cand.p *= _dribble_contest(cand, player, opponents)
            if cand.race is not None:
                # A paced dribble: the touch is loose until he reaches it, and
                # a longer, faster one is exposed for longer (pace.py).
                cand.p *= cand.race
        if cand.kind in ("pass", "dribble") and not _race_pass(cand, state, player.team_id):
            # A ball that runs out of play is lost as surely as an intercepted
            # one. Nothing modelled the touchline, so passes were aimed at
            # targets on or near the line and simply rolled out -- the largest
            # single source of throw-ins. (The new pass decision's race has the
            # line in it already.)
            cand.p *= _in_play_probability(cand, player)
        if cand.kind == "pass" and not cand.is_cross:
            # How much later than the ball he expects a defender to react (mind: pass_react, 0 = the engine's):
            # the race margin of the lane shifted by that many ticks (RISK_TAU a unit of the chance's logit).
            _react = _mind.of(team, player).PASS_REACT_TICKS
            if _react != 0.0:
                cand.p = shift_logit(cand.p, _react / _RISK_TAU_PASS, 1.0)
        if cand.kind == "pass" and cand.is_runway and not cand.is_cross:
            # How much he trusts a through ball to reach the runner (mind:
            # through_trust): a shift of his chance, 0 = the engine's.
            _shift = _mind.of(team, player).THROUGH_READ_SHIFT
            if _shift != 0.0 and _through_ball(cand, player, state):
                cand.p = shift_logit(cand.p, _shift, 1.0)
            # ...and a lofted one in particular (mind: loft_trust).
            _loft = _mind.of(team, player).THROUGH_LOFT_READ_SHIFT
            if _loft != 0.0 and cand.vz > 0.0 and _through_ball(cand, player, state):
                cand.p = shift_logit(cand.p, _loft, 1.0)
        if cand.kind == "dribble" and LANE_READ:
            # His reading of the carry (READ_DRIBBLE_*): kept far more often
            # than the parts above say.
            cand.p = shift_logit(cand.p, READ_DRIBBLE_A, READ_DRIBBLE_B)
        if cand.kind == "shot":
            # A shot's value is terminal: it either scores or it does not.
            # Everything else is discounted as a continuation, and dribbles can
            # additionally earn a clear-path bonus of up to 1.9x. Without a
            # matching term a shot loses to a carry even at 15 m with P=0.67 --
            # measured on eight declined chances in a single match.
            cand.v = shot_value(player.pos, attacking_goal_x) * _mind.of(team, player).SHOT_DECISIVENESS
            _gr = bool(getattr(state, "aerial", False))      # the graded touch: control.strike_floor
            if cand.vz > 0.0:
                cand.v = _on_frame(cand, player, _gr) * LOFT_SHOT_VALUE * _mind.of(team, player).SHOT_DECISIVENESS
            else:
                from .candidates import SHOT_AIM
                if SHOT_AIM:
                    # ...and along the ground he can miss too (_on_target).
                    cand.p *= _on_target(cand, player, _gr)
            if _vm.on(player.team_id):
                # On the map's scale a shot is worth a goal and P is his chance
                # of it, read (READ_SHOT_*); in the air the frame is in P.
                if cand.vz > 0.0:
                    cand.p = shift_logit(cand.p * _on_frame(cand, player, _gr), READ_SHOT_AIR_A, READ_SHOT_AIR_B)
                else:
                    cand.p = shift_logit(cand.p, READ_SHOT_GROUND_A, READ_SHOT_GROUND_B)
                cand.v = 1.0
        elif cand.is_cross:
            # A cross is worth the first-time finish it sets up: the shot from
            # the spot, through the defenders there. The pass multipliers
            # (defenders beaten, goal-side) stacked to V 1.4 on a ball into
            # the box -- more than a goal -- because a cross beats everyone
            # by definition.
            goal = np.array([attacking_goal_x, PITCH_WIDTH / 2.0])
            from .candidates import CROSS_REASONING
            if kinematics.GRIP and CROSS_REASONING:
                # Under grip: worth what a ball to that spot is worth, as for
                # any pass, times how free the man on the end of it is. Valued
                # as a shot from the spot through every defender in front
                # (the keeper included), a cross scored ~0.02-0.06 in a normal
                # box, so it only ever won when everything else was blocked --
                # crosses came as a last resort, into crowds, and never to the
                # free man at the far post.
                cand.v = (position_value(cand.target, attacking_goal_x)
                          * _mind.of(team, player).PASS_CONTINUATION_DISCOUNT
                          * _finisher_freedom(cand, state, opponents)
                          * _cross_strike(cand, player, state, goal))
                if _vm.on(player.team_id):
                    # The map at the spot: what the ball there is worth, x how
                    # cleanly he can strike it first time.
                    cand.v = (_vm.map_value(cand.target, attacking_goal_x)
                              * _cross_strike(cand, player, state, goal))
                elif LANE_READ and cand.vz > 0.0:
                    # What it is worth once the target has it (READ_CROSS_VALUE).
                    cand.v *= READ_CROSS_VALUE
            else:
                cand.v = (shot_value(cand.target, attacking_goal_x) * _mind.of(team, player).SHOT_DECISIVENESS
                          * CROSS_FINISH_FACTOR
                          * route_survival(cand.target, goal, SHOT_SPEED, SHOT_FRICTION_COEFF,
                                           opponents, is_shot=True))
            cand.v *= _cross_taste(cand, player, team)
        else:
            # Value of the ball ending up where it lands. Because position_value
            # already contains shot_value, a ball into the box is worth more than
            # a square one without any separate "leads to a shot" term.
            #
            # Passes AND dribbles are both continuations, so both are discounted:
            # applying it to passes alone made dribbling win almost every
            # decision, since a 3 m touch is nearly certain to succeed while a
            # 20 m pass must survive the defence.
            if _vm.on(player.team_id):
                _map_v(cand, player, state, opponents, attacking_goal_x)
            elif _race_pass(cand, state, player.team_id):
                # The new pass decision (GameState.pass_race): worth where and when he has it.
                cand.v = _worth_at_reception(cand, player, state, opponents, attacking_goal_x)
            else:
                cand.v = position_value(cand.target, attacking_goal_x)
                if (getattr(state, "one_pass", False) and cand.kind == "pass" and cand.recipient_id is not None
                        and not cand.is_clearance):
                    # One pass formula (GameState.one_pass; the user, 2026-12-03: a through ball is "a highly
                    # valuable pass without naming it through ball"): the ball where it lands is worth the better of
                    # its place and the chance its receiver has from there (_through_chance: his race on to goal
                    # and the shot). A ball that puts him in alone is the most valuable pass; no class of its own,
                    # and penetration and goal-side below count for every pass alike.
                    cand.v = max(cand.v, _through_chance(cand, state, opponents, attacking_goal_x))
                cand.v *= _mind.of(team, player).PASS_CONTINUATION_DISCOUNT
                # A move is worth more than its destination when it takes defenders
                # out of the game. Without this a ball played in behind scored the
                # same as a square ball to the same square metre, so nobody ever
                # tried to break the line.
                cand.v *= penetration_value(
                    player.pos, cand.target, opponents, attacking_goal_x
                )
                # Does this move leave MORE or FEWER opponents between the ball and
                # the goal? A ball into a good-looking pocket is worth much less if
                # it puts three defenders back in front of it, and a carry that
                # takes defenders out of the picture is worth more than the ground
                # it gains.
                cand.v *= goalside_value(
                    player.pos, cand.target, opponents, attacking_goal_x
                )
                if cand.kind == "dribble":
                    # Carrying to open a passing angle is a real reason to dribble,
                    # and it was invisible: a dribble was scored only on where the
                    # ball lands, never on the lanes it unlocks. A 3 m step
                    # sideways can lift the best available pass from 0.5 to 0.97.
                    cand.v *= _angle_gain(cand, player, state, opponents)
                    # A clear run at goal is worth carrying. With nobody in front,
                    # passing usually hands the ball to a teammate with more
                    # defenders ahead of them -- so the carry keeps its value and
                    # the player runs until he is close enough to shoot.
                    cand.v *= _clear_path(player, opponents, attacking_goal_x)
                    # Where you dribble INTO matters more than the 3 m of ground
                    # you gain. route_survival over such a short hop is high in
                    # almost every direction, so without this the direction was
                    # chosen purely on the destination's static value and players
                    # carried the ball straight into crowds.
                    cand.v *= _dribble_room(cand, player, opponents)
                    # A dribble also leaves the ball loose at your feet with the
                    # defence closing, so it is worth less than the same position
                    # reached by a pass that is already complete.
                    cand.v *= _mind.of(team, player).DRIBBLE_CONTINUATION_DISCOUNT
                    if cand.late > 0.0:
                        # The time he needs to get to his own touch beyond its
                        # cadence (candidates._touch_late), discounted like
                        # waiting on the ball (pace.wait_gain): the same rate.
                        from ..constants import PACE_WAIT_TICKS as _wait_ticks
                        cand.v *= ((_mind.of(team, player).PACE_WAIT_DISCOUNT ** tempo_bias(player, team))
                                   ** (cand.late / _wait_ticks * _mind.of(team, player).TOUCH_LATE_WEIGHT))
                    if _pace.READY and cand.pace is not None:
                        # What this pace leaves him ready to do next (pace.READY).
                        cand.v *= _pace.readiness_gain(cand, player, state, opponents)
                    elif cand.pace == "walk":
                        # Walking it keeps the ball while the runs develop: raised
                        # by what the best pass a second from now is worth over
                        # the ball where he stands (pace.wait_gain). A factor, not
                        # a floor: a floor gave every walk direction the same V,
                        # and he turned back and forth on the spot.
                        cand.v *= _pace.wait_gain(player, state, opponents)
                elif THROUGH_CHANCE and not getattr(state, "one_pass", False) and _through_ball(cand, player, state):
                    cand.learn_through = True
                    _as_a_pass = cand.v       # its worth as any pass: the position x the defenders it beats
                    # A through ball is worth the chance it makes, not the men it
                    # beats: penetration scored every ball beyond the line alike,
                    # wide or central, 25 m out or 12, and through balls were
                    # played where they led to nothing.
                    cand.v = _mind.of(team, player).PASS_CONTINUATION_DISCOUNT * max(
                        position_value(cand.target, attacking_goal_x),
                        _through_chance(cand, state, opponents, attacking_goal_x),
                    )
                    # What a through ball is worth to him against any other
                    # pass, and in the air or clipped against on the ground
                    # (mind: through_worth, through_loft, through_clip).
                    _m = _mind.of(team, player)
                    if _m.THROUGH_BEHIND_SHARE > 0.0:
                        # ...and for being behind the defenders it beats (mind: through_behind, 0 in the engine).
                        cand.v = max(cand.v, _m.THROUGH_BEHIND_SHARE * _as_a_pass)
                    cand.v *= _m.THROUGH_WORTH * (_m.THROUGH_CLIP_TASTE if cand.clip
                                                  else _m.THROUGH_LOFT_TASTE if cand.vz > 0.0 else 1.0)

    if cand.kind == "pass" and cand.is_runway and not cand.is_cross and not cand.is_clearance:
        # A ball into a run that lands on crossing ground is worth the cross it sets up (mind: through_cross,
        # 0 in the engine): the target need not face the goal.
        _cw = _mind.of(team, player).THROUGH_CROSS_WORTH
        if _cw > 0.0:
            _setup = _cross_setup(cand, player, state, opponents, attacking_goal_x)
            if _setup > 0.0:
                cand.v = max(cand.v, _mind.of(team, player).PASS_CONTINUATION_DISCOUNT * _cw * _setup)

    if _vm.on(player.team_id) and _vm.NET_MODE:
        _net_values(cand, player, state, opponents, attacking_goal_x)

    if cand.kind == "pass" and cand.p < _mind.of(team, player).PASS_VIABILITY_FLOOR:
        # NOTE: an absolute floor. Weighted passes are slower and so score
        # lower across the board, which is why this is a gentle ramp rather
        # than a cliff -- the aim is to stop genuine giveaways, not to make the
        # carrier hold the ball whenever nothing is perfect.
        # Below this the ball is a giveaway, and it was still being played
        # because every alternative scored lower -- the argmax had no notion
        # that some options simply should not be on the table.
        #
        # Scaled by how far below the floor it sits, so a marginal ball is
        # nudged while a hopeless one is crushed. Suppress rather than veto: a
        # desperate clearance out of defence must stay reachable.
        shortfall = 1.0 - cand.p / _mind.of(team, player).PASS_VIABILITY_FLOOR
        cand.p *= 1.0 - (1.0 - PASS_UNVIABLE_PENALTY) * shortfall

    zone = classify_zone(player.pos, attacking_goal_x)
    cand.context = context_multiplier(zone, player.position, player.tactical, cand.kind)
    cand.context *= tactical_bias(player, team, cand.kind)
    if cand.kind == "pass" and not cand.is_clearance:
        # Air or ground: the same reciprocal trade, for crosses as for passes.
        lofted = lofted_bias(player, team)
        if LOFTED_BLOCKED:
            # Only a ball in the air, and only as far as the ground route to
            # the same spot is blocked: Lofted ^ blocked. A safe ground pass
            # is never traded for one in the air, whatever the slider.
            tilt = (lofted ** (LOFTED_BLOCKED_GAIN * (1.0 - _ground_lane(cand, player, state)))
                    if cand.vz > 0.0 and lofted != 1.0 else 1.0)
        else:
            tilt = lofted if cand.vz > 0.0 else 1.0 / lofted
        cand.context *= tilt
        cand.flavour = tilt
    if cand.pace is not None:
        # Tempo: the faster paces against the walk, as Pass range trades length.
        cand.context *= _pace.tempo_factor(cand.pace_share, tempo_bias(player, team))
    if cand.kind == "pass" and not cand.is_clearance:
        # Tempo: how fast the ball goes forward -- a forward ball against a
        # square or back one, the same reciprocal trade (pace.progress_factor).
        cand.context *= _pace.progress_factor(
            (float(cand.target[0]) - float(player.pos[0])) * team.direction,
            tempo_bias(player, team),
        )
    if cand.is_cross:
        # Whether to cross at all. Runway and range are left out: a cross
        # goes to a box role by definition, whatever its length.
        cand.context *= crossing_bias(player, team)
    elif cand.kind == "pass":
        # Direct pass: by how far the receiver must run to it (direct_factor).
        tilt = direct_factor(_receiver_run(cand, player, state), direct_bias(player, team))
        cand.context *= tilt
        cand.flavour *= tilt
        # Wing attacks: a pass to the flank against the rest (_wing_tilt).
        tilt = _wing_tilt(cand.target, wing_attacks_bias(player, team))
        cand.context *= tilt
        cand.flavour *= tilt
        # Pass RANGE, the same trade applied to distance rather than flavour:
        # a ball longer than the pivot scales up as the slider rises and a
        # shorter one scales down by the reciprocal, so the team passes just as
        # often -- it simply prefers a different length. At exactly 1.0 both
        # factors are 1.0 and the slider expresses no preference at all.
        tilt = _pass_range_factor(
            float(np.linalg.norm(cand.target - player.pos)),
            pass_range_bias(player, team),
        )
        cand.context *= tilt
        cand.flavour *= tilt
    if TURN_COMMIT and player.turn_aim is not None and _is_aim(cand, player, state):
        # The kick he is turning for: kept unless something is clearly better.
        # Not a flavour: it holds in the two-step choice's final stage too.
        cand.context *= TURN_COMMIT_STICK
    if (_runs.RUNNER_CALLS and cand.kind == "pass" and cand.recipient_id is not None
            and _runs.calling_spot(state.get_player(cand.recipient_id), state) is not None):
        # He is calling for it (decisions/runs.py): a nudge, not an order -- the
        # pass still has to win on P x V x C, or attacks turn into forced balls.
        # Not a flavour: it holds in the two-step choice's final stage too.
        from ..constants import CALL_PASS_BONUS
        cand.context *= _mind.of(team, player).CALL_PASS_BONUS
    if DRIBBLE_STICK and cand.kind == "dribble" and _doubles_back(cand, player, state):
        # The user's note (2026-11-05): carriers spin round on the ball. Going
        # back the way he came is kept for when it is clearly better.
        cand.context /= DRIBBLE_STICK_FACTOR
    if getattr(player, "profile", None) is not None:
        _learning.note(cand, player, state)
        if cand.learn_cell is None and _learning.is_proper_through(cand, player, state):
            # A through ball as football means it (learning.is_proper_through).
            cand.learn_cell = _learning.through_cell(player, cand.target, state)
    if cand.learn_cell is not None:
        # What he has learned about balls into space here (learning.adjust).
        _learning.adjust(cand, player, "through_ball_judgement", state.training)
    if _adapt.ACTIVE and cand.kind in ("pass", "shot", "dribble"):
        # Adapting in the game (decisions/adapt.py): what this choice has led
        # to for him in this situation, against his other choices there.
        cand.context *= _adapt.factor(cand, player, state)
    _set_utility(cand, player, team)
    return cand


# The user, 2026-11-05: "players rotate around a bit too much. They do once,
# then find an open pass or cross or shot but instead of executing it, they
# rotate again." A kick outside his cone is a hold to turn, and the choice was
# taken afresh every tick with nothing for the kick he was turning to: 24% of
# turns ended without it (8 random halves). On: the option he turned for (same
# kind, receiver, air or ground, target within TURN_AIM_M) has its C x
# TURN_COMMIT_STICK until he plays it or drops it.
TURN_COMMIT = __import__("os").environ.get("FB_TURN_COMMIT", "1") != "0"
TURN_COMMIT_STICK = float(__import__("os").environ.get("FB_TURN_COMMIT_STICK", "1.5"))
TURN_AIM_M = 4.0        # a pass's spot moves with his run
TURN_AIM_SHOT_M = 1.0   # a shot's aims are fixed points


def aim_of(cand: Candidate) -> tuple:
    """What a kick is, to find it again next tick (Player.turn_aim)."""
    return (cand.kind, cand.recipient_id, cand.target.copy(), cand.vz > 0.0, cand.is_cross)


def _is_aim(cand: Candidate, player: Player, state: GameState) -> bool:
    kind, recipient, target, lofted, cross, tick = player.turn_aim
    if state.tick - tick > 2 or cand.kind != kind or cand.recipient_id != recipient:
        return False
    if (cand.vz > 0.0) != lofted or cand.is_cross != cross:
        return False
    return distance(cand.target, target) <= (TURN_AIM_SHOT_M if kind == "shot" else TURN_AIM_M)


# The user, 2026-11-05: "sometimes players are absurdly late to shoot when they
# have a great angle, distance and no blockers." The clear-path bonus (up to
# x1.9 on a carry) is there so he "runs until he is close enough to shoot", but
# it never stopped: within 20 m with an open view, a sprint scored V 1.31
# against the shot's 0.96. On: the bonus fades out as the shot from where he
# stands gets good, gone at shot_value CLEAR_PATH_FADE_SV (~11 m, central).
# Dribble stick (FB_DRIBBLE_STICK): a dribble more than DRIBBLE_BACK_RAD off
# the way his last dribble went, decided at most DRIBBLE_STICK_TICKS ago,
# has its C divided by DRIBBLE_STICK_FACTOR. Without facing a reversal costs
# the plan nothing, so near-equal options flipped touch to touch and he spun
# round on the ball (the turn commit above only acts on a turn for a kick).
DRIBBLE_STICK = __import__("os").environ.get("FB_DRIBBLE_STICK", "1") != "0"
DRIBBLE_STICK_FACTOR = float(__import__("os").environ.get("FB_DRIBBLE_STICK_FACTOR", "1.5"))
DRIBBLE_BACK_RAD = float(np.radians(90.0))
DRIBBLE_STICK_TICKS = 45


def _doubles_back(cand: Candidate, player: Player, state: GameState) -> bool:
    """Does this dribble go more than DRIBBLE_BACK_RAD off his last one?"""
    if player.dribble_heading is None:
        return False
    heading, tick = player.dribble_heading
    if state.tick - tick > DRIBBLE_STICK_TICKS:
        return False
    way = cand.target - player.pos
    n = float(np.hypot(way[0], way[1]))
    if n < 1e-9:
        return False
    # (a hair below the cosine: a dribble square across, at exactly 90 deg, is not back)
    return float(np.dot(way / n, heading)) < float(np.cos(DRIBBLE_BACK_RAD)) - 1e-9


CLEAR_PATH_FADE = __import__("os").environ.get("FB_CLEAR_PATH_FADE", "1") != "0"
CLEAR_PATH_FADE_SV = float(__import__("os").environ.get("FB_CLEAR_PATH_FADE_SV", "0.6"))


def _clear_path(player: Player, opponents, attacking_goal_x: float) -> float:
    bonus = clear_path_bonus(player.pos, opponents, attacking_goal_x)
    if not CLEAR_PATH_FADE or bonus == 1.0:
        return bonus
    left = max(0.0, 1.0 - shot_value(player.pos, attacking_goal_x) / CLEAR_PATH_FADE_SV)
    return 1.0 + (bonus - 1.0) * left


def _wing_tilt(target: np.ndarray, wing: float) -> float:
    """The Wing attacks factor for a pass to `target`: wing ** (WING_TILT_GAIN
    x how far out on the flank it is, 0 in the middle to 1 from WING_OUTER_M).
    1.0 at neutral and for any ball to the middle."""
    if wing == 1.0:
        return 1.0
    out = abs(float(target[1]) - PITCH_WIDTH / 2.0)
    flank = min(1.0, max(0.0, (out - WING_INNER_M) / (WING_OUTER_M - WING_INNER_M)))
    return float(wing ** (WING_TILT_GAIN * flank)) if flank > 0.0 else 1.0


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _strike_sigma(player: Player, kick: np.ndarray | None = None, graded: bool = False) -> float:
    """The angle error game_loop puts on his strike along `kick`, as a
    standard deviation: SHOT_ERROR_MAX_RAD by his skill, more off a fast ball
    by where it comes from (control.strike_error_factor); under the graded
    touch at least control.strike_floor."""
    from .control import strike_error_factor, strike_floor

    sigma = SHOT_ERROR_MAX_RAD * (1.0 - min(1.0, max(0.0, player.shooting / 100.0)))
    sigma = sigma * strike_error_factor(player, kick)
    if graded:
        sigma = max(sigma, strike_floor(player, kick, True))
    return sigma


def _inside_posts(origin: np.ndarray, target: np.ndarray, sigma: float) -> float:
    """P(a ball struck from `origin` at `target` with this angle error passes
    between the posts): the error against the angle each post stands off the
    aim. An angle, so the same error misses by more metres from further out."""
    if sigma <= 0.0:
        return 1.0
    aim = target - origin
    bearing = math.atan2(aim[1], aim[0])
    off = []
    for post in (GOAL_TOP_Y, GOAL_BOTTOM_Y):
        angle = math.atan2(post - origin[1], target[0] - origin[0]) - bearing
        off.append(math.atan2(math.sin(angle), math.cos(angle)))
    return _normal_cdf(max(off) / sigma) - _normal_cdf(min(off) / sigma)


def _on_frame(cand: Candidate, player: Player, graded: bool = False) -> float:
    """His chance of hitting the frame with this lofted shot: inside the posts
    and under the bar, from the errors game_loop will put on the strike. The
    aim's angle error against the angle each post stands off the aim, and the
    lift error, which grows with the ticks the ball is up, against how far the
    bar is above it. A bent shot's spin error moves where it arrives by half
    its turn x that error, which adds to the aim's. Off a fast ball the aim is
    worse, as game_loop has it (_strike_sigma)."""
    from .candidates import AIM_IN_THE_AIR

    miss = 1.0 - min(1.0, max(0.0, player.shooting / 100.0))
    if miss <= 0.0:
        return 1.0
    aim = cand.target - player.pos
    ticks = air_ticks(cand.speed, float(np.linalg.norm(aim)))
    angle = _strike_sigma(player, aim, graded) if AIM_IN_THE_AIR else SHOT_ERROR_MAX_RAD * miss
    sigma = math.hypot(angle * LOFT_ANGLE_ERROR_GAIN,
                       0.5 * cand.curl * ticks * SHOT_CURL_ERROR_MAX * miss)
    wide = _inside_posts(player.pos, cand.target, sigma)
    rise = height_after(0.0, cand.vz, ticks)
    return wide * _normal_cdf((CROSSBAR_HEIGHT - rise) / (cand.vz * SHOT_LIFT_ERROR_MAX * miss * ticks))


def _on_target(cand: Candidate, player: Player, graded: bool = False) -> float:
    """His chance of putting this ground shot inside the posts, from the angle
    error on his strike (_strike_sigma, _inside_posts): the same skill misses by
    more metres from further out, and an aim nearer the post misses more often.
    Left out, every shot was aimed 0.5 m inside a post from any range:
    one-on-ones from 12-18 m went wide 23% of the time."""
    return _inside_posts(player.pos, cand.target, _strike_sigma(player, cand.target - player.pos, graded))


_NEAREST = {"key": None, "t": {}}


def _keep_after_jump(pace: float, receiver: Player, state: GameState, aerial: bool = False) -> float:
    """The passer's estimate (mind: touch_jump, read through `cur`, the passer)
    that the receiver keeps a ball arriving at `pace` once it has jumped off
    his taming touch: 1 while it stays at his feet; else his race to where it
    jumps to against the nearest opponent's run to him, over the same race at
    his feet. Straight runs, cached per tick: it is asked for every pass."""
    from . import control as _ctl
    from ..constants import CAPTURE_RADIUS, DRIBBLE_RACE_TAU
    from .candidates import dribble_top_speed

    J = _ctl.roll_distance(_ctl.jump_speed(pace, receiver, aerial, _mind.cur.JUDGE_TOUCH_JUMP, _ctl.graded(state)))
    if J <= CAPTURE_RADIUS:
        return 1.0
    key = state.tick          # with the state itself (an id of a freed state is reused)
    if _NEAREST["key"] != key or _NEAREST.get("state") is not state:
        _NEAREST["key"], _NEAREST["t"], _NEAREST["state"] = key, {}, state
    t_opp = _NEAREST["t"].get(receiver.player_id)
    if t_opp is None:
        t_opp = min((distance(o.pos, receiver.pos) / max(o.speed, 1e-9)
                     for o in state.opponents_of(receiver.team_id) if o.speed > 1e-9), default=1e9)
        _NEAREST["t"][receiver.player_id] = t_opp
    t_me = J / max(dribble_top_speed(receiver), 1e-9)
    win = lambda gap: 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, gap / DRIBBLE_RACE_TAU))))
    return min(1.0, win(t_opp - t_me) / max(win(t_opp), 1e-9))


def _receivable_pace(cand: Candidate, passer: Player, state: GameState) -> float:
    """The receiver's chance of controlling this pass at its arrival pace.

    Arrival pace from the ball's own deceleration over the distance, felt
    relative to how the receiver is moving -- a runner taking a ball along his
    run feels it slower than a man standing still.
    """
    from .control import control_probability, first_time_quality, relative_speed

    if cand.recipient_id is None:
        return 1.0
    try:
        receiver = state.get_player(cand.recipient_id)
    except KeyError:
        return 1.0
    offset = cand.target - passer.pos
    dist = float(np.hypot(offset[0], offset[1]))
    if dist < 1e-9:
        return 1.0
    # A cross is not meant to be controlled: it is finished first time.
    take = first_time_quality if cand.is_cross else control_probability
    from . import control as _ctl
    if _ctl.physics_for(receiver.team_id) and not cand.is_cross:
        # No clean trap or failure any more: the chance he keeps it once it
        # has jumped off his touch, given who is near him (_keep_after_jump).
        if cand.vz > 0.0:
            from ..constants import BOUNCE_KEEP, BOUNCE_RESTITUTION

            if cand.clip:
                from ..ball_flight import air_pace, flight_ticks

                ahead = air_pace(cand.speed, flight_ticks(cand.vz)) * BOUNCE_KEEP
                across = relative_speed(offset / dist * ahead, receiver.velocity)
                return _keep_after_jump(float(np.hypot(across, cand.vz * BOUNCE_RESTITUTION)), receiver, state, True)
            across = relative_speed(offset / dist * cand.speed, receiver.velocity)
            return _keep_after_jump(float(np.hypot(across, cand.vz)), receiver, state, True)
        t = travel_ticks(cand.speed, cand.friction, dist)
        if t == float("inf"):
            return 1.0
        arrival = max(0.0, cand.speed - cand.friction * t)
        return _keep_after_jump(relative_speed(offset / dist * arrival, receiver.velocity), receiver, state)
    if cand.vz > 0.0:
        # Dropping onto him: its pace in the air plus its fall, which is the
        # launch's own upward speed coming back down.
        from ..constants import AERIAL_CONTROL_FACTOR, BOUNCE_KEEP, BOUNCE_RESTITUTION

        if cand.clip:
            # A clip reaches him off its bounce (candidates._clipped_runway):
            # the pace the air left it, less the bounce's, and the bounce's fall.
            from ..ball_flight import air_pace, flight_ticks

            ahead = air_pace(cand.speed, flight_ticks(cand.vz)) * BOUNCE_KEEP
            across = relative_speed(offset / dist * ahead, receiver.velocity)
            pace = float(np.hypot(across, cand.vz * BOUNCE_RESTITUTION))
            return take(pace, receiver) * AERIAL_CONTROL_FACTOR
        across = relative_speed(offset / dist * cand.speed, receiver.velocity)
        pace = float(np.hypot(across, cand.vz))
        return take(pace, receiver) * (1.0 if cand.is_cross else AERIAL_CONTROL_FACTOR)
    t = travel_ticks(cand.speed, cand.friction, dist)
    if t == float("inf"):
        return 1.0   # it dies before it gets there: no pace problem
    arrival = max(0.0, cand.speed - cand.friction * t)
    return take(relative_speed(offset / dist * arrival, receiver.velocity), receiver)


def _set_utility(cand: Candidate, player: Player, team, risky: bool = True) -> None:
    """P x V x C, less the turnover cost of a possession-minded side.

    For passes and dribbles P is weighed by the carrier's appetite for risk,
    P ** (1 / risk) (risk_bias). The turnover cost keeps the plain P: it is the
    real chance of losing the ball. `risky=False` for a trap, which is scored
    as a pass but is not a gamble on anything.
    """
    # As HE judges them (judgement.py): below the reference intelligence he
    # misreads each option's P and V; at or above it they are the engine's.
    p, v = _judgement.seen(cand, player)
    p_seen = p
    if risky and cand.kind in ("pass", "dribble") and p > 0.0:
        risk = risk_bias(player, team)
        if risk != 1.0:
            p = p ** (1.0 / risk)
    cand.utility = p * v * cand.context
    net = _vm.on(player.team_id) and _vm.NET_MODE
    if net:
        # An expected value: what it is worth if it fails, plus P x the gain.
        cand.utility += cand.v_fail
    cost = _turnover_cost(cand, player, team, p_seen) if cand.kind in ("pass", "dribble", "shot") else 0.0
    # A failure cost he has learned to expect here (learning.adjust).
    cost += (1.0 - p_seen) * cand.learn_cost
    if not net and _vm.on(player.team_id) and cand.kind in ("pass", "dribble", "hold", "shot") and not cand.is_clearance:
        # The ball lost: what it is worth to the opponents where it is lost
        # (value_map.loss_cost) -- at its target, or at his feet for a hold.
        # A shot too: missed or saved, the ball is theirs, at their goal --
        # left out, a hopeless shot from his own half was the one option that
        # cost nothing, and was taken.
        attacking_goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
        lost_at = player.pos if cand.kind == "hold" else cand.target
        cost += (1.0 - p_seen) * VALUE_LOSS_WEIGHT * _vm.loss_cost(lost_at, attacking_goal_x)
    cand.utility -= cost
    # Without the pass-kind tilts: what the pass is really worth (PASS_STAGES).
    cand.plain = (cand.utility if cand.flavour == 1.0
                  else p * v * (cand.context / cand.flavour) - cost + (cand.v_fail if net else 0.0))
    if _soft.SOFT_CARRIER:
        # A soft choice (soft.py): the option's own Gumbel number x T, and the bonus for keeping last tick's plan.
        extra = _soft.carrier_extra(cand, player)
        cand.utility += extra
        cand.plain += extra


# Lookahead switch. OFF: measured on the large sample (16 x 7500, 2026-10-15)
# no variant beat plain one-step scoring against a 1.6 press -- pressed
# side's box entries 53 (off) vs 25 (blend), 32 (max), 37 (max, discounted
# 0.6). Valuing the 2-step play was not the bottleneck: its FIRST pass must
# still get through the press. Kept for re-testing once that changes (e.g.
# with lofted balls).
LOOKAHEAD = False
# How the follow-up combines with a pass's own value: "max" (it can only add)
# or "blend" (weighted average, LOOKAHEAD_WEIGHT). Under test.
LOOKAHEAD_MODE = "max"
LOOKAHEAD_DISCOUNT = 0.6


def _add_lookahead(scored: list[Candidate], player: Player, state: GameState) -> None:
    """Re-value the likeliest passes by what the receiver can do next.

    See LOOKAHEAD_* in constants. One expansion per receiver -- his most
    likely pass -- ranked by P, not utility: a switch to a free man is a
    low-value, high-P ball, and ranking by utility would prune exactly the
    pass this exists to find before its follow-up was ever seen.
    """
    team = state.get_team(player.team_id)
    best_per_receiver: dict[int, Candidate] = {}
    for c in scored:
        if c.kind != "pass" or c.recipient_id is None or c.p <= 0.0:
            continue
        cur = best_per_receiver.get(c.recipient_id)
        if cur is None or c.p > cur.p:
            best_per_receiver[c.recipient_id] = c
    chosen = sorted(best_per_receiver.values(), key=lambda c: c.p, reverse=True)[:LOOKAHEAD_EXPAND]
    follow: dict[int, float] = {}
    for c in chosen:
        follow[c.recipient_id] = _follow_up_value(c, player, state, team)
    for c in scored:
        if c.kind == "pass" and c.recipient_id in follow:
            f = follow[c.recipient_id]
            if LOOKAHEAD_MODE == "max":
                # The follow-up can only ADD: a pass whose next move is better
                # than its landing spot is promoted, a direct ball keeps its
                # own value. Averaging instead devalued every forward pass
                # into a crowd and taught safe recycling, not 2-3-step play
                # (large sample: pressed side's box entries vs a press 53 -> 25).
                # Discounted per step: a move one pass later is worth less than
                # the same move now. Undiscounted, a safe pass to a free man
                # always borrowed the best next move from anywhere and players
                # circulated forever (back passes 18% -> 34%, shots 44 -> 26).
                c.v = max(c.v, LOOKAHEAD_DISCOUNT * f)
            else:
                c.v = (1.0 - LOOKAHEAD_WEIGHT) * c.v + LOOKAHEAD_WEIGHT * f
            _set_utility(c, player, team)


def _follow_up_value(cand: Candidate, passer: Player, state: GameState, team) -> float:
    """The receiver's best next move, judged where and when he gets the ball."""
    from types import SimpleNamespace

    receiver = state.get_player(cand.recipient_id)
    at = cand.target
    attacking_goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
    dist = float(np.hypot(*(at - passer.pos)))
    t = travel_ticks(cand.speed, cand.friction, dist)
    if t == float("inf"):
        t = dist / max(cand.speed, 1e-9)
    # Defenders close in toward the receiving point while the ball travels,
    # at LOOKAHEAD_CLOSING of their full run, stopping a control radius short.
    opponents = []
    for o in state.opponents_of(passer.team_id):
        off = at - o.pos
        n = float(np.hypot(*off))
        step = min(max(0.0, n - OUTFIELD_CONTROL_RADIUS), o.speed * t * LOOKAHEAD_CLOSING)
        pos = o.pos + (off / n * step if n > 1e-9 else 0.0)
        opponents.append(SimpleNamespace(
            pos=pos, velocity=np.zeros(2), speed=o.speed, position=o.position,
            goalkeeping=o.goalkeeping, player_id=o.player_id,
        ))
    nearest = min((float(np.hypot(*(o.pos - at))) for o in opponents), default=99.0)

    # Carrying on: the spot is his, discounted like any carry, and worth what
    # space he has there -- this is what makes the free man worth finding.
    best = (position_value(at, attacking_goal_x) * _mind.of(team).DRIBBLE_CONTINUATION_DISCOUNT
            * min(1.0, nearest / DRIBBLE_ROOM_RADIUS))
    # A shot from there.
    goal = np.array([attacking_goal_x, PITCH_WIDTH / 2.0])
    shot_p = route_survival(at, goal, SHOT_SPEED, SHOT_FRICTION_COEFF, opponents, is_shot=True)
    best = max(best, shot_p * shot_value(at, attacking_goal_x) * _mind.of(team).SHOT_DECISIVENESS)
    # A pass on, to any teammate (the passer included: the return ball).
    mates = [m for m in team.players if m.player_id != receiver.player_id and m.position != "GK"]
    if mates:
        pts = np.array([m.pos for m in mates])
        gaps = np.hypot(pts[:, 0] - at[0], pts[:, 1] - at[1])
        keep = gaps >= MIN_PASS_DIST
        if keep.any():
            pts = pts[keep]
            paces = _nps(BALL_FRICTION_COEFF, gaps[keep])
            lanes = route_survival_many(at, pts, paces, BALL_FRICTION_COEFF, opponents)
            for pt, lane in zip(pts, lanes):
                v = (position_value(pt, attacking_goal_x) * _mind.of(team).PASS_CONTINUATION_DISCOUNT
                     * penetration_value(at, pt, opponents, attacking_goal_x))
                best = max(best, float(lane) * v)
    return float(best)


# Possession as a gradient over its whole range (POSSESSION_SCALE in constants).
# OFF: tried 2026-10-30 and rejected after watching -- behaviour regressed, even
# though the numbers moved smoothly. FB_POSSESSION_GRADUAL=1 turns it on to compare.
POSSESSION_GRADUAL = __import__("os").environ.get("FB_POSSESSION_GRADUAL", "0") != "0"


def _turnover_cost(cand: Candidate, player: Player, team, p: float | None = None) -> float:
    """What losing the ball on this move costs.

    Only above possession 1.0, (Possession - 1), and nothing at or below it, so
    the neutral setting is exactly the plain scoring. (Under POSSESSION_GRADUAL,
    off, every side pays it, scaled by Possession x POSSESSION_SCALE.) A pass or dribble is charged at its TARGET: lost passes are
    won at the receiving end (74-96% of them, measured), and a dribble is lost
    where it lands. A shot is charged too, at the shooter: a miss hands the
    ball over. Exempting shots made them the one free action -- at possession
    1.5-2.0 a side took 88-130 shots instead of 6 and lost the ball each time.
    """
    if POSSESSION_GRADUAL:
        from ..constants import POSSESSION_SCALE
        extra = possession_bias(player, team) * POSSESSION_SCALE
    else:
        extra = possession_bias(player, team) - 1.0
    if extra <= 0.0:
        return 0.0
    own_goal_x = 0.0 if team.direction == 1 else PITCH_LENGTH
    lost_at = player.pos if cand.kind == "shot" else cand.target
    danger = threat(lost_at, own_goal_x)
    return (1.0 - (cand.p if p is None else p)) * extra * (
        POSSESSION_LOSS_BASE + POSSESSION_LOSS_THREAT * danger
    )


def on_ball_decision(player: Player, state: GameState) -> OnBallAction:
    if not _soft.SOFT_CARRIER and not _hold.ON:
        return _on_ball_decision(player, state)
    _soft.carrier_begin(state, player)
    _HOLD_NOW["held"] = _HOLD_NOW["pick"] = None
    action = None
    try:
        action = _on_ball_decision(player, state)
        return action
    finally:
        _soft.carrier_end(state, player, action)
        if _hold.ON and _HOLD_NOW["held"] is None and _HOLD_NOW["pick"] is not None:
            # A fresh decision (hold.py): held from now, as the option he chose (a turn to pass is the pass).
            _hold.keep(state, player, "carrier", **_hold.carrier_choice(_HOLD_NOW["pick"], player))
        _HOLD_NOW["held"] = _HOLD_NOW["pick"] = None


def _on_ball_decision(player: Player, state: GameState) -> OnBallAction:
    _judgement.NOW["tick"] = state.tick
    kinematics.DECIDER = player.team_id
    _mind.enter(state.get_team(player.team_id), player)
    if getattr(player, "profile", None) is not None:
        _learning.begin_decision(player, state)
    # A keeper who has just gathered the ball holds it while the box clears.
    # He is not under pressure -- opponents were moved out when he caught it --
    # so there is nothing to decide until he is ready to distribute.
    if state.gk_hold_ticks > 0 and player.position == "GK":
        return OnBallAction("hold", np.zeros(2), None, None)

    candidates = build_candidates(player, state)
    if getattr(state.ball, "restart_taker_id", None) == player.player_id:
        # He is taking a restart (physics.RESTART_LAW): he plays it to someone
        # or waits -- no dribbling off with it. No shot from a throw-in or from
        # the indirect free kick for offside either.
        from ..physics import RESTART_LAW
        if RESTART_LAW:
            no_shot = state.ball.restart_kind in ("throw_in", "offside")
            kept = [c for c in candidates
                    if c.kind != "dribble" and not (no_shot and c.kind == "shot")]
            from .. import restart_runs as _rr
            if state.ball.restart_kind == "throw_in" and _rr.THROW_OFFER:
                # A throw, not a kick: no further than THROW_MAX_M -- unless nothing is in reach.
                thrown = [c for c in kept if c.kind != "pass"
                          or float(np.hypot(*(c.target - player.pos))) <= _rr.THROW_MAX_M]
                if any(c.kind == "pass" for c in thrown):
                    kept = thrown
            if not any(c.kind in ("pass", "hold") for c in kept):
                return OnBallAction("hold", np.zeros(2), None, None)
            candidates = kept
    if player.first_touch_height > CONTROL_HEIGHT and player.position != "GK":
        # Headed on like any first-time ball, but along the ground only.
        candidates = [c for c in candidates if c.kind in ("pass", "shot") and c.vz == 0.0]
        from . import control as _hctl
        if _hctl.heads_it(player, state):
            candidates = _headed(candidates, player)
    candidates = _face_options(candidates, player, player.first_touch_speed > 0.0 and player.position != "GK")
    if _hold.ON:
        # Between his decisions (hold.py) only the options that carry out his plan; none left: he decides afresh.
        held = _hold.held(state, player, "carrier")
        kept = _hold.match_carrier(held, candidates, player) if held is not None else []
        if kept:
            candidates = kept
            _HOLD_NOW["held"] = held
    _batch_lanes(candidates, player, state)
    _batch_ground_lanes(candidates, player, state)
    from . import commit as _commit
    from . import carrier_view as _carrier_view
    _prefetch_motion_gaps(candidates, player, state)
    try:
        if _commit.should_commit(candidates, player, state):
            with _commit.override(player.team_id):
                action = _decide(candidates, player, state)
            action.commit = True
            _carrier_view.keep(player, state, candidates)
            return action
        action = _decide(candidates, player, state)
        # What he could do, for the defenders deciding after him (workplan 8.12).
        _carrier_view.keep(player, state, candidates)
        return action
    finally:
        _MG["map"] = None


def _decide(candidates: list[Candidate], player: Player, state: GameState) -> OnBallAction:
    if FEET_CLEAR and player.position != "GK" and player.first_touch_speed <= 0.0 and _pressed_near_goal(player, state):
        scored = [score_candidate(c, player, state) for c in candidates]
        return _action_from(_pressed_clearance(player, state, scored), player, state)
    if (
        PRUNE_RECEPTION and not LOOKAHEAD and player.position != "GK"
        and player.first_touch_speed <= 0.0
    ):
        if PASS_STAGES:
            return _action_from(_best_two_stage(candidates, player, state), player, state)
        return _action_from(_best_pruned(candidates, player, state), player, state)
    scored = [score_candidate(c, player, state) for c in candidates]
    if LOOKAHEAD:
        _add_lookahead(scored, player, state)

    # A ball that reached him too fast to simply trap: first touch first.
    if player.first_touch_speed > 0.0 and player.position != "GK":
        return _first_touch_decision(player, state, scored)

    # Distribution from his own hands is the one moment a keeper is never under
    # pressure, so there is no reason to gamble: a giveaway here is a shot on
    # his own goal. Weight safety far above value, rather than letting the
    # value model tempt him into a hopeful ball upfield.
    if player.position == "GK":
        passes = [c for c in scored if c.kind == "pass" and c.p >= _mind.cur.GK_SAFE_PASS_FLOOR]
        if passes:
            best = max(passes, key=lambda c: c.p * (c.v ** GK_SAFETY_EXPONENT))
            direction = normalize(best.target - player.pos)
            if best.turn > 0.0 and float(np.linalg.norm(direction)) >= 1e-9:
                return OnBallAction("hold", np.zeros(2), None, None, face=direction)
            if float(np.linalg.norm(direction)) >= 1e-9:
                if best.is_runway:
                    return OnBallAction(
                        "pass", direction * best.speed, best.target.copy(),
                        best.recipient_id, best.signal_runners, vz=best.vz,
                    )
                return OnBallAction("pass", direction * best.speed, None, None,
                                    receiver_id=best.recipient_id, vz=best.vz)

    best = _two_stage(scored)[0] if PASS_STAGES else max(scored, key=lambda c: c.utility)
    return _action_from(best, player, state)


# Skip the reception race for options that cannot win (_best_pruned). The
# chosen action is provably the same; a switch only to measure that.
PRUNE_RECEPTION = True

# The touchline (and goal line) in the reception race (FB_LINE_RACE): a ball
# that leaves the pitch is lost to it the tick it crosses, like an opponent
# arriving there (_reception_probability).
LINE_RACE = __import__("os").environ.get("FB_LINE_RACE", "1") != "0"

# A defender's header in his own half may also be headed away the way he
# faces (_clearing_headers, constants HEAD_AWAY_*). Off: only the two
# clearances out of play, which facing often rules out.
HEAD_AWAY = __import__("os").environ.get("FB_HEAD_AWAY", "1") != "0"

# Pass in two steps (2026-10-30). Whether to pass at all: the pass he would
# play -- and the cross he would play -- competes with every shot, dribble and
# hold at its utility WITHOUT the pass-kind tilts (Lofted, Direct, Pass range).
# Which pass (which cross): the tilted utility, within passes (within crosses). With the tilts inside the one argmax, the favoured kind's x2
# lifted the best pass over the dribble: with a flat tilt at 2.0 and 0.5 a side passed
# on 81-89% of decisions against 61-62%, about twice as often per minute.
# Identical choices whenever every tilt is 1.0. FB_PASS_STAGES=0: one argmax.
PASS_STAGES = __import__("os").environ.get("FB_PASS_STAGES", "1") != "0"


def _stage_group(c: Candidate) -> str | None:
    """Which tilted group an option is chosen within: passes, crosses, or none."""
    if c.kind != "pass":
        return None
    return "cross" if c.is_cross else "pass"


def _two_stage(scored: list[Candidate]) -> tuple[Candidate, float]:
    """(the chosen option, the utility it competed with). Within passes, and
    within crosses, the best by the tilted utility; then the best of those
    (at their plain utility) and every other option (at its utility); ties go
    to the option listed first."""
    group_best: dict[str, tuple[int, float]] = {}
    for i, c in enumerate(scored):
        g = _stage_group(c)
        if g is not None and (g not in group_best or c.utility > group_best[g][1]):
            group_best[g] = (i, c.utility)
    return _final_stage(scored, {i for i, _ in group_best.values()})


def _final_stage(options: list[Candidate], finalists: set[int]) -> tuple[Candidate, float]:
    best_i, best_u = -1, -float("inf")
    for i, c in enumerate(options):
        g = _stage_group(c)
        if g is not None and i not in finalists:
            continue
        u = c.plain if g is not None else c.utility
        if u > best_u:
            best_i, best_u = i, u
    return options[best_i], best_u


def _best_two_stage(candidates: list[Candidate], player: Player, state: GameState) -> Candidate:
    """_two_stage, without running the reception race for passes or crosses
    that cannot be their group's tilted best (the race only lowers a pass's
    tilted and plain utility alike, so _best_pruned's bound argument holds
    within each group)."""
    bounds = []
    for i, c in enumerate(candidates):
        racing = (c.kind == "pass" and c.recipient_id is not None and c.reception is None
                  and not _race_pass(c, state, player.team_id))      # the new pass decision's worth needs the race: in full
        if racing:
            c.reception = 1.0
        score_candidate(c, player, state)
        if racing:
            c.reception = None
        bounds.append((c.utility, i, racing))
    finalists = set()
    for g in ("pass", "cross"):
        group = sorted((b for b in bounds if _stage_group(candidates[b[1]]) == g), key=lambda b: (-b[0], b[1]))
        best_u, best_i = -float("inf"), -1
        for bound, i, racing in group:
            if bound < best_u:
                break
            c = candidates[i]
            u = score_candidate(c, player, state).utility if racing else bound
            if u > best_u or (u == best_u and i < best_i):
                best_u, best_i = u, i
        if best_i >= 0:
            # Its plain utility is exact: a racing winner was scored in full
            # above, and a pass with no race had its exact score as its bound.
            finalists.add(best_i)
    return _final_stage(candidates, finalists)[0]


def _reads(cand: Candidate) -> bool:
    """Does the passer read the defenders on this option's lane (LANE_READ)?
    His ordinary ground passes only -- what the reading was fitted on
    (constants READ_*): not shots, dribbles, crosses, clearances or balls in
    the air."""
    return (LANE_READ and cand.kind == "pass" and cand.vz == 0.0
            and not cand.is_cross and not cand.is_clearance)


def _batch_lanes(candidates: list[Candidate], player: Player, state: GameState) -> None:
    """Every ordinary ground pass's lane in one call (route_survival_many,
    pinned equal to route_survival): one at a time, ~100 passes x 11
    opponents, it was most of a decision's cost under inertia."""
    group = [c for c in candidates
             if c.kind == "pass" and c.vz == 0.0 and not c.is_cross and not c.is_clearance]
    if not group:
        return
    friction = group[0].friction
    if any(c.friction != friction for c in group):
        return
    last = _last_line(player, state)
    lanes = route_survival_many(
        player.pos, np.array([_lane_end(c, player, state, last) for c in group]),
        np.array([c.speed for c in group]), friction, state.opponents_of(player.team_id),
        delays=np.array([c.turn for c in group]), read=LANE_READ,
    )
    for c, lane in zip(group, lanes):
        c.lane = float(lane)


# The Lofted slider (FB_LOFTED_BLOCKED, on): it tilts only balls in the air,
# by Lofted ^ blocked, where blocked = 1 - the survival of a ground ball along
# the same route struck at full pace. A ground ball is never tilted. Off: the
# old reciprocal pair, Lofted on every ball in the air and 1 / Lofted on every
# ball on the ground -- a switch between 1.0 (3% in the air) and 1.5 (68%).
LOFTED_BLOCKED = __import__("os").environ.get("FB_LOFTED_BLOCKED", "1") != "0"
# How strongly: Lofted ^ (gain x blocked).
LOFTED_BLOCKED_GAIN = float(__import__("os").environ.get("FB_LOFTED_BLOCKED_GAIN", "2.0"))


def _batch_ground_lanes(candidates: list[Candidate], player: Player, state: GameState) -> None:
    """Every ball in the air's ground route in one call (see LOFTED_BLOCKED);
    only when the side's Lofted slider is off 1.0, where it is used."""
    if not LOFTED_BLOCKED or lofted_bias(player, state.get_team(player.team_id)) == 1.0:
        return
    group = [c for c in candidates if c.kind == "pass" and c.vz > 0.0 and not c.is_clearance]
    if not group:
        return
    last = _last_line(player, state)
    lanes = route_survival_many(
        player.pos, np.array([_ground_lane_end(c, player, state, last) for c in group]),
        np.full(len(group), _GROUND_LANE_SPEED), BALL_FRICTION_COEFF, state.opponents_of(player.team_id),
        delays=np.array([c.turn for c in group]), read=LANE_READ,
    )
    for c, lane in zip(group, lanes):
        c.ground_lane = float(lane)


def _ground_lane_end(cand: Candidate, player: Player, state: GameState, last: float | None = None) -> np.ndarray:
    """Where the ground route of a ball in the air is checked to: as far as a
    ground ball's lane would run (a cross's and a through ball's stop where the
    reception race starts)."""
    if cand.is_cross:
        return player.pos + (cand.target - player.pos) * RECEPTION_FROM_FRACTION
    return _lane_end(cand, player, state, last)


def _ground_lane(cand: Candidate, player: Player, state: GameState) -> float:
    """The ground route's survival for a ball in the air (see LOFTED_BLOCKED)."""
    if cand.ground_lane is None:
        cand.ground_lane = float(route_survival(
            player.pos, _ground_lane_end(cand, player, state), _GROUND_LANE_SPEED, BALL_FRICTION_COEFF,
            state.opponents_of(player.team_id), delay_ticks=cand.turn, read=LANE_READ,
        ))
    return cand.ground_lane


# A/B switch (on); 0 runs a through ball's lane all the way to its target.
RUNWAY_LANE = __import__("os").environ.get("FB_RUNWAY_LANE", "1") != "0"
# A/B switch (on); 0 values a through ball like any pass (penetration_value).
THROUGH_CHANCE = __import__("os").environ.get("FB_THROUGH_CHANCE", "1") != "0"


def _last_line(player: Player, state: GameState) -> float:
    """How far up the pitch, in metres from his own goal line, the deepest
    outfield opponent stands."""
    direction = state.get_team(player.team_id).direction
    return max(
        (float(o.pos[0]) if direction == 1 else PITCH_LENGTH - float(o.pos[0]))
        for o in state.opponents_of(player.team_id) if o.position != "GK"
    )


def _through_ball(cand: Candidate, player: Player, state: GameState, last: float | None = None) -> bool:
    """A runway ball landing THROUGH_BEYOND_M or more beyond every outfield
    opponent: the runner on the end of it is through on the keeper."""
    if not (RUNWAY_LANE and cand.is_runway and not cand.is_cross):
        return False
    team = state.get_team(player.team_id)
    direction = team.direction
    up = float(cand.target[0]) if direction == 1 else PITCH_LENGTH - float(cand.target[0])
    # How far beyond the line: the passer's own (mind: through_line).
    return up > (_last_line(player, state) if last is None else last) + _mind.of(team, player).THROUGH_BEYOND_M


def _net_values(cand: Candidate, player: Player, state: GameState, opponents: list[Player],
                attacking_goal_x: float) -> None:
    """The net value map (value_map.NET_MODE): every option as an expected
    value, utility = fail + P x (success - fail) x C. Success and failure are
    the side's net expected goals over the next 60 s in the state each leaves
    (value_map.net_value: its ball there; net_lost: the opponents' ball there).
    Sets cand.v = success - fail (>= 0) and cand.v_fail = fail.

      pass, dribble   success: our ball at its target (a through ball: or the
                      chance it makes, if better); fail: theirs there
      cross           success: our ball at the spot x how cleanly he strikes it
      hold            success: our ball where he stands, its gain halved
                      (HOLD_VALUE_DISCOUNT: he waits, he makes no progress);
                      fail: theirs there
      shot            success: a goal, 1 (the 60 s after a goal net -0.004,
                      measured); fail: their ball around HIM -- play goes on
                      near where it was struck (after a missed shot the side
                      netted +0.136 over 60 s, measured; the map there gives
                      about that near the box, and keeps a hopeless shot from
                      his own half from looking like a chance in theirs)
    """
    if cand.kind == "hold":
        vs = _vm.net_value(player.pos, attacking_goal_x)
        vf = _vm.net_lost(player.pos, attacking_goal_x)
        cand.v = max(0.0, vs - vf) * HOLD_VALUE_DISCOUNT
        cand.v_fail = vf
        return
    if cand.kind == "shot":
        vf = _vm.net_lost(player.pos, attacking_goal_x)
        cand.v = max(0.0, 1.0 - vf)
        cand.v_fail = vf
        return
    vs = _vm.net_value(cand.target, attacking_goal_x)
    if cand.is_cross:
        goal = np.array([attacking_goal_x, PITCH_WIDTH / 2.0])
        vs *= _cross_strike(cand, player, state, goal)
    elif (cand.kind == "pass" and THROUGH_CHANCE and not cand.is_clearance
          and _through_ball(cand, player, state)):
        cand.learn_through = True
        vs = max(vs, _through_chance(cand, state, opponents, attacking_goal_x, xg=True))
    vf = _vm.net_lost(cand.target, attacking_goal_x)
    cand.v = max(0.0, vs - vf)
    cand.v_fail = vf


def _map_v(cand: Candidate, player: Player, state: GameState, opponents: list[Player],
           attacking_goal_x: float) -> None:
    """V on the value map (value_map.py, constants VALUE_*): the map at the
    target, times the move's situational factors to the power VALUE_GAMMA_*."""
    mods = (penetration_value(player.pos, cand.target, opponents, attacking_goal_x)
            * goalside_value(player.pos, cand.target, opponents, attacking_goal_x))
    direction = 1 if attacking_goal_x >= PITCH_LENGTH / 2.0 else -1
    base = _vm.map_value(cand.target, attacking_goal_x) * _vm.kind_scale(
        player.pos, cand.target, direction, cand.vz > 0.0, dribble=cand.kind == "dribble")
    if cand.kind == "dribble":
        mods *= (_angle_gain(cand, player, state, opponents)
                 * _clear_path(player, opponents, attacking_goal_x)
                 * _dribble_room(cand, player, opponents))
        cand.v = base * mods ** VALUE_GAMMA_DRIBBLE
        if _pace.READY and cand.pace is not None:
            cand.v *= _pace.readiness_gain(cand, player, state, opponents)
        elif cand.pace == "walk":
            cand.v *= _pace.wait_gain(player, state, opponents)
        return
    cand.v = base * mods ** VALUE_GAMMA_PASS
    if THROUGH_CHANCE and _through_ball(cand, player, state):
        cand.learn_through = True
        # ...or the chance it makes, as a shot (in expected goals).
        cand.v = max(cand.v, _through_chance(cand, state, opponents, attacking_goal_x, xg=True))


def _cross_setup(cand: Candidate, player: Player, state: GameState, opponents: list[Player],
                 attacking_goal_x: float) -> float:
    """What a ball into a run is worth for the cross it sets up: 0 unless it lands on crossing ground (the flank,
    within CROSS_GROUND_DEPTH_M of their goal line); there, the value of the ball CROSS_SETUP_SPOT_M in front of goal times
    how free the runner is on it (CROSS_FREE_TAU, CROSS_FREE_FLOOR against the nearest outfield defender)."""
    from ..constants import CROSS_GROUND_DEPTH_M, CROSS_SETUP_SPOT_M, CROSS_WIDE

    if cand.recipient_id is None:
        return 0.0
    team = state.get_team(player.team_id)
    d = team.direction
    up = float(cand.target[0]) if d == 1 else PITCH_LENGTH - float(cand.target[0])
    if up < PITCH_LENGTH - CROSS_GROUND_DEPTH_M or abs(float(cand.target[1]) - PITCH_WIDTH / 2.0) < CROSS_WIDE:
        return 0.0
    runner = state.get_player(cand.recipient_id)
    mine = float(reach_ticks(runner.pos, runner.velocity, runner.speed, cand.target, control_radius(runner),
                             facing=kinematics.face_of(runner)))
    field = [o for o in opponents if o.position != "GK"]
    if field:
        P = np.array([o.pos for o in field])
        V = np.array([o.velocity for o in field])
        tops = np.array([o.speed for o in field])
        ctrl = np.array([control_radius(o) for o in field])
        F = kinematics.faces_of(field)
        theirs = float(np.min(reach_ticks(P[None], V[None], tops[None], np.asarray(cand.target, dtype=float)[None, None, :],
                                          ctrl[None], facing=None if F is None else F[None])))
    else:
        theirs = math.inf
    free = CROSS_FREE_FLOOR + (1.0 - CROSS_FREE_FLOOR) * (1.0 - math.exp(-max(0.0, theirs - mine) / CROSS_FREE_TAU))
    spot = np.array([attacking_goal_x - d * CROSS_SETUP_SPOT_M, PITCH_WIDTH / 2.0])
    return free * position_value(spot, attacking_goal_x)


def _through_chance(cand: Candidate, state: GameState, opponents: list[Player],
                    attacking_goal_x: float, xg: bool = False, spot: np.ndarray | None = None,
                    t_runner0: float | None = None) -> float:
    """The shot a through ball sets up, on a shot's own terms (shot_value x
    SHOT_DECISIVENESS, past the keeper, inside the posts): from where the
    runner gets it, or further on as he carries it toward goal
    (THROUGH_SHOT_FROM_M, PACE_SPRINT_FROM), each spot taken by how free he
    still is there -- how much sooner he gets to it than the nearest outfield
    defender (CROSS_FREE_TAU, CROSS_FREE_FLOOR). A ball that puts him in
    alone at 14 m is a goal chance; one to the corner flag is not."""
    from ..constants import PACE_SPRINT_FROM, SHOT_AIM_INSIDE_M

    if cand.recipient_id is None:
        return 0.0
    runner = state.get_player(cand.recipient_id)
    goal = np.array([attacking_goal_x, PITCH_WIDTH / 2.0])
    # From where and when he has the ball: the target and his run to it, or (the new pass decision,
    # _worth_at_reception) the race's spot and tick.
    start = cand.target if spot is None else spot
    to_goal = goal - start
    dist = float(np.hypot(*to_goal))
    # From how far out the runner shoots and how free he must be: the passer's
    # own estimates (mind: through_carry, through_headstart, through_caught).
    run = max(0.0, dist - _mind.cur.THROUGH_SHOT_FROM_M)
    free_tau, free_floor = _mind.cur.THROUGH_FREE_TAU, _mind.cur.THROUGH_FREE_FLOOR
    if getattr(state, "one_pass", False) or pass_race_on(state, runner.team_id):
        # one rule for how free the man on the end is, a pass's or a cross's (finisher_freedom, crowd_cross)
        free_tau, free_floor = _mind.cur.CROSS_FREE_TAU, _mind.cur.CROSS_FREE_FLOOR
    react = _mind.cur.THROUGH_REACT_TICKS      # how late he expects the defenders to set off (through_react)
    shares = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0) if run > 0.0 else (0.0,)
    spots = np.array([start + to_goal / max(dist, 1e-9) * run * k for k in shares])
    t_runner = (float(reach_ticks(runner.pos, runner.velocity, runner.speed,
                                  cand.target, control_radius(runner), facing=kinematics.face_of(runner)))
                if t_runner0 is None else float(t_runner0))
    t_runner = t_runner + np.array(shares) * run / max(PACE_SPRINT_FROM * runner.speed, 1e-9)
    field = [o for o in opponents if o.position != "GK"]
    keeper = [o for o in opponents if o.position == "GK"]
    if field:
        P = np.array([o.pos for o in field])
        V = np.array([o.velocity for o in field])
        tops = np.array([o.speed for o in field])
        ctrl = np.array([control_radius(o) for o in field])
        F = kinematics.faces_of(field)
        t_def = np.min(reach_ticks(P[None], V[None], tops[None], spots[:, None, :], ctrl[None],
                                   facing=None if F is None else F[None]), axis=1)
    else:
        t_def = np.full(len(spots), math.inf)
    sigma = _strike_sigma(runner)
    best = 0.0
    for spot, mine, theirs in zip(spots, t_runner, t_def):
        spare = float(theirs) + react - float(mine)
        if spare < 0.0 and best > 0.0:
            break       # caught on the way: he shot before here
        free = free_floor + (1.0 - free_floor) * (1.0 - math.exp(-max(0.0, spare) / free_tau))
        shot = 0.0
        for y in (GOAL_TOP_Y + SHOT_AIM_INSIDE_M, GOAL_BOTTOM_Y - SHOT_AIM_INSIDE_M):
            aim = np.array([attacking_goal_x, y])
            shot = max(shot, route_survival(spot, aim, SHOT_SPEED, SHOT_FRICTION_COEFF, keeper, is_shot=True)
                       * _inside_posts(spot, aim, sigma))
        # xg (the value map): the shot's own chance; otherwise on the old
        # scale, shot_value x SHOT_DECISIVENESS on top.
        best = max(best, (1.0 if xg else shot_value(spot, attacking_goal_x) * _mind.cur.SHOT_DECISIVENESS) * shot * free)
    return best


def _lane_end(cand: Candidate, player: Player, state: GameState, last: float | None = None) -> np.ndarray:
    """Where a pass's lane ends: its target, but for a through ball
    (_through_ball) the start of the reception race (RECEPTION_FROM_FRACTION),
    as for a cross. Run to the target, the defenders racing the runner were
    counted twice -- in the lane and in the race: forced through balls scored
    P 0.07 on average and reached the runner 59% of the time; with the lane
    stopped there, 0.30, and in the right order (0.17 / 0.40 / 0.69 -> 41 /
    79 / 80%; scratch/forced_wing_through.py). Every runway ball stopped there
    took crosses from 51 to 6 in 16 matches: a ball from the flank into the
    box scored as a pass beat the same ball as a cross."""
    if _through_ball(cand, player, state, last):
        # The share of the flight he checks: the passer's own (mind: through_lane).
        return player.pos + (cand.target - player.pos) * _mind.of(
            state.get_team(player.team_id), player).THROUGH_LANE_FRACTION
    return cand.target


def _headed(candidates: list[Candidate], player: Player) -> list[Candidate]:
    """A header's options under the aerial physics (GameState.aerial; constants
    HEAD_*): a shot goes at the pace his head can give it along its line
    (control.header_pace), and its chance is judged at that pace; a pass
    meant harder goes at that pace. Either is not on if it does not get there."""
    from .control import head_reach, header_pace

    out = []
    for c in candidates:
        top = header_pace(player, c.target - player.pos)
        if c.kind == "shot" or c.speed > top + 1e-9:
            if head_reach(top, player.first_touch_height, c.friction) < distance(player.pos, c.target):
                continue
            c.speed = top
        out.append(c)
    return out


def _first_touch_decision(
    player: Player, state: GameState, scored: list[Candidate]
) -> OnBallAction:
    """A fast ball has arrived: play it first time, or try to control it.

    No dribble and no hold -- he does not have it under control yet. A
    first-time pass or shot keeps its P, scaled by how well a ball this quick
    can be played on (first_time_quality). Controlling it is worth having the
    ball here, like a completed pass to this spot, with the chance of a clean
    trap; a failed one squirms loose (game_loop applies it).
    """
    from .control import first_time_quality, trap_probability

    team = state.get_team(player.team_id)
    header = player.first_touch_height > CONTROL_HEIGHT
    from .control import blind_share, came_from, strike_weight

    came = came_from(player)
    options = [c for c in scored if c.kind in ("pass", "shot")]
    from . import control as _ctl
    if _ctl.chest_high(player, state):
        # Above his waist, below a header (GameState.aerial): he can only bring it down.
        options = []
    head_rebound = None
    if _ctl.heads_it(player, state):
        from ..constants import HEAD_REBOUND as head_rebound
    if _ctl.physics_for(player.team_id):
        # A fast ball cannot be softened at will (control.redirect): a ground
        # pass slower than the floor along its line leaves at the floor, and
        # the receiver must take that pace.
        u_in = _ctl.incoming_relative(player)
        for c in options:
            if c.kind == "pass" and c.vz == 0.0 and c.speed > 0.0 and c.recipient_id is not None:
                floor = _ctl.redirect_floor(u_in, c.target - player.pos, head_rebound)
                if floor > c.speed:
                    before = _receivable_pace(c, player, state)
                    c.speed = floor
                    c.p *= _receivable_pace(c, player, state) / max(before, 1e-9)
    for c in options:
        # Where it comes from against where he plays it (control.strike_weight).
        _m = _mind.of(team, player)                      # his own estimate of the strike
        c.p *= first_time_quality(player.first_touch_speed, player,
                                  strike_weight(came, c.target - player.pos, player.first_touch_height > 0.0),
                                  _m.JUDGE_PACE_DOUBT)
        c.p *= 1.0 - blind_share(came, c.target - player.pos, player.first_touch_height > 0.0,
                                 _m.JUDGE_BLIND_AIR, _m.JUDGE_BLIND_GROUND)
        c.context *= _mind.of(team, player).FIRST_TIME_BIAS
        _set_utility(c, player, team)
    if header:
        # Nothing to trap: it is headed on, wherever it goes -- in his own
        # half possibly out of play (see CLEAR_* in constants).
        options += _face_options(_clearing_headers(player, state, team, options), player, True)
        best = max(options, key=lambda c: c.utility, default=None)
        if best is None:
            return OnBallAction("control", np.zeros(2), None, None)
        return _action_from(best, player, state)
    if PASS_STAGES and options:
        best, best_u = _two_stage(options)
    else:
        best = max(options, key=lambda c: c.utility, default=None)
        best_u = best.utility if best is not None else -float("inf")
    attacking_goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
    if _ctl.physics_for(player.team_id):
        return _tame_or_touch(player, state, team, scored, best, best_u, attacking_goal_x)
    trap = Candidate(
        kind="pass", target=player.pos.copy(), speed=0.0, friction=BALL_FRICTION_COEFF,
    )
    trap.p = trap_probability(player)
    trap.v = position_value(player.pos, attacking_goal_x) * _mind.of(team, player).PASS_CONTINUATION_DISCOUNT
    if _vm.on(player.team_id):
        trap.v = _vm.map_value(player.pos, attacking_goal_x)
        if _vm.NET_MODE:
            vf = _vm.net_lost(player.pos, attacking_goal_x)
            trap.v = max(0.0, _vm.net_value(player.pos, attacking_goal_x) - vf)
            trap.v_fail = vf
    trap.context = 1.0
    _set_utility(trap, player, team, risky=False)
    from . import control as _control
    from .control import FIRST_TOUCH, touch_probability
    if FIRST_TOUCH and _control.touch_side(player.team_id):
        # ...or take it on with one touch (constants.FIRST_TOUCH_*): every
        # carry touch, with the chance that a ball this quick goes where he
        # means it to. His own momentum is in the touch already (cand.late).
        touches = [c for c in scored if c.kind == "dribble"]
        for c in touches:
            c.touch_p = touch_probability(player, c.target - player.pos)
            c.p *= c.touch_p
            c.context *= _mind.of(team, player).FIRST_TOUCH_BIAS
            _set_utility(c, player, team)
        touch = max(touches, key=lambda c: c.utility, default=None)
        if touch is not None and touch.utility > max(best_u, trap.utility):
            action = _action_from(touch, player, state)
            if action.action_type == "dribble":
                action.touch_p = touch.touch_p
                _control.TOUCH_COUNTS["touch"] += 1
                return action
    if best is None or trap.utility >= best_u:
        _control.TOUCH_COUNTS["stop"] += 1
        return OnBallAction("control", np.zeros(2), None, None)
    _control.TOUCH_COUNTS["first_time"] += 1
    return _action_from(best, player, state)


def _tame_or_touch(player: Player, state: GameState, team, scored: list[Candidate],
                   best: "Candidate | None", best_u: float, attacking_goal_x: float) -> OnBallAction:
    """The fast ball under the physics of the first touch (control.TOUCH_PHYSICS):
    tame it, take it on with one touch, or play it first time (`best`).

    Taming has no success or failure: the ball jumps on by what he cannot
    cushion, in the direction he gives it -- an option (the user, 2026-11-17:
    "the recipient can still turn it into his advantage by giving the ball a
    good direction at the time of the control"). Each of the 16 directions is
    worth the place the ball ends at, by the chance he still gets there first
    against the chance at his feet. A one-touch take is the touch he means
    plus the jump along it, judged the same way. How far it jumps is his own
    estimate (mind: touch_jump)."""
    from . import control as _control
    from .candidates import _DRIBBLE_ANGLES_16, _on_pitch_mask, _touch_race
    from ..constants import CAPTURE_RADIUS

    m = _mind.of(team, player)
    jump = _control.pending_jump(player, m.JUDGE_TOUCH_JUMP)
    J = _control.roll_distance(jump)
    opponents = [o for o in state.opponents_of(player.team_id)]

    def place(spot: np.ndarray, p: float) -> Candidate:
        c = Candidate(kind="pass", target=spot.copy(), speed=0.0, friction=BALL_FRICTION_COEFF)
        c.p = p
        c.v = position_value(spot, attacking_goal_x) * m.PASS_CONTINUATION_DISCOUNT
        if _vm.on(player.team_id):
            c.v = _vm.map_value(spot, attacking_goal_x)
            if _vm.NET_MODE:
                vf = _vm.net_lost(spot, attacking_goal_x)
                c.v = max(0.0, _vm.net_value(spot, attacking_goal_x) - vf)
                c.v_fail = vf
        c.context = 1.0
        _set_utility(c, player, team, risky=False)
        return c

    graded = _control.graded(state)
    if graded:
        # The graded touch (constants.TOUCH_NO_CONTROL_SPEED): how far it runs depends on the way he sends it.
        tame, tame_dir = _graded_tame(player, state, team, place, m.JUDGE_TOUCH_JUMP, opponents)
    elif J <= CAPTURE_RADIUS:
        tame, tame_dir = place(player.pos, 1.0), np.zeros(2)
    else:
        dirs = np.array([[math.cos(a), math.sin(a)] for a in _DRIBBLE_ANGLES_16])
        spots = player.pos[None, :] + dirs * J
        inside = _on_pitch_mask(spots)
        race = _touch_race(player, np.r_[1e-3, np.full(len(dirs), J)],
                           np.vstack([player.pos[None, :], spots]), opponents)
        here = max(float(race[0]), 1e-9)
        tame, tame_dir = None, np.zeros(2)
        for k in range(len(dirs)):
            if not inside[k]:
                continue                     # into touch: never his choice
            c = place(spots[k], min(1.0, float(race[k + 1]) / here))
            if tame is None or c.utility > tame.utility:
                tame, tame_dir = c, dirs[k]
        if tame is None:
            tame, tame_dir = place(player.pos, 0.0), np.zeros(2)
    if _control.FIRST_TOUCH and _control.touch_side(player.team_id):
        touches = [c for c in scored if c.kind == "dribble" and c.speed > 0.0]
        if touches and jump > 0.0:
            touch_jump_extra = _control.touch_jump_extra
            L = np.array([max(1e-3, distance(c.target, player.pos)) for c in touches])
            way = np.array([(c.target - player.pos) / max(1e-9, distance(c.target, player.pos)) for c in touches])
            # Under the graded touch the jump depends on the way he takes it (control.turn_back_cap).
            jumps = ([_control.pending_jump(player, m.JUDGE_TOUCH_JUMP, True, way[i]) for i in range(len(touches))]
                     if graded else [jump] * len(touches))
            extra = np.array([touch_jump_extra(player, float(L[i]), c.speed, jumps[i]) for i, c in enumerate(touches)])
            spots = np.array([c.target for c in touches]) + way * extra[:, None]
            before = _touch_race(player, L, np.array([c.target for c in touches]), opponents)
            after = _touch_race(player, L + extra, spots, opponents)
            ok = _on_pitch_mask(spots)
            for i, c in enumerate(touches):
                c.p *= min(1.0, float(after[i]) / max(float(before[i]), 1e-9)) if ok[i] else 0.0
        for c in touches:
            c.touch_p = None
            c.context *= m.FIRST_TOUCH_BIAS
            _set_utility(c, player, team)
        touch = max(touches, key=lambda c: c.utility, default=None)
        if touch is not None and touch.utility > max(best_u, tame.utility):
            action = _action_from(touch, player, state)
            if action.action_type == "dribble":
                _control.TOUCH_COUNTS["touch"] += 1
                return action
    if best is None or tame.utility >= best_u:
        _control.TOUCH_COUNTS["stop"] += 1
        return OnBallAction("control", tame_dir, None, None)
    _control.TOUCH_COUNTS["first_time"] += 1
    return _action_from(best, player, state)


# A corner at its measured danger (2026-11-16; scratch/patch_restart_price.py). Off: the danger at the flag.
CORNER_PRICE = __import__("os").environ.get("FB_CORNER_PRICE", "0") == "1"   # off: no gain measured (2026-11-17)

# The clearance with the feet (2026-11-16; scratch/patch_feet_clear.py).
FEET_CLEAR = __import__("os").environ.get("FB_FEET_CLEAR", "0") == "1"     # off: no gain measured (2026-11-17, scratch/restart_danger.py)


def _pressed_near_goal(player: Player, state: GameState) -> bool:
    """In his own third with an opponent able to reach him very soon."""
    from ..constants import CLEAR_FEET_RANGE, CLEAR_PRESSED_TICKS
    team = state.get_team(player.team_id)
    own_goal_x = 0.0 if team.direction == 1 else PITCH_LENGTH
    if abs(float(player.pos[0]) - own_goal_x) > CLEAR_FEET_RANGE:
        return False
    opps = [o for o in state.opponents_of(player.team_id) if o.position != "GK"]
    if not opps:
        return False
    t = kinematics.reach_ticks(np.array([o.pos for o in opps]), np.array([o.velocity for o in opps]),
                               np.array([o.speed for o in opps]), player.pos[None, :])
    return float(np.min(t)) <= CLEAR_PRESSED_TICKS


def _graded_tame(player: Player, state: GameState, team, place, read: float, opponents):
    """The best of the 16 directions he can send a ball under the graded touch (GameState.aerial; constants
    TOUCH_NO_CONTROL_SPEED): each runs on by what he cannot cushion that way (control.pending_jump with
    turn_back_cap). Within his reach it stays his; beyond it the ball is loose and worth where it stops by the better
    of his own race to it (_touch_race, against the race at his feet) and his side's (_second_ball); out of play
    their restart where it goes out (P 0), never through a goal. Returns (option, direction)."""
    from ..constants import CAPTURE_RADIUS, DRIBBLE_FRICTION_COEFF
    from . import control as _control
    from .candidates import _DRIBBLE_ANGLES_16, _touch_race

    dirs = np.array([[math.cos(a), math.sin(a)] for a in _DRIBBLE_ANGLES_16])
    jumps = [_control.pending_jump(player, read, True, dirs[k]) for k in range(len(dirs))]
    L = np.array([_control.roll_distance(j) for j in jumps])
    spots = player.pos[None, :] + dirs * L[:, None]
    race = _touch_race(player, np.r_[1e-3, np.maximum(L, 1e-3)], np.vstack([player.pos[None, :], spots]), opponents)
    here = max(float(race[0]), 1e-9)
    best, best_dir = None, np.zeros(2)
    for k in range(len(dirs)):
        d = dirs[k]
        if L[k] <= CAPTURE_RADIUS:
            c = place(player.pos, 1.0)                     # it stays at his feet
        else:
            f = _exit_fraction(player.pos, d, float(L[k]))
            if f < 1.0:
                out_at = player.pos + d * (float(L[k]) * f)
                if _through_goal(out_at, d):
                    continue
                c = place(np.clip(out_at, 0.0, [PITCH_LENGTH, PITCH_WIDTH]), 0.0)
            else:
                mine = min(1.0, float(race[k + 1]) / here)
                ours = _second_ball(state, team, spots[k], float(jumps[k]) / DRIBBLE_FRICTION_COEFF, player.player_id)
                c = place(spots[k], max(mine, ours))
        if best is None or c.utility > best.utility:
            best, best_dir = c, d
    if best is None:
        return place(player.pos, 0.0), np.zeros(2)
    return best, best_dir


def _exit_fraction(origin: np.ndarray, d: np.ndarray, L: float) -> float:
    """The share of a run of L metres from `origin` along unit `d` before it leaves the pitch (1: it stays on)."""
    end = origin + d * L
    f = 1.0
    for k, hi in ((0, PITCH_LENGTH), (1, PITCH_WIDTH)):
        if d[k] > 1e-12 and float(end[k]) > hi:
            f = min(f, (hi - float(origin[k])) / (d[k] * L))
        elif d[k] < -1e-12 and float(end[k]) < 0.0:
            f = min(f, -float(origin[k]) / (d[k] * L))
    return max(0.0, f)


def _through_goal(out_at: np.ndarray, d: np.ndarray) -> bool:
    """Does a ball leaving the pitch at `out_at` along `d` go in between the posts?"""
    from ..constants import GOAL_BOTTOM_Y, GOAL_TOP_Y

    return (abs(float(d[0])) > 1e-12 and min(abs(float(out_at[0])), abs(float(out_at[0]) - PITCH_LENGTH)) < 1e-6
            and GOAL_BOTTOM_Y <= float(out_at[1]) <= GOAL_TOP_Y)


def _second_ball(state: GameState, team, landing: np.ndarray, flight: float, kicker_id: int) -> float:
    """His estimate that his side wins the ball where it lands: everyone's race to the spot, after the ball."""
    from ..constants import SECOND_BALL_TAU
    ours = [p for p in team.players if p.player_id != kicker_id and p.position != "GK"]
    theirs = [o for o in state.opponents_of(team.team_id)]

    def first(ps):
        if not ps:
            return float("inf")
        t = kinematics.reach_ticks(np.array([p.pos for p in ps]), np.array([p.velocity for p in ps]),
                                   np.array([p.speed for p in ps]), landing[None, :])
        return max(flight, float(np.min(t)))

    s = 1.0 / (1.0 + math.exp((first(ours) - first(theirs)) / SECOND_BALL_TAU))
    read = _mind.cur.SECOND_BALL_READ
    return read * s / (read * s + 1.0 - s)


def _pressed_clearance(player: Player, state: GameState, scored: list[Candidate]) -> Candidate:
    """Near his own goal and pressed: the options as a heading defender weighs them, plus the long clearance."""
    from ..ball_flight import loft_launch
    from ..constants import (CLEAR_DANGER, LONG_CLEAR_ANGLES, LONG_CLEAR_DISTS, LONG_CLEAR_LOFT_DEG,
                             LONG_CLEAR_LOSS_SHARE)
    from .interception import lofted_survival
    team = state.get_team(player.team_id)
    m = _mind.of(team, player)
    own_goal_x = 0.0 if team.direction == 1 else PITCH_LENGTH
    attacking_goal_x = PITCH_LENGTH - own_goal_x
    before = {id(c): c.utility for c in scored}
    outs = _face_options(_clearing_headers(player, state, team, scored), player, False)
    for c in scored:                                     # the charge for losing it here, on both utilities
        c.plain -= before[id(c)] - c.utility
    here = CLEAR_DANGER * threat(player.pos, own_goal_x) * m.LOSS_FEAR
    opponents = state.opponents_of(player.team_id)
    upfield = float(team.direction)
    longs = []
    for angle in LONG_CLEAR_ANGLES:
        a = math.radians(angle)
        way = np.array([math.cos(a) * upfield, math.sin(a)])
        for dist in LONG_CLEAR_DISTS:
            landing = player.pos + way * dist
            landing = np.array([min(PITCH_LENGTH - 10.0, max(10.0, float(landing[0]))),
                                min(PITCH_WIDTH - 4.0, max(4.0, float(landing[1])))])
            launch = loft_launch(float(np.hypot(*(landing - player.pos))), LONG_CLEAR_LOFT_DEG)
            if launch is None:
                continue
            vh, vz0, flight = launch
            c = Candidate(kind="pass", target=landing, speed=vh, friction=BALL_FRICTION_COEFF, vz=vz0,
                          is_clearance=True)
            c.p = lofted_survival(player.pos, landing, vh, vz0, opponents)
            s = _second_ball(state, team, landing, flight, player.player_id)
            win = position_value(landing, attacking_goal_x) * m.PASS_CONTINUATION_DISCOUNT * m.CLEAR_WORTH
            lose = CLEAR_DANGER * LONG_CLEAR_LOSS_SHARE * threat(landing, own_goal_x) * m.LOSS_FEAR
            c.v = win
            c.utility = c.p * (s * win - (1.0 - s) * lose) - (1.0 - c.p) * here
            longs.append(c)
    for c in outs + longs:
        c.plain = c.utility
    options = outs + _face_options(longs, player, False) + scored
    best = _two_stage(options)[0] if PASS_STAGES else max(options, key=lambda c: c.utility)
    if HOOK_CLEAR is not None:
        HOOK_CLEAR(player, state, best, any(best is c for c in longs), any(best is c for c in outs))
    return best


HOOK_CLEAR = None        # fn(player, state, chosen, is_long, is_out): for measurement


# The risky pass in his own third (2026-11-22; scratch/personal/luck). The
# user: "The decision mechanism should include better clearance rules, such as
# kicking the ball out of touchline, or lofting it far ahead, instead of losing
# it to opponent ... simple goals conceded because of stupid decisions can
# dominate the outcomes".
# Measured on 28 traced matches (luck/analyse_release.py): an outfield player
# releases 33 passes a match in his own third; the 14 of them the engine itself
# rates below 0.70 cost 0.06 expected goals against each (0.09 below 0.50),
# those at 0.70 or above 0.012, a clearance 0.017 -- and nothing in the plain
# utility P x V x C charges a pass for where it is lost. 38 of 106 goals in 48
# matches followed a ball lost in the loser's own third.
# So: within OWN_CLEAR_RANGE_M of his own goal line, a pass he rates below
# OWN_CLEAR_MIN_P is not played; he clears instead -- lofted long upfield, or
# into touch -- the best of them by the clearance's own reckoning
# (_pressed_clearance's). First time too, where FEET_CLEAR never applied.
# OWN_CLEAR_TEAM: None off (default), "all", or the team_id of the one side
# that plays by it (head-to-head tests set it per match). FB_OWN_CLEAR=all|1|2.
_own_clear_env = __import__("os").environ.get("FB_OWN_CLEAR", "0")
OWN_CLEAR_TEAM = None if _own_clear_env == "0" else ("all" if _own_clear_env == "all" else int(_own_clear_env))
OWN_CLEAR_RANGE_M = 35.0
OWN_CLEAR_MIN_P = 0.70
OWN_CLEAR_COUNTS = {"weighed": 0, "long": 0, "out": 0, "none": 0}


def _own_third_clearance(best: Candidate, player: Player, state: GameState) -> "Candidate | None":
    """The clearance he plays instead of `best`, a pass too risky for where he is; None to play `best`."""
    team = state.get_team(player.team_id)
    own_goal_x = 0.0 if team.direction == 1 else PITCH_LENGTH
    if abs(float(player.pos[0]) - own_goal_x) > OWN_CLEAR_RANGE_M or best.p >= OWN_CLEAR_MIN_P:
        return None
    if getattr(state.ball, "restart_taker_id", None) == player.player_id:
        return None                              # a throw-in or a kick from a restart is not cleared
    from ..ball_flight import loft_launch
    from ..constants import (CLEAR_DANGER, CLEAR_RESTART_SHARE, LONG_CLEAR_ANGLES, LONG_CLEAR_DISTS,
                             LONG_CLEAR_LOFT_DEG, LONG_CLEAR_LOSS_SHARE, PASS_SPEED_MAX)
    from .interception import lofted_survival
    OWN_CLEAR_COUNTS["weighed"] += 1
    m = _mind.of(team, player)
    attacking_goal_x = PITCH_LENGTH - own_goal_x
    here = CLEAR_DANGER * threat(player.pos, own_goal_x) * m.LOSS_FEAR
    opponents = state.opponents_of(player.team_id)
    upfield = float(team.direction)
    options = []
    for angle in LONG_CLEAR_ANGLES:
        a = math.radians(angle)
        way = np.array([math.cos(a) * upfield, math.sin(a)])
        for dist in LONG_CLEAR_DISTS:
            landing = player.pos + way * dist
            landing = np.array([min(PITCH_LENGTH - 10.0, max(10.0, float(landing[0]))),
                                min(PITCH_WIDTH - 4.0, max(4.0, float(landing[1])))])
            launch = loft_launch(float(np.hypot(*(landing - player.pos))), LONG_CLEAR_LOFT_DEG)
            if launch is None:
                continue
            vh, vz0, flight = launch
            c = Candidate(kind="pass", target=landing, speed=vh, friction=BALL_FRICTION_COEFF, vz=vz0,
                          is_clearance=True)
            c.p = lofted_survival(player.pos, landing, vh, vz0, opponents)
            s = _second_ball(state, team, landing, flight, player.player_id)
            win = position_value(landing, attacking_goal_x) * m.PASS_CONTINUATION_DISCOUNT * m.CLEAR_WORTH
            lose = CLEAR_DANGER * LONG_CLEAR_LOSS_SHARE * threat(landing, own_goal_x) * m.LOSS_FEAR
            c.v = win
            c.utility = c.p * (s * win - (1.0 - s) * lose) - (1.0 - c.p) * here
            options.append(c)
    n_long = len(options)
    # Into touch, a little upfield, on his own side of the pitch.
    x, y = float(player.pos[0]), float(player.pos[1])
    side = -1.0 if y < PITCH_WIDTH / 2.0 else 1.0
    line_y = 0.0 if side < 0 else PITCH_WIDTH
    target = np.array([x + 10.0 * upfield, line_y + 2.0 * side])
    if not _into_own_goal(player.pos, target, own_goal_x):
        c = Candidate(kind="pass", target=target, speed=PASS_SPEED_MAX, friction=BALL_FRICTION_COEFF,
                      is_clearance=True)
        c.p = route_survival(player.pos, target, c.speed, c.friction, opponents)
        restart = (m.RESTART_FEAR * CLEAR_RESTART_SHARE * CLEAR_DANGER
                   * threat(np.array([x + 10.0 * upfield, line_y]), own_goal_x))
        c.utility = -(c.p * restart + (1.0 - c.p) * here)
        options.append(c)
    longs = {id(c) for c in options[:n_long]}
    # First time he cannot turn for it (_face_options drops those).
    options = _face_options(options, player, player.first_touch_speed > 0.0)
    if not options:
        OWN_CLEAR_COUNTS["none"] += 1
        return None
    for c in options:
        c.plain = c.utility
    chosen = max(options, key=lambda c: c.utility)
    OWN_CLEAR_COUNTS["long" if id(chosen) in longs else "out"] += 1
    return chosen


# A clearance never goes through his own goal mouth (FB_CLEAR_GOAL_GUARD).
# Found 2026-11-13: the head-away clearance (HEAD_AWAY) is aimed along his
# facing, and a defender running back toward his own goal faces it; its
# target behind his goal line was valued as their restart (a corner), so he
# headed crosses into his own net at full pace -- every own goal traced in
# 42 halves. Off: as before.
CLEAR_GOAL_GUARD = __import__("os").environ.get("FB_CLEAR_GOAL_GUARD", "1") != "0"
CLEAR_GOAL_MARGIN_M = 1.0


def _into_own_goal(origin: np.ndarray, target: np.ndarray, own_goal_x: float) -> bool:
    """Does the straight line from `origin` to `target` cross his own goal
    line between the posts (CLEAR_GOAL_MARGIN_M outside them too)?"""
    if not CLEAR_GOAL_GUARD:
        return False
    from ..constants import GOAL_BOTTOM_Y, GOAL_TOP_Y
    dx = float(target[0]) - float(origin[0])
    if abs(dx) < 1e-9:
        return False
    t = (own_goal_x - float(origin[0])) / dx
    if not 0.0 <= t <= 1.0:
        return False
    y = float(origin[1]) + t * (float(target[1]) - float(origin[1]))
    return GOAL_TOP_Y - CLEAR_GOAL_MARGIN_M <= y <= GOAL_BOTTOM_Y + CLEAR_GOAL_MARGIN_M


def _clearing_headers(
    player: Player, state: GameState, team, options: list[Candidate]
) -> list[Candidate]:
    """A defender's header in his own half: head it on, or put it out.

    Charges every header option for where the ball ends up (CLEAR_DANGER): a
    header that is lost costs the danger of their ball where he stands, and
    a clearance costs a share of the danger of their restart. Adds the two
    clearances -- into touch a little upfield, and behind for a corner when
    he is close to his own goal line -- scored on that cost alone. Nothing
    changes for a header in the opponents' half.
    """
    from ..constants import (
        CLEAR_CORNER_RANGE,
        CLEAR_DANGER,
        CLEAR_RESTART_SHARE,
        PASS_SPEED_MAX,
    )

    own_goal_x = 0.0 if team.direction == 1 else PITCH_LENGTH
    own_up = abs(float(player.pos[0]) - own_goal_x)
    if own_up > PITCH_LENGTH / 2.0:
        return []
    attacking_goal_x = PITCH_LENGTH - own_goal_x
    if _vm.on(player.team_id):
        # On the map: their ball at a point is worth loss_cost there; the
        # options already carry it (_set_utility).
        def danger(at):
            if _vm.NET_MODE:
                return -_vm.net_lost(at, attacking_goal_x) / CLEAR_DANGER
            return _vm.loss_cost(at, attacking_goal_x) / CLEAR_DANGER
        here = CLEAR_DANGER * danger(player.pos)
    else:
        def danger(at):
            return threat(at, own_goal_x)
        here = CLEAR_DANGER * threat(player.pos, own_goal_x) * _mind.of(team, player).LOSS_FEAR
        for c in options:
            c.utility -= (1.0 - c.p) * here

    x, y = float(player.pos[0]), float(player.pos[1])
    side = -1.0 if y < PITCH_WIDTH / 2.0 else 1.0
    line_y = 0.0 if side < 0 else PITCH_WIDTH
    upfield = float(team.direction)
    outs = [(np.array([x + 10.0 * upfield, line_y + 2.0 * side]),
             np.array([x + 10.0 * upfield, line_y]))]
    if own_up <= CLEAR_CORNER_RANGE:
        outs.append((np.array([own_goal_x - 2.0 * upfield, PITCH_WIDTH / 2.0 + 18.0 * side]),
                     np.array([own_goal_x, line_y])))
    # What their restart costs, as he fears it (restart_fear): a corner at its
    # measured danger (CORNER_DANGER), a throw-in at its share of the danger
    # where it is taken.
    from ..constants import CORNER_DANGER
    fear = _mind.of(team, player).RESTART_FEAR

    def restart_cost(at):
        if CORNER_PRICE and abs(float(at[0]) - own_goal_x) < 1e-6:
            return fear * CLEAR_DANGER * CORNER_DANGER
        return fear * CLEAR_RESTART_SHARE * CLEAR_DANGER * danger(at)
    opponents = state.opponents_of(player.team_id)
    out = []
    from . import control as _hctl
    aerial = _hctl.heads_it(player, state)

    def head_speed(target):
        """PASS_SPEED_MAX, or under the aerial physics the most his head gives it that way."""
        return min(PASS_SPEED_MAX, _hctl.header_pace(player, target - player.pos)) if aerial else PASS_SPEED_MAX

    def head_reach(speed):
        return _hctl.head_reach(speed, player.first_touch_height, BALL_FRICTION_COEFF)
    if HEAD_AWAY and kinematics.FACING and player.facing is not None:
        from ..constants import HEAD_AWAY_LOSS_SHARE, HEAD_AWAY_M
        target = player.pos + player.facing * HEAD_AWAY_M
        speed = head_speed(target)
        if aerial:
            # As far as his head sends it, no further.
            target = player.pos + player.facing * min(HEAD_AWAY_M, head_reach(speed))
        inside = 0.0 <= target[0] <= PITCH_LENGTH and 0.0 <= target[1] <= PITCH_WIDTH
        c = Candidate(kind="pass", target=target, speed=speed,
                      friction=BALL_FRICTION_COEFF, is_clearance=True)
        c.p = route_survival(player.pos, target, c.speed, c.friction, opponents)
        # Loose where it lands, or their restart if it goes out on the way.
        if inside:
            landing = CLEAR_DANGER * HEAD_AWAY_LOSS_SHARE * danger(target)
        else:
            out_at = np.clip(target, 0.0, [PITCH_LENGTH, PITCH_WIDTH])
            if (own_goal_x == 0.0 and target[0] < 0.0) or (own_goal_x == PITCH_LENGTH and target[0] > PITCH_LENGTH):
                out_at = np.array([own_goal_x, out_at[1]])          # over our goal line: a corner
            landing = restart_cost(out_at)
        c.utility = -(c.p * landing + (1.0 - c.p) * here)
        if not _into_own_goal(player.pos, target, own_goal_x):
            out.append(c)
    for target, restart in outs:
        if _into_own_goal(player.pos, target, own_goal_x):
            continue
        speed = head_speed(target)
        if aerial and head_reach(speed) < distance(player.pos, target):
            continue                                   # his head cannot put it out from here
        c = Candidate(kind="pass", target=target, speed=speed,
                      friction=BALL_FRICTION_COEFF, is_clearance=True)
        c.p = route_survival(player.pos, target, c.speed, c.friction, opponents)
        c.utility = -(c.p * restart_cost(restart) + (1.0 - c.p) * here)
        out.append(c)
    return out


def _kick_velocity(c: Candidate, player: Player) -> np.ndarray:
    """The ball's velocity off his foot for option `c`: at its target, a bent
    shot started off its line by its bend."""
    velocity = normalize(c.target - player.pos) * c.speed
    if c.curl != 0.0:
        velocity = turned(velocity, bend_start(c.curl, air_ticks(c.speed, distance(c.target, player.pos))))
    return velocity


def _face_options(candidates: list[Candidate], player: Player, first_time: bool) -> list[Candidate]:
    """Each pass and shot's turn (kinematics.FACING): the ticks before he can
    strike it from where he faces. A ball played first time cannot wait for a
    turn, so those options go."""
    if not kinematics.FACING or player.facing is None:
        return candidates
    speed = float(np.hypot(player.velocity[0], player.velocity[1]))
    out = []
    for c in candidates:
        if c.kind in ("pass", "shot") and c.speed > 0.0:
            c.turn = kinematics.kick_turn_ticks(player.facing, _kick_velocity(c, player), speed, player.speed)
            if first_time and c.turn > 0.0:
                continue
        out.append(c)
    return out


def _action_from(best: Candidate, player: Player, state: GameState) -> OnBallAction:
    """The action that plays the chosen candidate."""
    _HOLD_NOW["pick"] = best
    if (OWN_CLEAR_TEAM is not None and best.kind == "pass" and not best.is_clearance
            and player.position != "GK" and (OWN_CLEAR_TEAM == "all" or OWN_CLEAR_TEAM == player.team_id)):
        cleared = _own_third_clearance(best, player, state)
        if cleared is not None:
            best = cleared
    # Holding is judged on the same scale as everything else, so there is no
    # absolute floor to clear. An absolute floor deadlocks a defender pinned in
    # his own corner: every option there is legitimately worth very little, and
    # a fixed threshold would reject them all and freeze him on the ball
    # forever. The only question that matters is whether acting beats waiting.
    if best.kind == "hold":
        return OnBallAction(
            "hold", np.zeros(2), None, None, move=_shield_step(player, state)
        )

    direction = normalize(best.target - player.pos)
    if float(np.linalg.norm(direction)) < 1e-9:
        return OnBallAction("hold", np.zeros(2), None, None)
    if (kinematics.GRIP and not _pace.PACE and best.kind == "dribble"
            and _may_idle(best, player, state)):
        # Nobody to pass to, nobody near, nowhere much to go: walk it, ball at
        # his feet, while the others move -- the same direction, at a walk.
        return OnBallAction("hold", np.zeros(2), None, None,
                            move=direction * player.speed * IDLE_PACE_SHARE)

    velocity = _kick_velocity(best, player)
    if best.turn > 0.0 and best.kind in ("pass", "shot"):
        # Outside his kick cone: turn with the ball first; the decision is
        # taken again next tick, from his new facing.
        return OnBallAction("hold", np.zeros(2), None, None, face=normalize(velocity),
                            aim=aim_of(best))
    if best.kind == "pass" and best.is_runway:
        return OnBallAction(
            "pass", velocity, best.target.copy(), best.recipient_id,
            best.signal_runners, receiver_id=best.recipient_id, vz=best.vz,
            is_cross=best.is_cross,
            learn=((best.learn_cell, best.raw_p, best.raw_v, best.learn_through,
                    _learning.alternative(best, player, state))
                   if best.learn_cell is not None else None),
        )
    return OnBallAction(best.kind, velocity, None, None,
                        receiver_id=best.recipient_id if best.kind == "pass" else None,
                        pass_point=best.target.copy() if best.kind == "pass" else None,
                        touch=distance(best.target, player.pos) if best.kind == "dribble" else None,
                        vz=best.vz, curl=best.curl, is_cross=best.is_cross)


def _cross_strike(cand: Candidate, passer: Player, state: GameState, goal: np.ndarray) -> float:
    """How well the man on the end of a cross can hit it first time at goal
    (control.planned_first_time_quality), the user's note 2026-11-05: a ball
    pulled back from the byline comes at him from where he shoots and is hit
    cleanly; one from behind him, worst in the air, is not. The same quality
    scales his shot's P when it reaches him (_first_touch_decision). 1 with
    FB_STRIKE_DIRECTION off or no receiver."""
    from .control import STRIKE_DIRECTION, planned_first_time_quality

    if not STRIKE_DIRECTION or cand.recipient_id is None:
        return 1.0
    receiver = state.get_player(cand.recipient_id)
    way = cand.target - passer.pos
    dist = float(np.hypot(way[0], way[1]))
    if receiver is None or dist < 1e-9:
        return 1.0
    if cand.vz > 0.0:
        pace = air_pace(cand.speed, air_ticks(cand.speed, dist))
    else:
        pace = max(0.0, cand.speed - cand.friction * travel_ticks(cand.speed, cand.friction, dist))
    _m = _mind.of(state.get_team(passer.team_id), passer)     # the crosser's estimate of the finish
    q = planned_first_time_quality(receiver, way / dist * pace, goal - cand.target, cand.vz > 0.0,
                                   _m.CROSS_JUDGE_PACE, _m.CROSS_JUDGE_BLIND)
    if getattr(state, "aerial", False) and cand.vz > 0.0:
        q *= _header_worth(cand, receiver, way / dist * pace, goal, state.opponents_of(passer.team_id))
    return q


def _header_worth(cand: Candidate, receiver: Player, incoming, goal: np.ndarray, opponents) -> float:
    """What a lofted cross's finish is worth as a header (GameState.aerial): the
    chance a header at the pace this cross gives it (control.planned_header_pace:
    the cross's pace on arrival and the receiver's run) gets past the keeper and
    the defenders, against a shot struck at SHOT_SPEED from the same spot -- the
    finish the rest of the cross's value assumes. 0 when not even that would."""
    from .control import planned_header_pace

    full = route_survival(cand.target, goal, SHOT_SPEED, SHOT_FRICTION_COEFF, opponents, is_shot=True)
    if full <= 1e-9:
        return 0.0
    pace = planned_header_pace(incoming, receiver.velocity, goal - cand.target)
    return min(1.0, route_survival(cand.target, goal, pace, SHOT_FRICTION_COEFF, opponents, is_shot=True) / full)


def _finisher_freedom(cand: Candidate, state: GameState, opponents: list[Player]) -> float:
    """How free the man on the end of a cross is: how much sooner he gets to
    the spot than the nearest defender (CROSS_FREE_TAU, CROSS_FREE_FLOOR).
    Whether a defender cuts the ball out on the way is the reception race's
    business; this is the time he has once it is his -- a header a defender
    meets at the same moment is rarely a goal, one alone at the far post is."""
    if cand.recipient_id is None or not opponents:
        return 1.0
    receiver = state.get_player(cand.recipient_id)
    t_recv = float(reach_ticks(receiver.pos, receiver.velocity, receiver.speed,
                               cand.target, control_radius(receiver), facing=kinematics.face_of(receiver)))
    P = np.array([o.pos for o in opponents])
    V = np.array([o.velocity for o in opponents])
    tops = np.array([o.speed for o in opponents])
    ctrl = np.array([control_radius(o) for o in opponents])
    t_def = float(np.min(reach_ticks(P, V, tops, cand.target[None, :], ctrl,
                                     facing=kinematics.faces_of(opponents))))
    spare = max(0.0, t_def - t_recv)
    floor, tau = _mind.cur.CROSS_FREE_FLOOR, _mind.cur.CROSS_FREE_TAU
    return floor + (1.0 - floor) * (1.0 - math.exp(-spare / tau))


def _cross_taste(cand: Candidate, player: Player, team) -> float:
    """His mind's taste in crosses, a multiplier on a cross's worth (1.0 with
    the engine's mind): a ball along the ground or a floated one against a
    whipped one, a cross from nearer the goal line against an early one, and
    his belief in the box spot it goes to."""
    from .off_ball import box_spot_weight
    m = _mind.of(team, player)
    f = 1.0
    if cand.vz > 0.0:
        if m.CROSS_FLOAT_WORTH != 1.0:
            angle = math.degrees(math.atan2(cand.vz, max(cand.speed, 1e-9)))
            t = (angle - m.CROSS_WHIP_DEG) / max(m.CROSS_FLOAT_DEG - m.CROSS_WHIP_DEG, 1e-9)
            f *= m.CROSS_FLOAT_WORTH ** min(1.0, max(0.0, t))
    else:
        f *= m.CROSS_LOW_WORTH
    if m.CROSS_BYLINE_PULL != 0.0:
        up = float(player.pos[0]) if team.direction == 1 else PITCH_LENGTH - float(player.pos[0])
        t = (up - m.CROSS_FROM) / max(PITCH_LENGTH - m.CROSS_FROM, 1e-9)
        f *= max(0.1, 1.0 + m.CROSS_BYLINE_PULL * min(1.0, max(0.0, t)))
    return f * box_spot_weight(cand.target, team, float(player.pos[1]), m)


def _may_idle(best: Candidate, player: Player, state: GameState) -> bool:
    """He may slow down and wait: his best option is a dribble that gains
    little, no opponent can reach him soon, and he has not idled too long.
    A dribble that gains ground -- a break into space -- is never slowed."""
    from .value import position_value

    if player.position == "GK" or player.hold_ticks >= IDLE_MAX_TICKS:
        return False
    team = state.get_team(player.team_id)
    goal_x = PITCH_LENGTH if team.direction == 1 else 0.0
    here = position_value(player.pos, goal_x)
    if position_value(best.target, goal_x) > here + IDLE_GAIN_MAX * max(here, 1e-6):
        return False
    reach = control_radius(player)
    for opp in state.opponents_of(player.team_id):
        if distance(opp.pos, player.pos) < IDLE_MIN_GAP:
            return False
        if float(reach_ticks(opp.pos, opp.velocity, opp.speed, player.pos, reach)) < IDLE_FREE_TICKS:
            return False
    return True


_RECEPTION_TICKS = np.arange(1.0, RECEPTION_HORIZON_TICKS + 1.0, 2.0)


def _shield_step(player: Player, state: GameState) -> np.ndarray:
    """The carrier's step while holding: shield, do not freeze.

    A shielding player turns his back to the presser and drifts away from him,
    keeping the ball alive while he waits for a pass to open. Standing dead
    still looked like freezing and gave the presser a stationary target.

    Away from every opponent close enough to contest, weighted by closeness,
    and steered in off the touchline so shielding never walks him out of play.
    Recomputed each tick, so he turns as the presser circles him.
    """
    push = np.zeros(2)
    for o in state.opponents_of(player.team_id):
        d = player.pos - o.pos
        n = float(np.linalg.norm(d))
        if 1e-6 < n <= SHIELD_AWARENESS:
            push += d / (n * n)
    # Keep off the touchlines and goal lines.
    x, y = float(player.pos[0]), float(player.pos[1])
    edge = SHIELD_EDGE_MARGIN
    if y < edge:
        push[1] += (edge - y) / edge
    elif y > PITCH_WIDTH - edge:
        push[1] -= (y - (PITCH_WIDTH - edge)) / edge
    if x < edge:
        push[0] += (edge - x) / edge
    elif x > PITCH_LENGTH - edge:
        push[0] -= (x - (PITCH_LENGTH - edge)) / edge
    n = float(np.linalg.norm(push))
    if n < 1e-9:
        return np.zeros(2)
    return push / n * player.speed * SHIELD_SPEED_FRACTION


def _reception_probability(
    cand: Candidate,
    passer: Player,
    state: GameState,
    opponents: list[Player],
) -> float:
    """P(the intended receiver, not an opponent, is first to the MOVING ball).

    The old version raced receiver and opponents to the target POINT and never
    looked at the ball: it computed the ball's arrival time and then ignored
    it. So pace had no effect on whether the passer expected his man to collect
    it -- a ball struck far too hard for a late receiver scored exactly like a
    well-weighted one, and 21% of passes lost under pressure were lost PAST the
    target, run through to whoever stood behind.

    Now the ball is followed along its real path, past the target too, until it
    stops or leaves the pitch, and each player's earliest reachable moment on
    that path is found. Too fast, and the receiver's first touch slides further
    down the line, where an opponent may already be. Too slow, and an opponent
    steps in front. The pace the argmax prefers is the one that wins this race.

    The early part of the path is left to route_survival (the lane); this is the
    contest for the ball as it arrives and runs on.
    """
    if cand.recipient_id is None:
        return 1.0
    try:
        receiver = state.get_player(cand.recipient_id)
    except KeyError:
        return 0.0

    origin = passer.pos
    offset = cand.target - origin
    dist = float(np.linalg.norm(offset))
    if dist < 1e-9 or cand.speed <= 1e-9:
        return 0.0
    direction = offset / dist

    # Ball position at each sampled tick under constant deceleration; it stops
    # (and stays) once its speed is spent.
    t = _RECEPTION_TICKS
    reach_out = reach_gk = None
    if cand.vz > 0.0:
        # Lofted: the real flight, landing and bounces. Where it is still
        # above a player's reach he cannot meet it there.
        path, hs = trajectory(origin, direction * cand.speed, 0.0, cand.vz,
                              cand.friction, int(t[-1]))
        idx = t.astype(int) - 1
        pts = path[idx]
        reach_out = within_reach(0.0, hs, HEADER_HEIGHT)[idx]
        reach_gk = (hs <= GK_REACH_HEIGHT)[idx]
        along = (pts - origin) @ direction
    else:
        stop = cand.speed / max(cand.friction, 1e-12)
        tt = np.minimum(t, stop)
        along = cand.speed * tt - cand.friction * tt * (tt + 1.0) / 2.0
        pts = origin + np.outer(along, direction)

    # Only the arrival and run-on: the flight before it is route_survival's.
    on_pitch = (
        (pts[:, 0] >= 0.0) & (pts[:, 0] <= PITCH_LENGTH)
        & (pts[:, 1] >= 0.0) & (pts[:, 1] <= PITCH_WIDTH)
    )
    mask = (along >= RECEPTION_FROM_FRACTION * dist) & on_pitch
    if not mask.any():
        return 0.0
    # The line races him too (LINE_RACE): it has the ball the tick the ball
    # crosses it. Without it a ball he could only catch a stride before the
    # touchline scored as safe as one at his feet, so long as no opponent was
    # near -- and ran out in front of him.
    t_line = float("inf")
    if LINE_RACE:
        gone = np.nonzero(~on_pitch & (along > 0.0))[0]
        if gone.size:
            t_line = float(t[gone[0]]) + cand.turn
    t, pts = t[mask], pts[mask]
    if reach_out is not None:
        reach_out, reach_gk = reach_out[mask], reach_gk[mask]

    # The ball leaves his foot only once he has turned (Candidate.turn), so
    # everyone has that much longer to get to it.
    t = t + cand.turn

    def earliest(player: Player) -> float:
        # Reach is in METRES, not a grace in ticks. The old 6-tick grace let a
        # receiver arrive after the ball and still "collect" it, which was true
        # of the feeble passes it was tuned for; at realistic pace a ball covers
        # ~3 m in 6 ticks and is gone -- that fiction is why passes kept being
        # lost PAST the receiver. A player can stretch to a ball passing within
        # his control radius, and no further. Same rule for both sides.
        if kinematics.INERTIA:
            # From his actual motion: a receiver standing still needs time to
            # get going, one already running the wrong way must stop first.
            need = reach_ticks(player.pos, player.velocity, player.speed, pts,
                               control_radius(player), facing=kinematics.face_of(player))
        else:
            gap = np.hypot(pts[:, 0] - player.pos[0], pts[:, 1] - player.pos[1])
            need = np.maximum(0.0, gap - control_radius(player)) / max(player.speed, 1e-9)
        ok = need <= t
        if reach_out is not None:
            ok &= reach_gk if player.position == "GK" else reach_out
        return float(t[ok.argmax()]) if ok.any() else float("inf")

    if (RECEPTION_RUST and kinematics.INERTIA and kinematics.GRIP and opponents and kinematics._rust is not None
            and hasattr(kinematics._rust, "reception_race")):
        # The whole race in Rust (fb_core reception_race): each man stops at his first hit -- the same two times.
        if not kinematics._grip_flat:
            kinematics.grip_table()
        rf = kinematics.face_of(receiver)
        F = kinematics.faces_of(opponents)
        t_receiver, t_opponent = kinematics._rust.reception_race(
            np.ascontiguousarray(pts, dtype=float), np.ascontiguousarray(t, dtype=float),
            None if reach_out is None else np.ascontiguousarray(reach_out, dtype=bool),
            None if reach_gk is None else np.ascontiguousarray(reach_gk, dtype=bool),
            [float(receiver.pos[0]), float(receiver.pos[1]), float(receiver.velocity[0]), float(receiver.velocity[1]),
             float(receiver.speed)], float(control_radius(receiver)),
            None if rf is None else (float(rf[0]), float(rf[1])), receiver.position == "GK",
            np.array([o.pos for o in opponents], dtype=float), np.array([o.velocity for o in opponents], dtype=float),
            np.array([o.speed for o in opponents], dtype=float),
            np.array([control_radius(o) for o in opponents], dtype=float),
            None if F is None else np.ascontiguousarray(F, dtype=float), [o.position == "GK" for o in opponents], True)
        if t_receiver == float("inf"):
            return 0.0
        t_opponent = min(t_opponent, t_line)
        if t_opponent == float("inf"):
            return 1.0
        return 1.0 / (1.0 + math.exp(-(t_opponent - t_receiver) / RECEPTION_TAU))
    t_receiver = earliest(receiver)
    if t_receiver == float("inf"):
        return 0.0   # he never gets to it before it stops or goes out
    if kinematics.INERTIA and opponents:
        # The same race for every opponent in one call: one at a time it was
        # the cost of a pass decision under inertia (~12k calls / 300 ticks).
        P = np.array([o.pos for o in opponents])
        V = np.array([o.velocity for o in opponents])
        tops = np.array([o.speed for o in opponents])
        ctrl = np.array([control_radius(o) for o in opponents])
        F = kinematics.faces_of(opponents)
        need = reach_ticks(P[None, :, :], V[None, :, :], tops[None, :], pts[:, None, :], ctrl[None, :],
                           facing=None if F is None else F[None, :, :])
        ok = need <= t[:, None]                                   # (points, opponents)
        if reach_out is not None:
            is_gk = np.array([o.position == "GK" for o in opponents])
            ok &= np.where(is_gk[None, :], reach_gk[:, None], reach_out[:, None])
        hit = ok.any(axis=0)
        first = np.where(hit, t[ok.argmax(axis=0)], np.inf)
        t_opponent = float(first.min())
    else:
        t_opponent = min((earliest(o) for o in opponents), default=float("inf"))
    t_opponent = min(t_opponent, t_line)
    if t_opponent == float("inf"):
        return 1.0
    return 1.0 / (1.0 + math.exp(-(t_opponent - t_receiver) / RECEPTION_TAU))


def _race_pass(cand: Candidate, state: GameState, team_id: int) -> bool:
    """Is this option judged by the new pass decision (GameState.pass_race; not for the side that plays the old one,
    pass_race_old_team)? A pass to a team-mate: not a cross, not a clearance."""
    return (pass_race_on(state, team_id) and cand.kind == "pass" and cand.recipient_id is not None
            and not cand.is_cross and not cand.is_clearance)


def _intercept_guess() -> float:
    """The passer's guess that a defender who can get to the ball first goes for it (mind: intercept_guess; the
    engine's PASS_RACE_GUESS), a chance."""
    from ..constants import PASS_RACE_GUESS
    return min(1.0, max(0.0, float(getattr(_mind.cur, "PASS_RACE_GUESS", PASS_RACE_GUESS))))


def _pass_race(cand: Candidate, passer: Player, state: GameState, opponents: list[Player]) -> dict:
    """The new pass decision's chance (GameState.pass_race, 2026-12-05, Workplan 10.30; the user: lane and
    reception "seem to conflate intercepting defenders in two separate settings").

    ONE race along the whole path of the ball, from the foot until it stops or leaves the pitch: for the receiver
    and for every opponent, the earliest moment he can reach it (the reception race's own rule: from how he is
    moving, within his reach, and in the air only where it is low enough), from PASS_RACE_FROM_TICK -- in the tick
    before it an opponent can only block it (physics.STRIKE_REACT_TICKS). Nobody is counted twice: there is no lane
    and no second race.

    The receiver goes to the point the pass was played to and takes it there, unless an opponent can get to the
    path first; then he meets it at the earliest point he can (PASS_RACE_RECEIVER_POINT; off_ball._timed_run and
    _comes_to_ball). The physics is the race; the guess is the passer's, about the defenders: each one goes for it
    with g (_intercept_guess), one after another (a product), weighed by his best lateness to the ball before the
    receiver has it, so a man who just misses still counts (PASS_RACE_LATE); a body already in the way of a ball on
    the ground, or a presser in front of the foot, blocks it (PASS_RACE_BODY: the old lane's rules). The receiver
    always goes (every pass is his in this game: game_loop sets intended_receiver_id). The dice: the soft margin
    PASS_RACE_TAU / PASS_RACE_SHIFT and the clean pass's own failure PASS_RACE_BASE. The line goes for every ball
    (g = 1). Fitted and judged: constants PASS_RACE_*.

    {p, t_r, spot, dir, t_opp, t_line}: the chance, the tick he gets it, where, the ball's direction there, each
    opponent's first tick (those who can reach it in time to matter) and the tick it leaves the pitch."""
    if cand.race_info is not None:
        return cand.race_info
    from ..constants import (PASS_RACE_BASE, PASS_RACE_FROM_TICK, PASS_RACE_SHIFT, PASS_RACE_TAU,
                             RECEPTION_HORIZON_TICKS)
    out = {"p": 0.0, "t_r": float("inf"), "spot": cand.target.copy(), "dir": np.zeros(2), "t_opp": [],
           "t_line": float("inf")}
    cand.race_info = out
    try:
        receiver = state.get_player(cand.recipient_id)
    except KeyError:
        return out
    origin = passer.pos
    offset = cand.target - origin
    dist = float(np.linalg.norm(offset))
    if dist < 1e-9 or cand.speed <= 1e-9:
        return out
    direction = offset / dist
    out["dir"] = direction
    t = np.arange(PASS_RACE_FROM_TICK, RECEPTION_HORIZON_TICKS + 1.0, 1.0)
    reach_out = reach_gk = None
    if cand.vz > 0.0:
        path, hs = trajectory(origin, direction * cand.speed, 0.0, cand.vz, cand.friction, int(t[-1]))
        idx = t.astype(int) - 1
        pts = path[idx]
        reach_out = within_reach(0.0, hs, HEADER_HEIGHT)[idx]
        reach_gk = (hs <= GK_REACH_HEIGHT)[idx]
        along = (pts - origin) @ direction
    else:
        stop = cand.speed / max(cand.friction, 1e-12)
        tt = np.minimum(t, stop)
        along = cand.speed * tt - cand.friction * tt * (tt + 1.0) / 2.0
        pts = origin + np.outer(along, direction)
    on_pitch = ((pts[:, 0] >= 0.0) & (pts[:, 0] <= PITCH_LENGTH) & (pts[:, 1] >= 0.0) & (pts[:, 1] <= PITCH_WIDTH))
    gone = np.nonzero(~on_pitch)[0]
    t_line = float(t[gone[0]]) + cand.turn if gone.size else float("inf")
    out["t_line"] = t_line
    n = int(gone[0]) if gone.size else len(t)
    if n == 0:
        return out
    t, pts = t[:n] + cand.turn, pts[:n]
    if reach_out is not None:
        reach_out, reach_gk = reach_out[:n], reach_gk[:n]
    from ..constants import (BLOCK_RADIUS, BLOCKED_LANE_RISK, BLOCKING_BODY_RADIUS, BLOCKING_MIN_ALONG,
                             PASS_RACE_BODY, PASS_RACE_LATE, PASS_RACE_RECEIVER_POINT, PRESSER_BLOCK_ANGLE_DEG,
                             PRESSER_BLOCK_RANGE)
    need = reach_ticks(receiver.pos, receiver.velocity, receiver.speed, pts, control_radius(receiver),
                       facing=kinematics.face_of(receiver))
    ok = need <= t
    if reach_out is not None:
        ok &= reach_gk if receiver.position == "GK" else reach_out
    if not ok.any():
        return out
    i_r = int(ok.argmax())
    # Every opponent's reach of every point of the path (inf where the ball is too high for him).
    nd = None
    if opponents:
        P = np.array([o.pos for o in opponents])
        V = np.array([o.velocity for o in opponents])
        tops = np.array([o.speed for o in opponents])
        ctrl = np.array([control_radius(o) for o in opponents])
        F = kinematics.faces_of(opponents)
        nd = np.array(reach_ticks(P[None, :, :], V[None, :, :], tops[None, :], pts[:, None, :], ctrl[None, :],
                                  facing=None if F is None else F[None, :, :]), dtype=float)
        if reach_out is not None:
            is_gk = np.array([o.position == "GK" for o in opponents])
            nd = np.where(np.where(is_gk[None, :], reach_gk[:, None], reach_out[:, None]), nd, np.inf)
    if PASS_RACE_RECEIVER_POINT:
        # The receiver does not cut across to the nearest point of the path: unless an opponent can get to the
        # path first (off_ball._comes_to_ball), he runs to the point it was played to (off_ball._timed_run) and
        # takes it there -- or, late, wherever he catches it beyond. Measured (2026-12-05): with the nearest point
        # always, passes into a run that the race called clear were lost 22% of the time, the ball rolling 2-3 m
        # past a receiver who never stepped across to it.
        past = np.nonzero(along[:n] >= dist - 1e-6)[0]
        i_t = int(past[0]) if past.size else n - 1
        contested = nd is not None and bool((nd[:i_t + 1] <= t[:i_t + 1, None]).any())
        if not contested:
            later = np.nonzero(ok[i_t:])[0]
            if later.size:
                i_r = i_t + int(later[0])
    t_r = float(t[i_r])
    out["t_r"], out["spot"] = t_r, pts[i_r].copy()
    sig = lambda z: 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))      # noqa: E731
    p = 1.0 - PASS_RACE_BASE
    if nd is not None:
        g = _intercept_guess()
        spot = pts[i_r]
        seg = spot - origin
        seg_len = float(np.linalg.norm(seg))
        u = seg / seg_len if seg_len > 1e-9 else direction
        cos_presser = math.cos(math.radians(PRESSER_BLOCK_ANGLE_DEG))
        hit = nd <= t[:, None]
        for j, opp in enumerate(opponents):
            if PASS_RACE_LATE:
                # His best lateness to the ball before the receiver has it (ticks; below 0: in time). A man who just
                # misses it still threatens it, as in the old lane's sigmoid.
                late = float(np.min(nd[:i_r + 1, j] - t[:i_r + 1]))
                risk = g * sig((-late - PASS_RACE_SHIFT) / PASS_RACE_TAU) if math.isfinite(late) else 0.0
                if hit[:, j].any():
                    out["t_opp"].append(float(t[int(hit[:, j].argmax())]))
            else:
                if not hit[:, j].any():
                    continue
                t_j = float(t[int(hit[:, j].argmax())])
                out["t_opp"].append(t_j)
                risk = g * sig((t_r - t_j - PASS_RACE_SHIFT) / PASS_RACE_TAU)
            if PASS_RACE_BODY:
                # The old lane's two body rules (interception._finish_risk): a body already in the way of a ball on
                # the ground is not in a race, and a presser at the foot blocks what is in front of him.
                rel = np.asarray(opp.pos[:2], dtype=float) - origin[:2]
                along_j = float(rel @ u)
                gap_j = abs(float(rel[0] * u[1] - rel[1] * u[0]))
                if (cand.vz <= 0.0 and gap_j <= BLOCKING_BODY_RADIUS and BLOCKING_MIN_ALONG <= along_j <= seg_len):
                    risk = max(risk, BLOCKED_LANE_RISK)
                d_j = float(np.hypot(*rel))
                if 1e-9 < d_j <= PRESSER_BLOCK_RANGE and (along_j / d_j >= cos_presser
                                                          or (along_j > 0.0 and gap_j <= BLOCK_RADIUS)):
                    risk = max(risk, BLOCKED_LANE_RISK)
            p *= 1.0 - risk
    if math.isfinite(t_line):
        p *= 1.0 - sig((t_r - t_line - PASS_RACE_SHIFT) / PASS_RACE_TAU)
    out["p"] = p
    return out


def _worth_at_reception(cand: Candidate, passer: Player, state: GameState, opponents: list[Player],
                        attacking_goal_x: float) -> float:
    """The new pass decision's worth (GameState.pass_race; the user, 2026-12-05): the receiver's situation when he
    has the ball. Where he takes it (the race's spot), moved on by how far it runs off his touch (the same estimate
    as _keep_after_jump: control.jump_speed), and when; his time there against the nearest opponent's (one rule with
    the cross's finisher: CROSS_FREE_TAU, CROSS_FREE_FLOOR); what that place is worth with that time, or the chance
    he has from there (_through_chance from the spot) if better; x pass_worth, penetration and goal-side to that place
    (tastes). Pace now counts here too: a firmer ball reaches him sooner, one he cannot cushion runs on."""
    from . import control as _ctl
    from .candidates import dribble_top_speed
    from .control import relative_speed

    race = _pass_race(cand, passer, state, opponents)
    team = state.get_team(passer.team_id)
    m = _mind.of(team, passer)
    receiver = state.get_player(cand.recipient_id)
    spot, t_have = race["spot"].copy(), race["t_r"]
    if not math.isfinite(t_have):
        return 0.0
    if _ctl.physics_for(receiver.team_id):
        # How far it runs off his touch at the pace it reaches him (ground: its pace at that tick).
        arr = _arrival_pace(cand, passer, receiver, t_have - cand.turn)
        J = _ctl.roll_distance(_ctl.jump_speed(arr, receiver, cand.vz > 0.0, m.JUDGE_TOUCH_JUMP, _ctl.graded(state)))
        from ..constants import CAPTURE_RADIUS
        if J > CAPTURE_RADIUS:
            spot = spot + race["dir"] * J
            t_have += J / max(dribble_top_speed(receiver), 1e-9)
    spot = np.array([min(max(float(spot[0]), 0.0), PITCH_LENGTH), min(max(float(spot[1]), 0.0), PITCH_WIDTH)])
    free = 1.0
    if opponents:
        P = np.array([o.pos for o in opponents])
        V = np.array([o.velocity for o in opponents])
        tops = np.array([o.speed for o in opponents])
        ctrl = np.array([control_radius(o) for o in opponents])
        t_def = float(np.min(reach_ticks(P, V, tops, spot[None, :], ctrl, facing=kinematics.faces_of(opponents))))
        spare = max(0.0, t_def - t_have)
        free = m.CROSS_FREE_FLOOR + (1.0 - m.CROSS_FREE_FLOOR) * (1.0 - math.exp(-spare / m.CROSS_FREE_TAU))
    v = position_value(spot, attacking_goal_x) * free
    v = max(v, _through_chance(cand, state, opponents, attacking_goal_x, spot=spot, t_runner0=t_have))
    v *= m.PASS_CONTINUATION_DISCOUNT
    v *= penetration_value(passer.pos, spot, opponents, attacking_goal_x)
    v *= goalside_value(passer.pos, spot, opponents, attacking_goal_x)
    return v


def _arrival_pace(cand: Candidate, passer: Player, receiver: Player, ticks: float) -> float:
    """The pace a pass reaches him at, relative to his run, after `ticks` of flight: along the ground its pace
    then; in the air its pace and its fall (as _receivable_pace)."""
    from .control import relative_speed
    offset = cand.target - passer.pos
    dist = float(np.hypot(offset[0], offset[1]))
    if dist < 1e-9:
        return 0.0
    if cand.vz > 0.0:
        return float(np.hypot(relative_speed(offset / dist * cand.speed, receiver.velocity), cand.vz))
    pace = max(0.0, cand.speed - cand.friction * max(0.0, ticks))
    return relative_speed(offset / dist * pace, receiver.velocity)


def _in_play_probability(cand: Candidate, passer: Player) -> float:
    """P(the ball is still on the pitch when it gets there).

    The ball does not stop at its target: it carries on until friction kills
    it. So the honest test is whether the *overrun* stays inside the lines,
    not whether the aim point does.
    """
    from ..ball_physics import carry_distance

    direction = cand.target - passer.pos
    length = float(np.hypot(direction[0], direction[1]))
    if length < 1e-9:
        return 1.0
    unit = direction / length

    # Where the ball ends up if nobody touches it. A lofted ball lands at its
    # target and bounces on from there.
    carry = float("inf") if cand.vz > 0.0 else carry_distance(cand.speed, cand.friction)
    overrun = min(carry, length + BALL_OVERRUN_DIST)
    end = passer.pos + unit * overrun

    margin = min(
        float(end[0]), PITCH_LENGTH - float(end[0]),
        float(end[1]), PITCH_WIDTH - float(end[1]),
    )
    if margin >= TOUCHLINE_MARGIN:
        return 1.0
    if margin <= 0.0:
        return OUT_OF_PLAY_FLOOR
    # Ramp: the closer the resting point to the line, the likelier it runs out.
    return OUT_OF_PLAY_FLOOR + (1.0 - OUT_OF_PLAY_FLOOR) * (margin / TOUCHLINE_MARGIN)


def _dribble_room(cand: Candidate, player: Player, opponents: list[Player]) -> float:
    """How much room a dribble carries the ball into.

    Looks past the touch itself: a 3 m knock into a gap that closes immediately
    is worthless, so this measures space at the destination AND a little beyond
    it, along the direction of travel.
    """
    direction = cand.target - player.pos
    length = float(np.hypot(direction[0], direction[1]))
    if length < 1e-9:
        return 1.0
    unit = direction / length

    room = 1.0
    for reach in (1.0, DRIBBLE_LOOKAHEAD_FACTOR):
        probe = player.pos + unit * (length * reach)
        if _pace.PACE and MOTION_GAPS:
            gaps = _motion_gaps(opponents, probe)
            nearest = float(gaps.min()) if gaps.size else DRIBBLE_ROOM_RADIUS
        else:
            nearest = min(
                (distance(probe, o.pos) for o in opponents),
                default=DRIBBLE_ROOM_RADIUS,
            )
        room = min(room, min(1.0, nearest / DRIBBLE_ROOM_RADIUS))
    return max(DRIBBLE_ROOM_FLOOR, room)


# Under pace: room and contest read each opponent's motion (_motion_gaps).
# A switch only to measure it against the plain distance.
MOTION_GAPS = True


# The reception race in Rust (fb_core reception_race, 2026-11-17, speed). FB_RECEPTION_RUST=0: numpy.
RECEPTION_RUST = __import__("os").environ.get("FB_RECEPTION_RUST", "1") != "0"

# _motion_gaps for every dribble option of a decision, worked out at once (2026-11-17, speed): the same reach
# solver element by element, so the same numbers; looked up by (opponents, point) while the decision lasts.
_MG: dict = {"map": None}


def _prefetch_motion_gaps(candidates: list[Candidate], player: Player, state: GameState) -> None:
    if not (_pace.PACE and MOTION_GAPS):
        return
    drib = [c for c in candidates if c.kind == "dribble"]
    if not drib:
        return
    opponents = list(state.opponents_of(player.team_id))
    outfield = [o for o in opponents if o.position != "GK"]
    room_pts, contest_pts = [], []
    for c in drib:
        direction = c.target - player.pos
        length = float(np.hypot(direction[0], direction[1]))
        contest_pts.append(np.asarray(c.target, float))
        if length < 1e-9:
            continue
        unit = direction / length
        for reach in (1.0, DRIBBLE_LOOKAHEAD_FACTOR):
            room_pts.append(player.pos + unit * (length * reach))
    out: dict = {}
    for opps, pts in ((opponents, room_pts), (outfield, contest_pts)):
        if not opps or not pts:
            continue
        Q = np.array(pts, dtype=float)
        P = np.array([o.pos for o in opps]); V = np.array([o.velocity for o in opps])
        S = np.array([o.speed for o in opps])
        F = kinematics.faces_if(opps)
        moving = np.asarray(reach_ticks(P[None], V[None], S[None], Q[:, None, :],
                                        facing=None if F is None else F[None]), dtype=float)
        still = np.asarray(reach_ticks(P[None], np.zeros_like(V)[None], S[None], Q[:, None, :]), dtype=float)
        dist = np.hypot(P[None, :, 0] - Q[:, None, 0], P[None, :, 1] - Q[:, None, 1])
        gaps = dist * moving / np.maximum(still, 1e-9)
        ids = tuple(o.player_id for o in opps)
        for k in range(len(Q)):
            out[(ids, float(Q[k, 0]), float(Q[k, 1]))] = gaps[k]
    _MG["map"] = out


def _motion_gaps(opponents: list[Player], point: np.ndarray) -> np.ndarray:
    """Each opponent's distance to `point` as his MOTION makes it:
    distance x (ticks he needs from how he is running / ticks he would need
    from a standstill), both from reach_ticks with grip. Standing, it is the
    plain distance; running at the spot, less; sprinting past or away, far
    more, because he must brake and turn first. Without it a defender who had
    just overrun the carrier counted as fully in the way, so nobody ever cut
    back against a man at full speed."""
    if not opponents:
        return np.zeros(0)
    if _MG["map"] is not None:
        hit = _MG["map"].get((tuple(o.player_id for o in opponents), float(point[0]), float(point[1])))
        if hit is not None:
            return hit
    P = np.array([o.pos for o in opponents]); V = np.array([o.velocity for o in opponents])
    S = np.array([o.speed for o in opponents])
    point = point[None, :]
    # Foresight: and his facing -- a man facing away must turn first.
    F = kinematics.faces_if(opponents)
    moving = np.asarray(reach_ticks(P, V, S, point, facing=F), dtype=float)
    still = np.asarray(reach_ticks(P, np.zeros_like(V), S, point), dtype=float)
    dist = np.hypot(P[:, 0] - point[0, 0], P[:, 1] - point[0, 1])
    return dist * moving / np.maximum(still, 1e-9)


def _dribble_contest(
    cand: Candidate,
    player: Player,
    opponents: list[Player],
) -> float:
    """P(the carry survives contact), from the number of realistic challengers.

    A dribble is a 3 m touch, so route_survival hardly registers anyone. What
    actually decides a carry is how many opponents are close enough to step in
    -- one is a duel, three is a turnover.
    """
    challengers = 0.0
    outfield = [o for o in opponents if o.position != "GK"]
    gaps = _motion_gaps(outfield, cand.target) if _pace.PACE and MOTION_GAPS else None
    for i, opp in enumerate(outfield):
        gap = float(gaps[i]) if gaps is not None else distance(opp.pos, cand.target)
        if gap < DRIBBLE_CONTEST_RADIUS:
            # Closer opponents count for more; the nearest is the real threat.
            challengers += 1.0 - gap / DRIBBLE_CONTEST_RADIUS
    return float(max(DRIBBLE_CONTEST_FLOOR, 1.0 / (1.0 + _mind.cur.DRIBBLE_CONTEST_WEIGHT * challengers)))


_ANGLE_HERE: dict = {}


def _angle_gain(
    cand: Candidate,
    player: Player,
    state: GameState,
    opponents: list[Player],
) -> float:
    """How much better the passing options become from the dribble's target.

    Returns >= 1.0. A carry that opens a lane is worth more than the three
    metres of ground it gains, which is the whole reason to dribble sideways
    when the direct ball is blocked.
    """
    from ..constants import BALL_FRICTION_COEFF
    from ..ball_physics import nominal_pass_speed

    mates = [
        m for m in state.teammates_of(player.player_id)
        if m.position != "GK" and distance(m.pos, player.pos) >= MIN_PASS_DIST
    ]
    if not mates:
        return 1.0

    pts = np.array([m.pos for m in mates])

    def best_lane(origin: np.ndarray) -> float:
        # All the lanes at once (route_survival_many, pinned equal to the
        # one-at-a-time form): this ran ~16 times a decision, lane by lane.
        gaps = np.hypot(pts[:, 0] - origin[0], pts[:, 1] - origin[1])
        paces = _nps(BALL_FRICTION_COEFF, gaps)
        return float(np.max(route_survival_many(origin, pts, paces, BALL_FRICTION_COEFF, opponents,
                                                read=LANE_READ)))

    # Where he stands is the same for every dribble option: once per decision.
    key = (id(state), state.tick, player.player_id, float(player.pos[0]), float(player.pos[1]),
           float(sum(o.pos[0] + 3.0 * o.pos[1] for o in opponents)))
    if _ANGLE_HERE.get("key") != key:
        _ANGLE_HERE.update(key=key, here=best_lane(player.pos))
    here = _ANGLE_HERE["here"]
    # Only reward opening a lane the carrier does not already have. Rewarding
    # any improvement made 70% of dribbles eligible at a mean of 1.41x, which
    # is not a discriminator -- it just inflated every dribble against passing
    # and shooting until shots stopped happening altogether.
    if here >= ANGLE_GAIN_NEED_BELOW:
        return 1.0
    there = best_lane(cand.target)
    gain = max(0.0, there - here)
    return float(min(ANGLE_GAIN_MAX, 1.0 + _mind.cur.ANGLE_GAIN_WEIGHT * gain))
