"""Minds: how a side judges and chooses, as values that can differ per side
(workplan 8.10; the user, 2026-11-14).

The tactic sliders say what a side prefers. A mind says how well it judges:
what a pass is worth against shooting now, when a run is worth making, when a
defender stands down for a nearer teammate, when the keeper comes out. Each of
those was one constant for both sides. Here each is a GENE: a multiplier on
the engine's constant, 1.0 = the engine as it is, kept within 0.5 .. 2.0 like
a slider. A side with every gene at 1.0 plays exactly as before.

"The team is not itself a mind. It is minds of individual players, who
individually decide. We can for now assume a single team captain who is
managing the team." So a mind hangs on the Team (the captain's) and every
player of the side decides with it. The way to player minds is already in:
`of(team, player)` returns the player's own mind when he has one
(Player.mind), else the captain's.

Use in decision code:
    _mind.of(team, player).PASS_CONTINUATION_DISCOUNT   where the team is at hand
    _mind.cur.PENETRATION_WEIGHT                        in helpers without one
`cur` is the mind of whoever decides now: set by enter() at every entry point
(on_ball_decision, off_ball_decision, runs._judge, shape_call.update_shape_calls).
FB_MIND_STRICT=1 (tests) makes `cur` unusable between ticks, so a read from
outside a decision fails loudly instead of using the last decider's mind.
"""
from __future__ import annotations

import os

from .. import constants as C

GENE_MIN, GENE_MAX = 0.5, 2.0
STRICT = os.environ.get("FB_MIND_STRICT", "0") == "1"

# Constants that live outside constants.py (their modules import this one).
BASE = {"GK_SWEEP_MARGIN_TICKS": 6.0}        # off_ball.py: ticks he must be sooner than any opponent

# gene -> (group, what it is, ((constant, kind, low, high), ...))
# kind "x": constant x gene. "excess": 1 + (constant - 1) x gene (a bonus above 1).
# "shift": constant + log2(gene) x span, with the span as a fifth entry -- for a
# value whose engine setting is 0 or a place on the pitch (gene 0.5: one span
# below, gene 2: one span above).
# "int": as "x", rounded. low / high keep the code sound (a share stays a share).
GENES: dict = {
    # --- on the ball
    "pass_worth":      ("on the ball", "what a pass is worth against shooting now",
                        (("PASS_CONTINUATION_DISCOUNT", "x", 0.0, 1.0),)),
    "carry_worth":     ("on the ball", "what a carry is worth against a pass",
                        (("DRIBBLE_CONTINUATION_DISCOUNT", "x", 0.0, 1.0),)),
    "shot_readiness":  ("on the ball", "how readily he shoots",
                        (("SHOT_DECISIVENESS", "x", 0.0, None),)),
    "giveaway_floor":  ("on the ball", "below which chance a pass counts as a giveaway",
                        (("PASS_VIABILITY_FLOOR", "x", 0.01, 0.9),)),
    "penetration":     ("on the ball", "bonus for a pass that leaves defenders behind",
                        (("PENETRATION_WEIGHT", "x", 0.0, None),)),
    "goalside":        ("on the ball", "penalty for a pass that lets defenders get goal-side again",
                        (("GOALSIDE_WEIGHT", "x", 0.0, None),)),
    "open_carry":      ("on the ball", "worth of carrying when nobody is in front",
                        (("CLEAR_PATH_BONUS", "excess", 1.0, None),)),
    "challenger_fear": ("on the ball", "how much nearby challengers deter a carry",
                        (("DRIBBLE_CONTEST_WEIGHT", "x", 0.0, None),)),
    "lane_opening":    ("on the ball", "worth of carrying to open a passing lane",
                        (("ANGLE_GAIN_WEIGHT", "x", 0.0, None),)),
    "waiting":         ("on the ball", "worth of waiting on the ball",
                        (("PACE_WAIT_DISCOUNT", "x", 0.0, 0.95),)),
    "restart_fear":    ("on the ball", "how much he fears giving away a corner or a throw-in",
                        (("RESTART_FEAR", "x", 0.0, None),)),
    "loss_fear":       ("on the ball", "how much he fears losing the ball near his own goal",
                        (("LOSS_FEAR", "x", 0.0, None),)),
    "clear_worth":     ("on the ball", "what our ball is worth to him where a long clearance lands",
                        (("CLEAR_WORTH", "x", 0.0, None),)),
    "second_ball_read": ("on the ball", "how much he trusts his side to win the ball where a clearance lands",
                        (("SECOND_BALL_READ", "x", 0.05, None),)),
    "runner_trust":    ("on the ball", "trust in a runner who calls for the ball",
                        (("CALL_PASS_BONUS", "excess", 1.0, None),)),
    # --- off the ball in attack
    "rest_defence":    ("off the ball", "how many must stay back when others run",
                        (("JOIN_REST_DEFENCE", "x", 1.0, None),)),
    "run_gain":        ("off the ball", "how much a run must gain to be made",
                        (("JOIN_MIN_GAIN", "x", 0.0, None),)),
    "run_risk":        ("off the ball", "how much leaving the back deters a run",
                        (("JOIN_RISK_EXPONENT", "x", 0.0, None),)),
    "race_sureness":   ("off the ball", "how sure of winning the race a runner must be",
                        (("JOIN_RACE_TAU", "x", 0.5, None),)),
    "box_from":        ("off the ball", "from how far up the pitch players fill the box",
                        (("BOX_ATTACK_FROM", "x", 0.0, C.BOX_ATTACK_FULL - 5.0),)),
    "support_sprint":  ("off the ball", "from what distance a supporting player sprints",
                        (("SUPPORT_SPRINT_GAP", "x", 0.0, None),)),
    "come_to_ball":    ("off the ball", "when a receiver breaks off to meet the ball",
                        (("COME_TO_BALL_MARGIN", "x", 0.0, None),)),
    # --- defending
    "stand_down":      ("defending", "how much sooner a teammate must arrive for him to stand down",
                        (("CLAIM_MARGIN_TICKS", "x", 0.0, None),)),
    "danger_press":    ("defending", "closing down harder near our own goal",
                        (("DANGER_PRESS_GAIN", "x", 0.0, None),)),
    "front_man":       ("defending", "stepping out to a carrier who runs at goal",
                        (("FRONT_MAN_TICKS", "x", 0.0, None),)),
    "mark_standoff":   ("defending", "how far off his man a marker stands",
                        (("MARK_STANDOFF_NEAR", "x", 0.0, None), ("MARK_STANDOFF_FAR", "x", 0.0, None))),
    "zone_size":       ("defending", "how large the ground a defender calls his",
                        (("ZONE_RADIUS", "x", 1.0, None),)),
    "funnel":          ("defending", "how tight the back caller's narrow call draws the shape toward the middle",
                        (("NARROW_SHARE", "x", 0.0, 0.9),)),
    "narrow_call":     ("defending", "the danger at which the back caller calls the shape narrow (above 1: later)",
                        (("NARROW_CALL_LEVEL", "x", 0.05, None),)),
    "line_drop":       ("defending", "how deep the line drops with the ball",
                        (("LINE_SHARE", "x", 0.0, 0.95),)),
    "recover_depth":   ("defending", "how far goal-side of the ball a recovering player runs",
                        (("RECOVER_DEPTH", "x", 0.0, None),)),
    "let_run":         ("defending", "how safe he must be to let a loose ball run",
                        (("WAIT_SAFETY_TICKS", "x", 0.0, None),)),
    # --- defending as weighted options (decisions/def_pool.py, 2026-11-16)
    "press_worth":     ("defending", "what closing the carrier is worth to him",
                        (("DEF_PRESS_WORTH", "x", 0.0, None),)),
    "choke_worth":     ("defending", "what a stance on the carrier's open exit beside a presser is worth",
                        (("DEF_CHOKE_WORTH", "x", 0.0, None),)),
    "cut_worth":       ("defending", "what standing in the lane to an outlet is worth",
                        (("DEF_CUT_WORTH", "x", 0.0, None),)),
    "mark_worth":      ("defending", "what holding a dangerous man is worth",
                        (("DEF_MARK_WORTH", "x", 0.0, None),)),
    "hold_worth":      ("defending", "what keeping his station is worth",
                        (("DEF_HOLD_WORTH", "x", 0.0, None),)),
    "recover_worth":   ("defending", "what getting goal-side when beaten is worth",
                        (("DEF_RECOVER_WORTH", "x", 0.0, None),)),
    "cover_worth":     ("defending", "how much the danger he would leave free counts against an option",
                        (("DEF_COVER_WORTH", "x", 0.0, None),)),
    "reach_doubt":     ("defending", "how much he doubts arriving in time",
                        (("DEF_REACH_DOUBT", "x", 0.1, None),)),
    "outlet_read":     ("defending", "how much he reads only the carrier's likeliest option",
                        (("DEF_OUTLET_READ", "x", 0.1, None),)),
    "rule_trust":      ("defending", "how much he follows the team's defending rules against his own reading",
                        (("DEF_RULE_TRUST", "x", 0.0, None),)),
    # --- the goalkeeper
    "gk_advance":      ("goalkeeper", "how far off his line he stands",
                        (("GK_ADVANCE", "x", 0.0, None),)),
    "gk_sweep":        ("goalkeeper", "how much sooner than an opponent he must be to come for a loose ball",
                        (("GK_SWEEP_MARGIN_TICKS", "x", 0.0, None),)),
    "gk_safe_pass":    ("goalkeeper", "the least safe pass he will play",
                        (("GK_SAFE_PASS_FLOOR", "x", 0.05, 0.9),)),
    "gk_hold":         ("goalkeeper", "how long he holds the ball before distributing",
                        (("GK_HOLD_TICKS", "int", 1, None),)),
    # --- the first touch (the user, 2026-11-15)
    "touch_time":      ("first touch", "how much the time his own momentum costs him counts against a touch",
                        (("TOUCH_LATE_WEIGHT", "x", 0.0, None),)),
    "first_time":      ("first touch", "how readily he plays a fast ball first time",
                        (("FIRST_TIME_BIAS", "x", 0.0, None),)),
    "touch_take":      ("first touch", "how readily he takes a fast ball on with one touch",
                        (("FIRST_TOUCH_BIAS", "x", 0.0, None),)),
    "body_open":       ("first touch", "how far he opens his body toward goal before the ball arrives",
                        (("RECEIVE_OPEN_RAD", "x", 0.0, C.KICK_CONE_RAD),)),
    "arrive_early":    ("first touch", "how long before the ball he wants to be at the meeting point",
                        (("TIMED_RUN_EARLY_TICKS", "x", 0.0, None),)),
    # --- crossing (the user, 2026-11-15): which cross and how, not how often
    # (how often is the Crossing slider: "Tactics determine the frequency of the cross")
    "cross_depth":     ("crossing", "from how deep on the flank he starts to consider a cross",
                        (("CROSS_FROM", "shift", 55.0, 88.0, C.CROSS_FROM_SPAN),)),
    "byline_pull":     ("crossing", "worth of a cross from nearer the goal line against an early one",
                        (("CROSS_BYLINE_PULL", "shift", None, None, C.CROSS_BYLINE_SPAN),)),
    "low_cross":       ("crossing", "worth of a cross along the ground against a whipped one",
                        (("CROSS_LOW_WORTH", "x", 0.0, None),)),
    "float_cross":     ("crossing", "worth of a floated cross against a whipped one",
                        (("CROSS_FLOAT_WORTH", "x", 0.0, None),)),
    "cross_loft":      ("crossing", "how high he lofts his crosses",
                        (("CROSS_WHIP_DEG", "x", 8.0, 28.0), ("CROSS_FLOAT_DEG", "x", 22.0, 50.0))),
    "loft_choice":     ("crossing", "how many lofts he weighs between the whipped and the floated one",
                        (("CROSS_LOFTS", "int", 1, 4),)),
    "finisher_freedom": ("crossing", "how much time on the ball the man on the end of a cross needs to count as free",
                         (("CROSS_FREE_TAU", "x", 1.0, None),)),
    "crowd_cross":     ("crossing", "what a cross to a marked man is still worth",
                        (("CROSS_FREE_FLOOR", "x", 0.0, 0.9),)),
    "near_post":       ("crossing", "belief in the near post: how soon it is filled and what a cross there is worth",
                        (("BOX_NEAR_POST", "x", 0.0, None),)),
    "far_post":        ("crossing", "belief in the far post: how soon it is filled and what a cross there is worth",
                        (("BOX_FAR_POST", "x", 0.0, None),)),
    "cut_back":        ("crossing", "belief in the cut-back: how soon it is filled and what a cross there is worth",
                        (("BOX_CUT_BACK", "x", 0.0, None),)),
    "box_depth":       ("crossing", "how far from the goal line the box spots lie",
                        (("BOX_DEPTH_SCALE", "x", 0.5, 2.0),)),
    "box_spread":      ("crossing", "how far apart across the goal the box spots lie",
                        (("BOX_SPREAD_SCALE", "x", 0.5, 2.0),)),
    "box_numbers":     ("crossing", "how many attackers fill the box (a fifth stands at its edge)",
                        (("BOX_NUMBERS", "int", 1, 5),)),
    "late_arrival":    ("crossing", "how far short of his spot an attacker waits until the cross is on",
                        (("BOX_HOLD_OFF", "shift", 0.0, None, C.BOX_HOLD_SPAN),)),
    # --- the shape of runs (the user, 2026-11-15); read where the RUNNER stands
    "run_length":      ("runs", "how long the runs are that he considers",
                        (("JOIN_LENGTH_SCALE", "x", 0.5, 2.0),)),
    "run_reach":       ("runs", "how little a far spot loses against a near one",
                        (("JOIN_REACH_TAU", "x", 10.0, None),)),
    "diagonal_runs":   ("runs", "worth of an angled run against a straight one",
                        (("JOIN_DIAGONAL", "x", 0.0, None),)),
    "inside_runs":     ("runs", "worth of an angled run toward the middle against one toward the touchline",
                        (("JOIN_INSIDE", "x", 0.0, None),)),
    "run_behind":      ("runs", "worth of the run to the offside line",
                        (("JOIN_BEHIND", "x", 0.0, None),)),
    "run_space":       ("runs", "how much free space counts in where he runs",
                        (("JOIN_SPACE_EXP", "x", 0.0, None),)),
    "run_lane":        ("runs", "how much it counts that the carrier can reach him there now",
                        (("JOIN_LANE_EXP", "x", 0.0, None),)),
    "run_spacing":     ("runs", "how far apart two runs must be",
                        (("RUN_CLAIM_RADIUS", "x", 0.0, None),)),
    "run_persistence": ("runs", "how long he stays with a run before he changes it or gives it up",
                        (("JOIN_STICKY", "x", 0.0, None), ("JOIN_WAIT_TICKS", "int", 10, None))),
    "run_bend":        ("runs", "how far his run bends out (above 1) or in (below 1) before it turns for the spot",
                        (("JOIN_BEND", "shift", None, None, C.JOIN_BEND_SPAN),)),
    # --- estimates of a first-time strike (the user, 2026-11-16: "anything player
    # chooses should be parameterised"); what really happens to the strike is fixed
    "blind_air":       ("first touch", "how much he doubts his own first-time strike of a ball in the air from behind",
                        (("JUDGE_BLIND_AIR", "x", 0.0, 0.95),)),
    "blind_ground":    ("first touch", "how much he doubts his own first-time strike of a ball on the ground from behind",
                        (("JUDGE_BLIND_GROUND", "x", 0.0, 0.95),)),
    "pace_doubt":      ("first touch", "how much he doubts his own first-time strike of a fast ball",
                        (("JUDGE_PACE_DOUBT", "x", 0.0, None),)),
    # --- the physics of the first touch (the user, 2026-11-17): the direction he
    # tames a ball into and how far he aims off are options he learns
    "touch_jump":      ("first touch", "how far he expects a fast ball to jump off a taming touch (his and a receiver's)",
                        (("JUDGE_TOUCH_JUMP", "x", 0.0, None),)),
    "aim_off":         ("first touch", "how much he aims off for the pull of the incoming ball when he redirects it",
                        (("JUDGE_AIM_OFF", "x", 0.0, None),)),
    "cross_blind":     ("crossing", "how much the crosser doubts a finish the man must strike from behind",
                        (("CROSS_JUDGE_BLIND", "x", 0.0, None),)),
    "cross_pace":      ("crossing", "how much the crosser doubts a finish of a cross that arrives fast",
                        (("CROSS_JUDGE_PACE", "x", 0.0, None),)),
    # --- through balls (the user, 2026-11-28: "rework the mind settings so minds can better
    # micro-manage through balls"): what the passer judges, estimates and chooses about a ball
    # into a run. Added at the end, so the first 83 genes keep their places.
    "through_worth":     ("through balls", "what a through ball is worth against any other pass",
                          (("THROUGH_WORTH", "x", 0.0, None),)),
    "through_trust":     ("through balls", "how much he trusts a through ball to reach the runner",
                          (("THROUGH_READ_SHIFT", "shift", None, None, C.THROUGH_READ_SPAN),)),
    "through_line":      ("through balls", "how far beyond the last defender a ball must land to count as through",
                          (("THROUGH_BEYOND_M", "shift", -10.0, 15.0, C.THROUGH_BEYOND_SPAN),)),
    "through_lane":      ("through balls", "how much of a through ball's flight he checks for defenders before the race for it",
                          (("THROUGH_LANE_FRACTION", "x", 0.2, 1.0),)),
    "through_carry":     ("through balls", "from how far out he expects the runner to shoot",
                          (("THROUGH_SHOT_FROM_M", "x", 3.0, 30.0),)),
    "through_headstart": ("through balls", "how big a head start over the nearest defender the runner needs to count as free",
                          (("THROUGH_FREE_TAU", "x", 0.5, None),)),
    "through_caught":    ("through balls", "what the chance is still worth when a defender is level with the runner",
                          (("THROUGH_FREE_FLOOR", "x", 0.0, 1.0),)),
    "through_loft":      ("through balls", "worth of a through ball dropped over the top against one on the ground",
                          (("THROUGH_LOFT_TASTE", "x", 0.0, None),)),
    "through_clip":      ("through balls", "worth of a clipped through ball against one on the ground",
                          (("THROUGH_CLIP_TASTE", "x", 0.0, None),)),
    "lead_length":       ("through balls", "how long a lead ahead of a runner he considers",
                          (("RUNWAY_MAX_LEAD", "x", 4.0, 60.0),)),
    "lead_late":         ("through balls", "how long after the ball the runner may arrive at the spot",
                          (("RUNWAY_LATE_TOLERANCE", "x", 0.0, None),)),
    "ball_ahead":        ("through balls", "how early a ball played along his run arrives at the spot (below 1: before him)",
                          (("RUNWAY_ARRIVE_MARGIN", "x", 0.5, 1.5),)),
    "ball_across":       ("through balls", "how early a ball played across his run arrives at the spot (below 1: before him)",
                          (("RUNWAY_CROSS_MARGIN", "x", 0.5, 1.5),)),
    # The sweep of 2026-11-28: alone, through_carry and through_headstart changed nothing, because by the
    # engine's sum the nearest defender is at the spot before the runner on almost every through ball
    # (they still arrive 74% of the time). How late he expects the defenders to set off is his estimate.
    "through_react":     ("through balls", "how much later than the runner he expects the defenders to set off for a through ball",
                          (("THROUGH_REACT_TICKS", "shift", 0.0, 60.0, C.THROUGH_REACT_SPAN),)),
    # --- where a forward waits (2026-11-29); added at the end so older minds keep their places
    "last_line":         ("runs", "how far up to the last defender a forward stations himself when his side has the ball",
                          (("SHOULDER_SHARE", "shift", 0.0, 1.0, C.SHOULDER_SPAN),)),
    # --- the run in behind (2026-11-29)
    "behind_space":      ("runs", "how much the space behind the last defender counts for a run to the offside line",
                          (("JOIN_BEHIND_CREDIT", "shift", 0.0, 8.0, C.JOIN_BEHIND_SPAN),)),
    "behind_depth":      ("runs", "how far behind the last defender he looks for that space",
                          (("JOIN_BEHIND_DEPTH_M", "x", 4.0, 30.0),)),
    "run_hold":          ("runs", "how far short of the offside line he waits, on a run in behind, until a team-mate has the ball",
                          (("JOIN_HOLD_OFF", "shift", 0.0, 12.0, C.JOIN_HOLD_SPAN),)),
    # --- crossing ground and the lofted through ball (2026-11-29)
    "through_cross":     ("through balls", "how much a ball into a run on the flank near their goal line is worth for the cross it sets up",
                          (("THROUGH_CROSS_WORTH", "shift", 0.0, 4.0, C.THROUGH_CROSS_SPAN),)),
    "cross_ground":      ("runs", "how much a run to the flank near their goal line is worth for the cross from there",
                          (("JOIN_CROSS_CREDIT", "shift", 0.0, 4.0, C.JOIN_CROSS_SPAN),)),
    "loft_trust":        ("through balls", "how much he trusts a lofted through ball to reach the runner",
                          (("THROUGH_LOFT_READ_SHIFT", "shift", None, None, C.THROUGH_READ_SPAN),)),
    "loft_deeper":       ("through balls", "how much further on than a ball along the ground he considers dropping a lofted one",
                          (("RUNWAY_LOFT_DEEPER", "shift", 0.0, 2.0, C.RUNWAY_LOFT_DEEPER_SPAN),)),
    "through_behind":    ("through balls", "how much a through ball is worth for the defenders it leaves behind, whatever the shot it sets up",
                          (("THROUGH_BEHIND_SHARE", "shift", 0.0, 2.0, C.THROUGH_BEHIND_SPAN),)),
    # --- reaction time (2026-12-02 evening, Workplan 1.15; the user: "yes" to a learnable reaction for passes); added at
    # the end so older minds keep their places
    "pass_react":        ("on the ball", "how much later than the ball he expects a defender to react to an ordinary pass",
                          (("PASS_REACT_TICKS", "shift", -30.0, 30.0, C.PASS_REACT_SPAN),)),
    # --- the new pass decision (2026-12-06, Workplan 10.30; GameState.pass_race): the passer's guess that a defender
    # who can get to the ball goes for it (on_ball._pass_race; the engine's PASS_RACE_GUESS, fitted 0.40); added at
    # the end so older minds keep their places (an engine built before it is sent the genes it knows,
    # state_io.mind_genes)
    "intercept_guess":   ("on the ball", "how likely he thinks a defender who can get to his pass goes for it",
                          (("PASS_RACE_GUESS", "x", 0.0, 1.0),)),
}
GENE_NAMES: tuple = tuple(GENES)
CONSTANTS: tuple = tuple(p[0] for _, _, parts in GENES.values() for p in parts)
# Genes held at the truth (2026-12-03, the user: every chance is physics, which can be measured exactly, dice, whose
# odds are known, and guess, what other players choose, which is the only part to parameterise). These four were a
# player's belief about the physics or the dice, or a reaction that is off in this game:
#   touch_jump   how far a tamed ball jumps: physics (control.jump_share, fixed by its pace and his control)
#   cross_blind  how much a finish from behind loses: the physics and dice of the strike (STRIKE_BLIND_*)
#   cross_pace   how much a fast cross costs the finish: the same
#   pass_react   how late defenders react to a pass: no reaction time in this game, so it could only hold the
#                guess, which will be one value g of its own
# and, the same evening (the user: "yes"), four more of the same kind:
#   blind_air, blind_ground   how much a first-time strike of a ball from behind loses, in his own eyes: the
#                physics and dice of his strike (STRIKE_BLIND_AIR, STRIKE_BLIND_GROUND)
#   pace_doubt   how much a fast ball costs his own first-time strike, in his eyes: the same (FIRST_TIME_MIN_Q)
#   aim_off      how much he aims off for the pull of the incoming ball when he redirects it: physics (the pull,
#                REDIRECT_CARRY); at the truth he aims off by exactly the pull
# and, later that evening, the through ball's own settings (the user: "Through ball in its essence is not different
# from plain pass ... if through ball is being calculated in isolation of pass, it is a bad design"; "the goal here
# is to make through ball learnable by the engine just as a highly valuable pass without naming it through ball").
# With GameState.one_pass a pass is worth the better of its place and its receiver's chance from there, for every
# pass, so these no longer have a class to act on:
#   through_line             where "through" began: no line
#   through_trust, loft_trust   his reading of its chance: a and b of "pass into space" read it
#   through_worth, through_loft, through_clip, through_behind   its worth: pass_worth, penetration, d, the manager's
#                            lofted slider
#   through_lane             how much of the flight the lane covers before the runner's race: physics, fixed
#   through_react, through_carry   when the defenders set off, from where the runner shoots: guesses (g, later)
#   through_headstart, through_caught   how free the man on the end is: one rule with the cross's (finisher_freedom,
#                            crowd_cross) under one_pass
# Kept: where a ball into a run is aimed (lead_length, lead_late, ball_ahead, ball_across, loft_deeper) and
# through_cross (what a ball into a run on crossing ground is worth for the cross).
# They keep their places so every mind made before still loads, but no mind moves them: each is the engine's value.
TRUTH: frozenset = frozenset({"touch_jump", "cross_blind", "cross_pace", "pass_react",
                              "blind_air", "blind_ground", "pace_doubt", "aim_off",
                              "through_line", "through_trust", "loft_trust", "through_worth", "through_loft",
                              "through_clip", "through_behind", "through_lane", "through_react", "through_carry",
                              "through_headstart", "through_caught"})


def base(constant: str):
    return BASE[constant] if constant in BASE else getattr(C, constant)


def _value(constant: str, kind: str, low, high, gene: float, span: float = 0.0):
    b = base(constant)
    if gene == 1.0:
        return b                       # exactly the engine's value, type and all
    if kind == "shift":
        import math
        v = b + math.log2(gene) * span
    else:
        v = 1.0 + (b - 1.0) * gene if kind == "excess" else b * gene
    if low is not None:
        v = max(low, v)
    if high is not None:
        v = min(high, v)
    return int(round(v)) if kind == "int" else float(v)


# ── Finer minds: one gene, different values by place and by moment ──────────
# The user, 2026-11-15: "Could it be that the parameters are a bit too high
# level? Can we split situations into smaller subsituations with different
# parameters?" A gene keeps its one value (the base) and gets a multiplier per
# sub-situation, 1.0 = no difference, so every mind made before stays what it
# was.
#
# PLACE, the user's nine slots: "two flanks, one middle and both crossed by our
# third, middle and final third. The behaviour should depend on each of these
# slots." The two flanks share their values, so six kinds of slot. A flank is
# the strip outside the width of the penalty area. The slot is where the
# deciding player stands; for a decision the side takes as a whole, where the
# ball is. Across a border the values blend over 2 x SLOT_BLEND metres.
#
# MOMENT: for MOMENT_TICKS after the side wins the ball in open play its
# attacking genes take their "won" multiplier, and after it loses the ball its
# defending genes take their "lost" multiplier; both fade out over the last
# MOMENT_FADE ticks. A restart is not a moment. The keeper's genes have none.
#
# Not split by the score: "It belongs to tactics, not mind. It is coach's job
# to set the game to more defensive or attacking modes."
SLOTS: tuple = ("own_flank", "own_mid", "mid_flank", "mid_mid", "fin_flank", "fin_mid")
THIRD = C.PITCH_LENGTH / 3.0
FLANK = (C.PITCH_WIDTH - C.PENALTY_AREA_WIDTH) / 2.0
SLOT_BLEND = 2.5
STEPS = 4                       # blend levels across a border, and of a fading moment
MOMENT_TICKS, MOMENT_FADE = 90, 30
MOMENT_OF: dict = {g: {"on the ball": "won", "off the ball": "won", "first touch": "won", "defending": "lost",
                       "crossing": "won", "runs": "won", "through balls": "won"}.get(spec[0])
                   for g, spec in GENES.items()}
SLOT_PARAMS: tuple = tuple(f"{g}:{s}" for g in GENE_NAMES for s in SLOTS)
MOMENT_PARAMS: tuple = tuple(f"{g}:{MOMENT_OF[g]}" for g in GENE_NAMES if MOMENT_OF[g])
PARAMS: tuple = GENE_NAMES + SLOT_PARAMS + MOMENT_PARAMS
_PARAM_SET = frozenset(PARAMS)
_LONG_AGO = -1_000_000
NOW = -2                        # the tick being played (begin_tick); -2 before any
BALL = None                     # where the ball is this tick


def _clip(v) -> float:
    return min(GENE_MAX, max(GENE_MIN, float(v)))


class Mind:
    """The effective values of one mind (one attribute per constant) and its genes."""
    __slots__ = CONSTANTS + ("genes",)
    split = False

    def __init__(self, genes: "dict | None" = None):
        genes = dict(genes or {})
        unknown = set(genes) - set(GENES)
        if unknown:
            raise KeyError(f"unknown mind genes: {sorted(unknown)}")
        self.genes = {g: 1.0 if g in TRUTH else _clip(genes.get(g, 1.0)) for g in GENE_NAMES}
        for g, (_, _, parts) in GENES.items():
            for constant, kind, low, high, *span in parts:
                setattr(self, constant, _value(constant, kind, low, high, self.genes[g], *span))

    def off_neutral(self) -> dict:
        return {g: round(v, 3) for g, v in self.genes.items() if abs(v - 1.0) > 1e-9}

    def __reduce__(self):
        return (Mind, (self.genes,))


class MindSet:
    """A mind whose genes differ by place and moment. `params` maps a gene, a
    gene:slot or a gene:moment to its multiplier; variant() gives the plain
    Mind for one place and moment, made once and kept."""
    __slots__ = ("params", "genes", "_base", "_slot", "_moment", "_made")
    split = True

    def __init__(self, params: dict):
        unknown = set(params) - _PARAM_SET
        if unknown:
            raise KeyError(f"unknown mind parameters: {sorted(unknown)}")
        import math
        self.params = {p: _clip(v) for p, v in params.items() if abs(float(v) - 1.0) > 1e-12}
        self.genes = {g: 1.0 if g in TRUTH else self.params.get(g, 1.0) for g in GENE_NAMES}
        self._base = [math.log2(self.genes[g]) for g in GENE_NAMES]
        self._slot = [[math.log2(self.params.get(f"{g}:{s}", 1.0)) for s in SLOTS] for g in GENE_NAMES]
        self._moment = [(MOMENT_OF[g], math.log2(self.params.get(f"{g}:{MOMENT_OF[g]}", 1.0))) if MOMENT_OF[g] else (None, 0.0)
                        for g in GENE_NAMES]
        self._made = {}

    def variant(self, place: int, moment: int) -> Mind:
        """place: place_class(); moment: +1..STEPS just won, -1..-STEPS just lost, 0 settled."""
        key = (place, moment)
        m = self._made.get(key)
        if m is None:
            ix, iy = divmod(place, STEPS + 1)
            a = min(ix, STEPS) / STEPS                    # own -> middle third
            b = max(ix - STEPS, 0) / STEPS                # middle -> final third
            wx = (1.0 - a, a - b, b)
            wy = (1.0 - iy / STEPS, iy / STEPS)           # flank, middle
            w = [wx[t] * wy[l] for t in range(3) for l in range(2)]       # in the order of SLOTS
            kind, share = ("won", moment / STEPS) if moment > 0 else ("lost", -moment / STEPS)
            genes = {}
            for k, g in enumerate(GENE_NAMES):
                x = self._base[k] + sum(wi * si for wi, si in zip(w, self._slot[k]))
                mk, mv = self._moment[k]
                if mk == kind:
                    x += share * mv
                genes[g] = 2.0 ** x
            m = self._made[key] = Mind(genes)
        return m

    def off_neutral(self) -> dict:
        return {p: round(v, 3) for p, v in self.params.items()}

    def __reduce__(self):
        return (MindSet, (self.params,))


DEFAULT = Mind()


class _Outside:
    """`cur` between ticks in strict mode: any read is a bug at the reader."""
    def __getattr__(self, name):
        raise RuntimeError(f"mind.cur.{name} read outside a decision (no enter() before it)")


_OUTSIDE = _Outside()
cur = DEFAULT


def make(params: "dict | None") -> "Mind | MindSet | None":
    """A mind for these parameters: None when nothing is off neutral (the
    engine's own), a plain Mind when only whole genes are set, else a MindSet."""
    if not params:
        return None
    off = {p: v for p, v in params.items() if abs(float(v) - 1.0) > 1e-12}
    unknown = set(params) - _PARAM_SET
    if unknown:
        raise KeyError(f"unknown mind genes: {sorted(unknown)}")
    if not off:
        return None
    if all(p in GENES for p in off):
        return Mind(off)
    return MindSet(off)


def _ramp(d: float) -> int:
    """0 well before a border, STEPS well past it, in steps across 2 x SLOT_BLEND."""
    t = (d + SLOT_BLEND) / (2.0 * SLOT_BLEND)
    return 0 if t <= 0.0 else STEPS if t >= 1.0 else int(t * STEPS + 0.5)


def place_class(pos, direction: int) -> int:
    """Where on the pitch, for a side attacking in `direction`: 0 .. (2 STEPS + 1)(STEPS + 1) - 1."""
    x = float(pos[0]) if direction == 1 else C.PITCH_LENGTH - float(pos[0])    # metres from his own goal line
    y = float(pos[1])
    y = min(y, C.PITCH_WIDTH - y)                                              # metres from the nearer touchline
    return (_ramp(x - THIRD) + _ramp(x - 2.0 * THIRD)) * (STEPS + 1) + _ramp(y - FLANK)


def moment_of(team) -> int:
    """+STEPS .. +1 just won the ball, -STEPS .. -1 just lost it, 0 settled."""
    if getattr(team, "in_possession", False):
        since, sign = NOW - getattr(team, "won_tick", _LONG_AGO), 1
    else:
        since, sign = NOW - getattr(team, "lost_tick", _LONG_AGO), -1
    if since >= MOMENT_TICKS or since < 0:
        return 0
    if since <= MOMENT_TICKS - MOMENT_FADE:
        return sign * STEPS
    return sign * max(1, int((MOMENT_TICKS - since) * STEPS / MOMENT_FADE + 0.5))


def begin_tick(state) -> None:
    """Once a tick, before anybody decides: the tick, where the ball is, and
    who has just won or lost it. Writes nothing that play reads without a
    split mind."""
    global NOW, BALL
    NOW = state.tick
    ball = state.ball
    BALL = ball.pos
    holder = ball.last_toucher_team_id
    if ball.owner_id is not None:
        try:
            holder = state.get_player(ball.owner_id).team_id
        except KeyError:
            pass
    before = state.possession_team_id
    if holder is None or holder == before:
        return
    live = (before is not None and state.restart_pause <= 0 and state.restart_setup is None
            and not state.kickoff_pending)
    for team in (state.home_team, state.away_team):
        team.in_possession = team.team_id == holder
        if team.in_possession:
            team.won_tick = NOW if live else _LONG_AGO
        else:
            team.lost_tick = NOW if live else _LONG_AGO
    state.possession_team_id = holder


def _here(m, team, player, fresh: bool = False) -> Mind:
    """The plain Mind of a split mind for this player now (or, without one,
    for the side where the ball is). Worked out once a tick and kept on him;
    `fresh` works it out again (a decision's own entry)."""
    holder = player if player is not None else team
    if not fresh and getattr(holder, "mind_at", None) == NOW:
        return holder.mind_now
    direction = getattr(team, "direction", 1)
    if player is not None:
        pos = player.pos
    else:
        pos = BALL if BALL is not None else (C.PITCH_LENGTH / 2.0, C.PITCH_WIDTH / 2.0)
    v = m.variant(place_class(pos, direction), moment_of(team))
    try:
        holder.mind_now, holder.mind_at = v, NOW
    except AttributeError:
        pass
    return v


def of(team, player=None) -> Mind:
    """The mind this player decides with: his own if he has one, else his
    captain's; for a split mind, its values where he stands at this moment
    (without a player: where the ball is)."""
    m = getattr(player, "mind", None) if player is not None else None
    if m is None:
        m = getattr(team, "mind", None)
        if m is None:
            return DEFAULT
    if not m.split:
        return m
    return _here(m, team, player)


def enter(team, player=None) -> None:
    """A decision starts: `cur` is the decider's mind until the next enter()."""
    global cur
    m = getattr(player, "mind", None) if player is not None else None
    if m is None:
        m = getattr(team, "mind", None)
    if m is None:
        cur = DEFAULT
    elif not m.split:
        cur = m
    else:
        cur = _here(m, team, player, fresh=True)


def leave() -> None:
    """Between ticks (strict mode only): nobody is deciding."""
    global cur
    if STRICT:
        cur = _OUTSIDE
