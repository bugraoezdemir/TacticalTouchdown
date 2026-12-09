from __future__ import annotations

import math

from . import shot_stats as _shot_stats
from .constants import PITCH_LENGTH, PITCH_WIDTH

import numpy as np
from . import luck as _luck
from . import hold as _hold

from .decisions.off_ball import OffBallAction, off_ball_decision
from .decisions.on_ball import OnBallAction, on_ball_decision
from .decisions.playmaking import choose_attack_runners
from .decisions import runs as _runs
from .decisions import push_intent as _intent
from . import restart_runs as _restart_runs
from . import perception as _perception
from . import learning as _learning
from .decisions.shape_call import update_shape_calls
from .formations import apply_formation
from .geometry import normalize
from .models import GameState, Player
from .decisions import adapt as _adapt
from .decisions import mind as _mind
from .constants import GOAL_PAUSE_TICKS, HALF_LENGTH_TICKS, HALF_TIME_PAUSE_TICKS, KICKOFF_PAUSE_TICKS
from .physics import (
    _kickoff_restart,
    apply_pending_places,
    step_dead_ball,
    apply_ball_update,
    clamp_players_to_pitch,
    control_radius_of,
    compute_ball_update,
    resolve_bodies,
    resolve_possession,
)
from .constants import DRIBBLE_NUDGE, DRIBBLE_TOUCH_INTERVAL, DRIBBLE_TOUCH_MODEL, SHIELD_BALL_OFFSET
from .constants import CONTROL_HEIGHT, JOG_SHARE, KICK_LOCKOUT_TICKS, PRESS_ARRIVE_TAUS, TARGET_MOTION_MAX
from .constants import FACE_RUN_SHARE, KICK_CONE_RAD, RECEIVE_OPEN_RAD
from .constants import BALL_GATHER_PER_TICK, TURN_CARRY_SHARE
from .decisions.candidates import dribble_nudge, dribble_top_speed
from .decisions import pace as _pace
from .decisions import tick_cache
from .decisions import commit as _commit
from . import kinematics
from .kinematics import desired_velocity, pursuit_velocity, step_velocity
from .offside import is_offside_position
from .signals import (
    clear_all_signals,
    JoinPlan,
    emit_attack_call,
    set_attack_runs,
    emit_signal,
    expire_attack_calls,
)

_BALL_STATE_MAP = {
    "shot": "in_shot",
    "pass": "in_pass",
    "dribble": "in_dribble",
}



def tick(state: GameState) -> GameState:
    """
    Advance the simulation by one tick.

    Phase 1 — COMPUTE: all decisions read from the unmodified current state.
    Phase 2 — APPLY:   all results are written simultaneously.

    While `restart_pause` is positive the match is held: the ball sits, nobody
    decides, and the clock still advances so the pause ends on its own. This is
    what gives a goal or a goal kick a readable beat instead of play snapping
    straight back on.
    """
    # The match is over: freeze everything. Checked before the restart pause so
    # a pause running at full time cannot tick the clock past the whistle.
    if state.finished:
        return state
    _mind.leave()        # strict mode: nobody is deciding until an entry point says so
    _mind.begin_tick(state)
    if _adapt.ACTIVE:
        _adapt.observe(state)        # adapting in the game: the chains, once a tick

    # Full time: the second half has run its length. Nothing moves afterwards,
    # so the final positions and stats are exactly what the last live tick left.
    # (rules_end: the second half runs as long as the first ran over, and ends only when _end_ok.)
    if (state.half == 2 and state.tick >= 2 * HALF_LENGTH_TICKS + state.half_over
            and _end_ok(state, 2 * HALF_LENGTH_TICKS + state.half_over)):
        _full_time(state)
        return state

    if state.restart_pause > 0:
        _perception.forget(state)        # reaction (perception.py): nothing seen before a whistle carries over
        state.restart_pause -= 1
        state.tick += 1
        if state.dead_ball_motion is not None:
            step_dead_ball(state)
        if state.pending_places is not None and state.restart_pause <= state.pending_places_at:
            # The ball has been seen to go out: now the taker goes to it.
            apply_pending_places(state)
        if state.restart_pause == 0 and state.kickoff_pending:
            # The goal has been seen in the net: now both sides reform for
            # the kick-off, for the rest of the 3 s.
            state.kickoff_pending = False
            _kickoff_restart(state)
            state.restart_pause = KICKOFF_PAUSE_TICKS - GOAL_PAUSE_TICKS
        # Restarts place players by teleport. With inertia a velocity is real
        # momentum, so a player set down on a restart spot must not carry the
        # run he was making before the whistle.
        if kinematics.INERTIA:
            for player in state.all_players():
                player.velocity = np.zeros(2)
                player.prev_move_target = None
                if kinematics.FACING:
                    # Set down for the restart, he faces the ball.
                    to_ball = state.ball.pos - player.pos
                    if float(np.hypot(to_ball[0], to_ball[1])) > 1e-6:
                        player.facing = normalize(to_ball)
        return state

    # Half-time: teams change ends so no side keeps whatever edge the first
    # half gave it. Handled before the compute phase and it returns, so nobody
    # decides on a tick where their own stations are being rewritten.
    if state.half == 1 and state.tick >= HALF_LENGTH_TICKS and _end_ok(state, HALF_LENGTH_TICKS):
        state.half_over = state.tick - HALF_LENGTH_TICKS
        _perception.forget(state)
        _half_time(state)
        state.tick += 1
        return state

    # A goal kick or throw-in being set up on the run (restart_runs): the
    # taker goes to the ball, everyone else to his place, and nobody decides
    # anything else until the taker has it.
    if state.restart_setup is not None:
        _perception.record(state)
        _restart_setup_tick(state)
        state.tick += 1
        return state

    # ── Phase 1: Compute ──────────────────────────────────────────────────────

    # End any attack whose move is over before anyone decides on it, so the
    # runners' own decisions this tick already reflect it.
    expire_attack_calls(state)
    # ...and any commit (decisions.commit) whose attack is over.
    _commit.expire(state)

    # Same discipline for runway signals: expire the stale ones BEFORE anyone
    # decides, never after. Clearing them at the end of COMPUTE wiped signals
    # emitted in the same tick's APPLY before a single decision could read
    # them, so the runway branch in off_ball was dead code -- called runners
    # drifted 2.5-3.0 m AWAY from the spot and arrived 8-17% of the time.
    # The clear is age-based (see signals.clear_all_signals), so a signal
    # emitted last tick survives exactly this one decision pass.
    clear_all_signals(state)

    # A keeper holding the ball is counting down to his distribution. Unlike a
    # restart pause the rest of the match carries on -- only he is waiting, and
    # the box stays clear because opponents were moved out when he gathered.
    if state.gk_hold_ticks > 0:
        state.gk_hold_ticks -= 1

    # Possession is measured on who the ball currently belongs to -- the owner
    # if someone has it, otherwise whoever last played it, so a team keeps
    # possession through its own pass rather than losing it mid-flight.
    _owner = state.get_ball_owner()
    _holder = (
        _owner.team_id if _owner is not None else state.ball.last_toucher_team_id
    )
    if _holder is not None:
        _side = state.stats.side(state, _holder)
        _side.possession_ticks += 1
        # Where it was, seen from the side that has it.
        _ahead = (float(state.ball.pos[0]) - PITCH_LENGTH / 2.0) * state.get_team(_holder).direction
        if _ahead > 0.0:
            _side.possession_opp_half_ticks += 1
            if _ahead > PITCH_LENGTH / 6.0:
                _side.possession_final_third_ticks += 1
        else:
            _side.possession_own_half_ticks += 1

    ball_delta = compute_ball_update(state.ball)

    # All decisions read the current snapshot, including runway signals emitted
    # in the PREVIOUS tick's apply phase and not yet expired above.
    # Players decide in a deterministic order so that each can condition on the
    # targets teammates have already committed to. Without that ordering, four
    # symmetric defenders each compute the same small marginal contribution,
    # all conclude someone else has it covered, and nobody goes. The first
    # player in the order faces an empty committed set, so somebody always does.
    #
    # Commitments live in this local dict and are never written to `state`, so
    # the two-phase guarantee holds: every decision still reads the frozen
    # snapshot.
    # Regular re-decisions (hold.py, FB_DECIDE_EVERY): is this tick a key event for everyone?
    _hold.begin_tick(state)
    player_actions: dict[int, OffBallAction | OnBallAction] = {}
    # Decided here in COMPUTE, from the frozen snapshot, and emitted in APPLY:
    # resolve_possession runs before the emit block, so by then the carrier has
    # already released the ball and has_ball is false for 91% of ticks.
    attack_runners: tuple[int, ...] = ()
    attack_caller_id: int | None = None
    committed: dict[int, list[tuple[int, np.ndarray]]] = {
        state.home_team.team_id: [],
        state.away_team.team_id: [],
    }
    # Shared answers (zone centres, the marking assignment, the ball's path)
    # are worked out once for this frozen snapshot -- see tick_cache.
    # Runner calls (decisions/runs.py): the side in possession's runners judge
    # their own runs, from the same frozen snapshot, before anyone moves.
    runner_runs = _runs.decide_runs(state) if _runs.RUNNER_CALLS else None
    # Reaction time (perception.py, GameState.reaction): each player decides on the others and the ball as he saw
    # them a moment ago; his own body as it is. Off: view is None and nothing changes.
    _perception.record(state)
    view = _perception.View(state) if state.reaction else None
    tick_cache.open_epoch()
    try:
        for player in _decision_order(state):
            if view is not None:
                view.enter(player)
            try:
                if player.has_ball and attack_caller_id is None and not _runs.RUNNER_CALLS:
                    attack_caller_id = player.player_id
                    attack_runners = choose_attack_runners(player, state)
                if player.has_ball:
                    action = on_ball_decision(player, state)
                else:
                    action = off_ball_decision(player, state, committed[player.team_id])
            finally:
                if view is not None:
                    view.leave()
            if player.has_ball:
                if _adapt.ACTIVE:
                    _adapt.note_act(player, state, action)
            else:
                committed[player.team_id].append((player.player_id, action.target_pos))
            player_actions[player.player_id] = action
    finally:
        if view is not None:
            view.leave()
        tick_cache.close_epoch()
    # Pushing on purpose (push_intent): a box-out on a pass about to arrive, a
    # screen on a runner's marker. From the same snapshot; replaces the
    # chosen men's ordinary actions in this local dict.
    push_intents = _intent.decide(state, player_actions) if _intent.INTENT else {}

    # ── Phase 2: Apply ────────────────────────────────────────────────────────

    # 2a. Ball physics (only meaningful when ball is loose / in-flight)
    state.ball_prev_pos = state.ball.pos.copy()
    apply_ball_update(state.ball, ball_delta)

    # 2b. Player movements. A kick is judged on where he faced when he
    # decided, before this tick's turn.
    kick_facing = {p.player_id: p.facing for p in state.all_players()} if kinematics.FACING else {}
    for player in state.all_players():
        action = player_actions[player.player_id]
        _apply_player_movement(player, action, state)
        player.marking_id = action.marking_id if isinstance(action, OffBallAction) else None
    # Bodies: nobody ends the tick inside anybody else.
    state.push_intents = push_intents
    resolve_bodies(state)

    # 2c. Ball owner actions
    for player in state.all_players():
        action = player_actions[player.player_id]
        if not isinstance(action, OnBallAction):
            continue
        # The kick he turns for, for his next decision (on_ball.TURN_COMMIT).
        player.turn_aim = (action.aim + (state.tick,)
                           if action.face is not None and action.aim is not None else None)
        # The way his dribble goes, for his next decision (on_ball.DRIBBLE_STICK).
        player.dribble_heading = None
        if action.action_type == "dribble":
            way = float(np.hypot(action.velocity[0], action.velocity[1]))
            if way > 1e-9:
                player.dribble_heading = (action.velocity / way, state.tick)
        if (kinematics.FACING and action.action_type in ("pass", "shot") and player.has_ball
                and kick_facing.get(player.player_id) is not None
                and kinematics.angle_off(kick_facing[player.player_id], action.velocity)
                > KICK_CONE_RAD + 1e-6):
            # Behind his kick cone: he cannot strike it; he has turned toward
            # it in 2b and keeps it. The decisions never ask for this
            # (on_ball._face_options); counted to show it.
            kinematics.CONE_REFUSALS += 1
            state.ball.pos = _at_his_feet(state.ball.pos, player.pos)
            continue
        if action.action_type == "hold":
            # Ball sticks to the player this tick
            if player.has_ball:
                # On the far side of his body from the presser, not at his toes.
                ahead = np.zeros(2)
                if action.move is not None:
                    n = float(np.linalg.norm(action.move))
                    if n > 1e-9:
                        ahead = action.move / n * SHIELD_BALL_OFFSET
                state.ball.pos = _at_his_feet(state.ball.pos, player.pos + ahead)
                if action.face is None:
                    # Turning to play it is not waiting on it.
                    player.hold_ticks += 1
            continue
        if action.action_type == "control":
            if player.has_ball:
                if _touch_physics(player) and player.first_touch_height <= CONTROL_HEIGHT:
                    _tame(player, state, action.velocity)    # a header cannot be tamed
                else:
                    _apply_control(player, state)
            continue
        if (action.action_type == "dribble" and action.touch_p is not None and player.has_ball
                and player.first_touch_speed > 0.0 and not _touch_physics(player)
                and _luck.rng(state, "touch_take", player).random() >= action.touch_p):
            # A fast ball he meant to take on with one touch
            # (on_ball._first_touch_decision) gets away from him.
            from .decisions import control as _control
            _control.TOUCH_COUNTS["touch_lost"] += 1
            _miscontrol(player, state)
            continue
        player.hold_ticks = 0
        if player.has_ball:
            # Kicked this tick: no swept capture (see GameState.ball_prev_pos).
            state.ball_prev_pos = None
            kick = action.velocity
            touch_extra = None
            if _touch_physics(player) and player.first_touch_speed > 0.0:
                # The physics of the first touch (control.TOUCH_PHYSICS).
                kick, touch_extra = _first_touch_kick(action, player, state)
            state.ball.velocity = _apply_execution_error(
                kick, action.action_type, player, state, lofted=action.vz > 0.0
            )
            # Lofted, or headed on from the height he met it at; else along
            # the ground.
            state.ball.vz = (_lift_error(action.vz, player, state)
                             if action.action_type == "shot" and action.vz > 0.0 else action.vz)
            state.ball.curl = _curl_error(action.curl, player, state) if action.curl != 0.0 else 0.0
            state.ball.height = (player.first_touch_height
                                 if player.first_touch_height > CONTROL_HEIGHT else 0.0)
            # Whatever he did with it, the first touch has been taken.
            player.first_touch_speed = 0.0
            player.first_touch_velocity = None
            player.first_touch_height = 0.0
            state.ball.state = _BALL_STATE_MAP[action.action_type]
            state.ball.is_cross = action.action_type == "pass" and action.is_cross
            state.ball.to_runner = False
            if action.action_type != "pass":
                state.ball.intended_receiver_id = None
            state.ball.owner_id = None
            state.ball.last_toucher_team_id = player.team_id
            # He cannot take back the ball he has just struck: with captures at
            # a player's full reach (1 m) the kicker would otherwise catch his
            # own pass as it left his foot.
            state.ball.no_capture_id = player.player_id
            state.ball.no_capture_until = state.tick + KICK_LOCKOUT_TICKS
            state.ball.struck_from = state.ball.pos.copy()
            state.ball.struck_tick = state.tick
            state.ball.struck_error = state.ball.velocity - np.asarray(action.velocity, dtype=float)
            _side = state.stats.side(state, player.team_id)
            # Per-player counters alongside the team ones. Attributed here
            # because this is the only place the KICKER is unambiguous -- by
            # the time the ball is resolved he may no longer own it.
            _mine = state.stats.player(state, player)
            if action.action_type == "shot":
                # Counted now, judged on what happens to it (shot_stats).
                _shot_stats.start(state, player)
                # The only moment the finisher is knowable: once struck, the
                # ball has no owner and no passer until it is next collected.
                state.ball.last_shooter_id = player.player_id
            elif action.action_type == "pass":
                _side.passes += 1
                _mine.passes += 1
                if action.learn is not None:
                    _learning.open_attempt(state, player, action)
                state.ball.last_shooter_id = None
                # Freeze who was offside at the moment it left his foot. The
                # line moves while the ball travels, so judging on arrival
                # would flag players who were onside when it was played and
                # clear ones who were not.
                _team = state.get_team(player.team_id)
                state.ball.intended_receiver_id = action.receiver_id
                if action.runway_signal_target is not None:
                    state.ball.pass_target = action.runway_signal_target.copy()
                elif action.pass_point is not None:
                    state.ball.pass_target = action.pass_point.copy()
                elif action.receiver_id is not None:
                    state.ball.pass_target = state.get_player(action.receiver_id).pos.copy()
                else:
                    state.ball.pass_target = None
                if action.is_cross:
                    _side.crosses += 1
                    state.ball.cross_team_id, state.ball.cross_tick = player.team_id, state.tick
                else:
                    state.ball.cross_team_id = None
                if action.receiver_id is not None:
                    try:
                        _run = state.get_player(action.receiver_id).attack_call
                    except KeyError:
                        _run = None
                    if _run is not None and _run.spot is not None:
                        _side.run_passes += 1
                        state.ball.to_runner = True
                state.ball.offside_suspects = frozenset(
                    p.player_id
                    for p in _team.players
                    if p.player_id != player.player_id
                    and is_offside_position(p, state, _team,
                                            ball_x=float(player.pos[0]))
                )
                # fall through
            elif action.action_type == "dribble":
                _mine.dribbles += 1
                if state.ball.cross_team_id != player.team_id:
                    state.ball.cross_team_id = None
                state.ball.last_shooter_id = None
                # Remember who pushed it: the loss can only be attributed once
                # somebody else wins the contest, several ticks later.
                state.ball.last_dribbler_id = player.player_id
            if action.action_type == "pass":
                state.ball.last_passer_id = player.player_id
                state.ball.last_pass_tick = state.tick
            else:
                state.ball.last_passer_id = None
            player.has_ball = False
            # Advance ball far enough that it's outside the kicker's capture
            # radius — otherwise resolve_possession re-assigns it immediately.
            kick_dir = normalize(action.velocity)
            if touch_extra is not None and action.action_type == "dribble":
                # A one-touch take of a fast ball: the ball goes where it really goes.
                kick_dir = normalize(state.ball.velocity)
            if float(np.linalg.norm(kick_dir)) > 1e-9:
                from .constants import CAPTURE_RADIUS, DRIBBLE_LOOKAHEAD_DIST
                if action.action_type == "dribble":
                    if DRIBBLE_TOUCH_MODEL:
                        # The touch was SOLVED in the decision; its length is
                        # carried by the ball's speed. Nudge it just clear of
                        # his feet and let it ROLL the rest -- a 6 m knock is a
                        # ball rolling into space, not one teleported there.
                        touch = (action.touch or DRIBBLE_NUDGE) + (touch_extra or 0.0)
                        # A ball still being gathered (FB_GATHER) comes one
                        # step in first: the touch is planned from his feet.
                        start = _at_his_feet(state.ball.pos, player.pos)
                        state.ball.pos = start + kick_dir * dribble_nudge(touch)
                        state.ball.dribble_meet = player.pos + kick_dir * touch
                        state.ball.dribble_meet_tick = state.tick + int(round(
                            max(DRIBBLE_TOUCH_INTERVAL, touch / max(dribble_top_speed(player), 1e-9))))
                        if _pace.PACE:
                            # His touch is his until the meeting point: a walking
                            # touch stays inside his 1 m reach, and taking it back
                            # the moment the kick lockout ended had him re-decide
                            # every 6 ticks, turning on the spot. Opponents can
                            # still win it in the meantime.
                            state.ball.no_capture_until = max(state.ball.no_capture_until,
                                                              state.ball.dribble_meet_tick - 1)
                    else:
                        # Push the ball ahead and chase it. The touch must land
                        # beyond CAPTURE_RADIUS or the "dribble" is a no-op, but
                        # a better dribbler keeps it closer to their feet.
                        state.ball.pos = state.ball.pos + kick_dir * _dribble_touch_distance(player)
                else:
                    # Shot / pass: advance at least beyond capture radius
                    advance = max(
                        float(np.linalg.norm(action.velocity)),
                        CAPTURE_RADIUS + 0.3,
                    )
                    state.ball.pos = state.ball.pos + kick_dir * advance

    # 2d. Possession resolution and goal/out-of-bounds detection
    resolve_possession(state)
    _shot_stats.resolve(state)
    _learning.observe(state)

    # 2e. Emit runway signals (recipients will pick them up next tick)
    for player in state.all_players():
        action = player_actions[player.player_id]
        if (
            isinstance(action, OnBallAction)
            and action.runway_signal_target is not None
        ):
            # A called run can name more than one runner: the carrier picks the
            # spot and sends the best-placed teammates to it.
            recipients = action.signal_runners or (
                (action.signal_recipient_id,) if action.signal_recipient_id else ()
            )
            for recipient_id in recipients:
                emit_signal(
                    state,
                    sender_id=player.player_id,
                    recipient_id=recipient_id,
                    target_pos=action.runway_signal_target,
                )

    # A patient side's carrier saw the gap (decisions.commit): his side goes,
    # read by his teammates from next tick.
    for player in state.all_players():
        action = player_actions[player.player_id]
        if isinstance(action, OnBallAction) and action.commit:
            _commit.start(state, state.get_team(player.team_id), float(player.pos[0]))

    # The carrier's call to break forward, decided in COMPUTE above. Emitted
    # here so it is read by next tick's decisions and never by one taken in the
    # same tick.
    if runner_runs is not None:
        _runs.set_runner_runs(state, *runner_runs)
    if attack_caller_id is not None:
        if isinstance(attack_runners, JoinPlan):          # signals.JOIN
            if attack_runners.runs is not None:
                set_attack_runs(state, attack_caller_id, attack_runners.runs)
        else:
            for runner_id in attack_runners:
                emit_attack_call(state, attack_caller_id, runner_id)

    update_shape_calls(state)

    clamp_players_to_pitch(state)
    state.tick += 1
    return state


def _throw_in_defence(state: GameState, setup) -> dict[int, OffBallAction]:
    """The side defending a throw-in defends as in open play
    (restart_runs.THROW_DEFEND): their own off-ball decisions, in the usual
    order, read as if the thrower already had the ball on the spot -- marking,
    cover and the shape they hold under attack there, not their shape spots.
    Nobody may stand within THROW_DISTANCE_M of the thrower (the law's 2 m)."""

    ball = state.ball
    taker = state.get_player(setup.taker_id)
    saved = (taker.pos.copy(), taker.has_ball, ball.owner_id, ball.last_toucher_team_id)
    saved_v = taker.velocity.copy()
    taker.pos = setup.spot.copy()
    taker.has_ball = True
    ball.owner_id = taker.player_id
    ball.last_toucher_team_id = taker.team_id
    if getattr(state, "rules_restart", False):
        # read as standing on the spot: his run to the ball is not a carrier's run (the keeper tracked it to the flag)
        taker.velocity = np.zeros(2)
    out: dict[int, OffBallAction] = {}
    committed: list[tuple[int, np.ndarray]] = []
    tick_cache.open_epoch()
    try:
        for player in _decision_order(state):
            if player.team_id == setup.team_id:
                continue
            action = off_ball_decision(player, state, committed)
            committed.append((player.player_id, action.target_pos))
            out[player.player_id] = action
    finally:
        tick_cache.close_epoch()
        taker.pos, taker.has_ball, ball.owner_id, ball.last_toucher_team_id = saved
        taker.velocity = saved_v
    # rules_restart: the distance by kind (9.15 m at a free kick or a corner, 3 m at a throw-in), with half a metre
    # to spare so they stop outside it; else the law's 2 m as before
    rules = getattr(state, "rules_restart", False)
    keep = _restart_runs.keep_m(state, setup.kind) + (0.5 if rules else 0.0)
    for pid, action in out.items():
        if rules:
            # a man inside the distance leaves it straight away from the ball, 2 m beyond it (a target only a
            # metre or two off does not set a standing man moving)
            me = state.get_player(pid)
            gap = me.pos - setup.spot
            d = float(np.hypot(gap[0], gap[1]))
            if d < keep:
                way = gap / d if d > 1e-9 else np.array([0.0, 1.0 if setup.spot[1] < PITCH_WIDTH / 2.0 else -1.0])
                action.target_pos = setup.spot + way * (keep + 2.0)
                continue
        gap = action.target_pos - setup.spot
        d = float(np.hypot(gap[0], gap[1]))
        if d < keep:
            way = gap / d if d > 1e-9 else np.array([0.0, 1.0 if setup.spot[1] < PITCH_WIDTH / 2.0 else -1.0])
            action.target_pos = setup.spot + way * keep
    return out


# rules_end (2026-12-02, the user: "make sure the game does not abruptly end while a team is clearly attacking. For
# instance a hard rule that game can only end when the ball is not within either final third. Right now game can even
# end while the ball is in flight into the goal."): at most this late (a safety valve).
END_WAIT_MAX_TICKS = 1800           # 60 s


def _end_ok(state: GameState, due: int) -> bool:
    """May the half end now (its time `due` has come)? Always, unless rules_end: then only with the ball outside
    both final thirds and no shot in flight, or once END_WAIT_MAX_TICKS have passed."""
    if not getattr(state, "rules_end", False):
        return True
    if state.tick >= due + END_WAIT_MAX_TICKS:
        return True
    x = float(state.ball.pos[0])
    return PITCH_LENGTH / 3.0 <= x <= 2.0 * PITCH_LENGTH / 3.0 and state.ball.state != "in_shot"


def _restart_setup_tick(state: GameState) -> None:
    """One tick of a restart taken on the run (restart_runs): everyone runs
    flat out to where he belongs -- the same movement as open play, so with
    inertia he accelerates, brakes and turns -- and the taker plays it once he
    is on the ball, it is safe, and he has had RESTART_SETTLE_TICKS on it."""
    setup = state.restart_setup
    targets = _restart_runs.targets(state, setup)
    defend = (_throw_in_defence(state, setup)
              if setup.kind in _restart_runs.SET_KINDS and _restart_runs.THROW_DEFEND else {})
    for player in state.all_players():
        if player.player_id in defend:
            action = defend[player.player_id]
            _apply_player_movement(player, action, state)
            player.marking_id = action.marking_id
            continue
        _apply_player_movement(player, OffBallAction(target_pos=targets[player.player_id],
                                                     sprint=True), state)
        player.marking_id = None
    state.push_intents = {}
    resolve_bodies(state)
    clamp_players_to_pitch(state)
    state.ball.pos = setup.spot.copy()
    taker = state.get_player(setup.taker_id)
    on_ball = float(np.hypot(*(taker.pos - setup.spot))) <= _restart_runs.RESTART_ARRIVE_M
    if on_ball and _restart_runs.safe(state, setup):
        if setup.ready_tick is None:
            setup.ready_tick = state.tick
        if state.tick - setup.ready_tick >= _restart_runs.RESTART_SETTLE_TICKS:
            _restart_runs.go_live(state, setup)
            return
    else:
        # Somebody came back into the box: he waits again.
        setup.ready_tick = None
    if state.tick - setup.started_tick >= _restart_runs.RESTART_MAX_WAIT_TICKS:
        _restart_runs.go_live(state, setup, forced=True)


def _half_time(state: GameState) -> None:
    """Turn the teams around and restart from the centre.

    Direction is the single source of truth for which way a team attacks:
    apply_formation rebuilds every assigned_pos from it, and the decision layer
    reads it for the attacking goal. So flipping it and reforming is the whole
    change -- nothing else needs to know about ends.

    The team that did NOT kick off the match kicks off the second half.
    """
    state.half = 2
    state.restart_setup = None
    state.shape_calls.clear()
    state.shape_calls_waiting.clear()
    for team in (state.home_team, state.away_team):
        team.direction *= -1
        team.commit_ticks = 0
        team.commit_rest = 0
        apply_formation(team)

    # _kickoff_restart hands the ball to whoever did NOT last touch it, so
    # naming the first-half kickoff team here gives the second half to the
    # other side -- neither team takes both.
    state.ball.last_toucher_team_id = (
        state.first_kickoff_team_id
        if state.first_kickoff_team_id is not None
        else state.home_team.team_id
    )
    _kickoff_restart(state)
    # _kickoff_restart already set a kick-off pause; the interval gets its own
    # length so it reads as a break rather than another goal restart.
    state.restart_pause = HALF_TIME_PAUSE_TICKS
    state.add_event(
        "half_time", None, None,
        f"Half time: {state.home_team.name} "
        f"{state.home_score}-{state.away_score} {state.away_team.name}",
    )


def _full_time(state: GameState) -> None:
    """Blow the whistle. The state stops advancing from here."""
    _shot_stats.finish(state)
    state.finished = True
    state.restart_pause = 0
    state.ball.velocity = np.zeros(2)
    state.ball.state = "stationary"
    state.ball.ground()
    for player in state.all_players():
        player.velocity = np.zeros(2)
    state.add_event(
        "full_time", None, None,
        f"Full time: {state.home_team.name} "
        f"{state.home_score}-{state.away_score} {state.away_team.name}",
    )


def _shot_is_on_target(state: GameState, shooter: Player) -> bool:
    """Would this shot, as actually struck, cross the goal line inside the posts?
    (The same test as shot_stats.heading_in; the stats now count a shot by what
    happens to it, not by this.)

    Measured on the ball's post-error velocity rather than the aim point, so a
    shot dragged wide by a poor finisher is correctly off target. Whether a
    keeper then saves it is a separate question -- an on-target shot is one he
    has to deal with.
    """
    from .ball_flight import airborne, air_ticks, crossing, height_after
    from .constants import CROSSBAR_HEIGHT, GOAL_BOTTOM_Y, GOAL_TOP_Y, LEFT_GOAL_X, RIGHT_GOAL_X

    team = state.get_team(shooter.team_id)
    goal_x = RIGHT_GOAL_X if team.direction == 1 else LEFT_GOAL_X
    if state.ball.curl != 0.0:
        where = crossing(state.ball.pos, state.ball.velocity, state.ball.height, state.ball.vz,
                         state.ball.curl, goal_x)
        return where is not None and GOAL_TOP_Y <= where[0] <= GOAL_BOTTOM_Y and where[1] <= CROSSBAR_HEIGHT
    vx = float(state.ball.velocity[0])
    if abs(vx) < 1e-9:
        return False
    ticks = (goal_x - float(state.ball.pos[0])) / vx
    if ticks <= 0.0:
        return False  # struck away from the goal
    y = float(state.ball.pos[1]) + float(state.ball.velocity[1]) * ticks
    if airborne(state.ball.height, state.ball.vz):
        # Slowed by the air (ball_flight.AIR_DRAG): it gets there later.
        pace = float(np.hypot(state.ball.velocity[0], state.ball.velocity[1]))
        ticks = air_ticks(pace, pace * ticks)
        if not np.isfinite(ticks):
            return False                     # it comes down long before the line
    if not GOAL_TOP_Y <= y <= GOAL_BOTTOM_Y:
        return False
    return height_after(state.ball.height, state.ball.vz, ticks) <= CROSSBAR_HEIGHT


def _lift_error(vz: float, player: Player, state: GameState) -> float:
    """A lofted shot's lift, as struck: off by a skill-scaled share, which is
    what puts one over the bar. Noise on execution, as for the aim."""
    from .constants import SHOT_LIFT_ERROR_MAX

    quality = min(1.0, max(0.0, player.shooting / 100.0))
    return vz * max(0.0, 1.0 + float(_luck.rng(state, "shot_lift", player).normal(0.0, SHOT_LIFT_ERROR_MAX * (1.0 - quality))))


def _curl_error(curl: float, player: Player, state: GameState) -> float:
    """A bent shot's spin, as struck: off by a skill-scaled share."""
    from .constants import SHOT_CURL_ERROR_MAX

    quality = min(1.0, max(0.0, player.shooting / 100.0))
    return curl * (1.0 + float(_luck.rng(state, "shot_curl", player).normal(0.0, SHOT_CURL_ERROR_MAX * (1.0 - quality))))


def _cap(player: Player, action) -> float:
    """His running pace off the ball: a sprint or a jog by the flag, or (FB_SMOOTH_PACE) a share in between."""
    share = getattr(action, "sprint_share", None)
    if share is None:
        return player.speed if action.sprint else player.speed * JOG_SHARE
    return player.speed * (JOG_SHARE + (1.0 - JOG_SHARE) * share)


def _apply_player_movement(player: Player, action: OffBallAction | OnBallAction,
                           state: GameState) -> None:
    if kinematics.INERTIA:
        _apply_inertial_movement(player, action, state)
        return
    if isinstance(action, OnBallAction):
        # Ball owner stands still until they kick -- EXCEPT when shielding, where
        # he drifts away from the presser with the ball (see _shield_step).
        if action.action_type == "hold" and action.move is not None:
            player.velocity = action.move.copy()
            player.pos = player.pos + player.velocity
        else:
            player.velocity = np.zeros(2)
        return

    direction = action.target_pos - player.pos
    dist = float(np.linalg.norm(direction))
    if dist < 1e-9:
        player.velocity = np.zeros(2)
        return

    if action.pace is not None:
        speed = action.pace
    else:
        speed = _cap(player, action)
    step = min(dist, speed)
    player.velocity = (direction / dist) * step
    player.pos = player.pos + player.velocity


def _apply_inertial_movement(player: Player, action: OffBallAction | OnBallAction,
                             state: GameState) -> None:
    """Movement under inertia: the action says where to go, physics says how.

    The carrier stands for the tick he strikes the ball, as before -- but he
    keeps his MOMENTUM through it. Under the touch model a dribbler owns the
    ball for one tick per touch, so zeroing his velocity there would make him
    restart from a standstill at every touch.
    """
    if isinstance(action, OnBallAction):
        player.prev_move_target = None
        if action.action_type == "hold" and action.move is not None:
            # Shielding: drift away from the presser, within the same limits.
            move = action.move
            if kinematics.FACING:
                move = kinematics.facing_cap(move, player.facing, player.speed)
            player.velocity = step_velocity(player.velocity, move, player.speed)
            player.pos = player.pos + player.velocity
        elif action.action_type == "hold" and kinematics.GATHER and action.face is not None:
            # Turning with the ball: he does not stop dead, he runs round with
            # it at part of his pace, along the way he is turning to.
            if kinematics.TURN_BRAKE:
                carry = kinematics.turn_brake_desired(player.facing, player.velocity, player.speed)
            else:
                carry = player.facing * float(np.hypot(*player.velocity)) * TURN_CARRY_SHARE
            player.velocity = step_velocity(player.velocity, carry, player.speed)
            player.pos = player.pos + player.velocity
        elif action.action_type in ("hold", "control") and kinematics.GATHER:
            # Holding or trapping it: he eases off, still moving -- the old
            # rule kept his velocity but not his position, a dead stop.
            player.velocity = step_velocity(player.velocity, np.zeros(2), player.speed)
            player.pos = player.pos + player.velocity
        elif action.action_type == "hold":
            player.velocity = step_velocity(player.velocity, np.zeros(2), player.speed)
        elif kinematics.KICK_RUN and action.action_type in ("pass", "shot"):
            # Struck in stride inside his cone (the hip turn): he runs on and
            # keeps facing his run.
            player.pos = player.pos + player.velocity
            return
        if kinematics.FACING:
            # Turning to play it; shielding, away from the presser; a kick or a
            # touch, the way he plays it.
            if action.face is not None:
                look = action.face
            elif action.action_type == "hold":
                look = action.move
            else:
                look = action.velocity
            _turn(player, look)
        return

    target = action.target_pos
    if action.dive:
        # A keeper's dive at a shot: an explosive launch, not a run, so no
        # acceleration ramp -- the same instant step the old movement used.
        offset = target - player.pos
        dist = float(np.linalg.norm(offset))
        step = min(dist, player.speed if action.pace is None else action.pace)
        player.velocity = offset / dist * step if dist > 1e-9 else np.zeros(2)
        player.pos = player.pos + player.velocity
        player.prev_move_target = None
        return
    look = None
    if action.pace is not None:
        # A dribbler following his own touch runs THROUGH the meeting point
        # with the ball, so he does not brake to stop on it -- aimed the way
        # reach_ticks assumes, so he meets it when the touch was solved for.
        desired = pursuit_velocity(player.pos, player.velocity, target, action.pace,
                                   control_radius_of(player))
    elif action.through:
        # Attacking a loose ball: flat out through the meeting point, aimed
        # to get there when the decisions predicted he would.
        desired = pursuit_velocity(player.pos, player.velocity, target, player.speed,
                                   control_radius_of(player))
    elif action.press_velocity is not None:
        # Closing down the carrier, or tracking a marked man: hard, braking
        # late, on HIS motion.
        cap = _cap(player, action)
        desired = desired_velocity(
            player.pos, target, cap,
            target_velocity=action.press_velocity, arrive_taus=PRESS_ARRIVE_TAUS,
        )
    else:
        cap = _cap(player, action)
        desired = desired_velocity(
            player.pos, target, cap, target_velocity=_target_motion(player, target)
        )
    player.prev_move_target = target.copy()
    if kinematics.FACING:
        look = _off_ball_look(player, desired, state)
        desired = kinematics.facing_cap(desired, player.facing, player.speed)
    player.velocity = step_velocity(player.velocity, desired, player.speed)
    player.pos = player.pos + player.velocity
    if look is not None:
        _turn(player, look)


def _at_his_feet(ball: np.ndarray, feet: np.ndarray) -> np.ndarray:
    """Where an owned ball is this tick: at `feet`, or under FB_GATHER on its
    way there, BALL_GATHER_PER_TICK at a time."""
    if not kinematics.GATHER:
        return feet.copy()
    gap = feet - ball
    d = float(np.hypot(gap[0], gap[1]))
    if d <= BALL_GATHER_PER_TICK:
        return feet.copy()
    return ball + gap * (BALL_GATHER_PER_TICK / d)


def _turn(player: Player, look: np.ndarray | None) -> None:
    """His facing turned toward `look` as far as his speed allows this tick."""
    if look is None or player.facing is None:
        return
    speed = float(np.hypot(player.velocity[0], player.velocity[1]))
    player.facing = kinematics.turn_toward(player.facing, look, kinematics.turn_rate(speed, player.speed))


def _off_ball_look(player: Player, desired: np.ndarray, state: GameState) -> np.ndarray:
    """Where a player off the ball turns to face: the way he wants to run
    when that is more than FACE_RUN_SHARE of his top, else the ball -- and a
    pass coming to him he meets with his body open, turned from the ball
    toward the goal he attacks by up to RECEIVE_OPEN_RAD."""
    if float(np.hypot(desired[0], desired[1])) > FACE_RUN_SHARE * player.speed:
        return desired
    ball = state.ball
    to_ball = ball.pos - player.pos
    if float(np.hypot(to_ball[0], to_ball[1])) < 1e-6:
        return player.facing
    if ball.owner_id is None and ball.intended_receiver_id == player.player_id and player.position != "GK":
        forward = np.array([float(state.get_team(player.team_id).direction), 0.0])
        off = kinematics.angle_off(to_ball, forward)
        if off > 1e-6:
            return kinematics.turn_toward(to_ball, forward, min(
                off, _mind.of(state.get_team(player.team_id), player).RECEIVE_OPEN_RAD))
    return to_ball


def _target_motion(player: Player, target: np.ndarray) -> np.ndarray | None:
    """How far his target moved since last tick, if it MOVED rather than jumped.

    A marker's spot slides with his man a fraction of a metre per tick; a
    re-chosen target leaps. Only the first is a velocity to match.
    """
    prev = player.prev_move_target
    if prev is None:
        return None
    moved = target - prev
    if float(np.hypot(moved[0], moved[1])) > TARGET_MOTION_MAX * player.speed:
        return None
    return moved


def _dribble_touch_distance(player: Player) -> float:
    """How far the ball escapes on a dribble touch.

    Must exceed CAPTURE_RADIUS, else the ball never leaves the player and the
    dribble does nothing -- that plus zero-value scoring is why the old engine
    produced no dribbles at all. Better dribblers keep it tighter.
    """
    from .constants import DRIBBLE_TOUCH_MAX, DRIBBLE_TOUCH_MIN

    quality = min(1.0, max(0.0, player.dribbling / 100.0))
    return DRIBBLE_TOUCH_MAX - (DRIBBLE_TOUCH_MAX - DRIBBLE_TOUCH_MIN) * quality


def _apply_execution_error(
    velocity: np.ndarray,
    action_type: str,
    player: Player,
    state: GameState,
    lofted: bool = False,
) -> np.ndarray:
    """Rotate the delivery by a skill-scaled random angle.

    Noise belongs on execution, not on the decision: a weak passer still chooses
    the right ball, they just fail to hit it. Noise on the *choice* would instead
    make players erratic, which is not the same thing.

    A lofted ball is harder to place, and its LENGTH can be off too: its
    horizontal pace is scaled, which moves where it lands.
    """
    from .constants import (
        LOFT_ANGLE_ERROR_GAIN,
        LOFT_RANGE_ERROR_MAX,
        PASS_ERROR_MAX_RAD,
        SHOT_ERROR_MAX_RAD,
    )

    if action_type == "pass":
        skill, max_err = player.passing, PASS_ERROR_MAX_RAD
    elif action_type == "shot":
        skill, max_err = player.shooting, SHOT_ERROR_MAX_RAD
    else:
        return velocity.copy()

    quality = min(1.0, max(0.0, skill / 100.0))
    sigma = max_err * (1.0 - quality)
    if player.first_touch_speed > 0.0:
        # Played first time off a fast ball: the quicker it came, the harder
        # it is to place, the more so the further round from where it came
        # (control.strike_error_factor); a header is never placed like a kick.
        from .decisions.control import strike_error_factor

        sigma *= strike_error_factor(player, velocity)
        if getattr(state, "aerial", False):
            # The graded touch: never more precise than the touch at that pace and turn (control.strike_floor).
            from .decisions.control import strike_floor

            sigma = max(sigma, strike_floor(player, velocity, True))
    if lofted:
        sigma *= LOFT_ANGLE_ERROR_GAIN
    if sigma <= 0.0:
        return velocity.copy()

    out = _rotate(velocity, float(_luck.rng(state, "kick_dir", player).normal(0.0, sigma)))
    if lofted:
        out = out * max(0.5, 1.0 + float(_luck.rng(state, "loft_range", player).normal(0.0, LOFT_RANGE_ERROR_MAX * (1.0 - quality))))
    return out


def _rotate(velocity: np.ndarray, angle: float) -> np.ndarray:
    c, s_ = np.cos(angle), np.sin(angle)
    return np.array([
        c * velocity[0] - s_ * velocity[1],
        s_ * velocity[0] + c * velocity[1],
    ])


def _apply_control(player: Player, state: GameState) -> None:
    """He tries to trap a ball that came in too fast.

    Clean (control_probability) -> it is at his feet and play goes on as
    normal. Otherwise it squirms loose off him: a fraction of its incoming pace,
    knocked off its line by up to MISCONTROL_SPREAD, and he cannot retouch it
    for MISCONTROL_LOCKOUT ticks.
    """
    from .constants import (
        CAPTURE_RADIUS,
        MISCONTROL_LOCKOUT,
        MISCONTROL_RESTITUTION,
        MISCONTROL_SPREAD,
    )
    from .decisions.control import trap_probability

    ball = state.ball
    p_trap = trap_probability(player)
    incoming = player.first_touch_velocity
    player.first_touch_speed = 0.0
    player.first_touch_velocity = None
    player.first_touch_height = 0.0
    if incoming is None or _luck.rng(state, "trap", player).random() < p_trap:
        ball.pos = _at_his_feet(ball.pos, player.pos)   # trapped: his ball, at his feet
        return
    from .decisions import control as _control
    _control.TOUCH_COUNTS["stop_lost"] += 1
    _loose_touch(player, state, incoming)


def _touch_physics(player: Player) -> bool:
    """The physics of the first touch holds for his side (decisions.control.physics_for)."""
    from .decisions import control as _control

    return _control.physics_for(player.team_id)


def _count(key: str) -> None:
    from .decisions import control as _control

    _control.TOUCH_COUNTS[key] = _control.TOUCH_COUNTS.get(key, 0) + 1


def _jump_now(player: Player, state: GameState, way=None) -> float:
    """The jump off the taming touch he takes now (m/tick): the physics, with
    TOUCH_JUMP_NOISE on it -- the only dice of a taming touch. Under the graded
    touch (GameState.aerial) sent along `way` (control.turn_back_cap)."""
    from .constants import TOUCH_JUMP_NOISE
    from .decisions import control as _control

    j = _control.pending_jump(player, 1.0, _control.graded(state), way)
    if j <= 0.0:
        return 0.0
    from . import dice2 as _dice2
    if _dice2.ON:
        return j        # dice 2: the jump depends only on the incoming ball
    return j * max(0.0, 1.0 + float(_luck.rng(state, "touch_jump", player).normal(0.0, TOUCH_JUMP_NOISE)))


def _speed_for_roll(dist: float) -> float:
    """The speed (m/tick) at which a touched ball rolls `dist` metres."""
    from .constants import DRIBBLE_FRICTION_COEFF as f

    if dist <= 0.0:
        return 0.0
    return (f + math.sqrt(f * f + 8.0 * f * dist)) / 2.0


def _first_touch_kick(action, player: Player, state: GameState):
    """The ball off a first touch of a fast ball he plays on (TOUCH_PHYSICS):
    (velocity, extra touch length or None).

    A one-touch take is a taming touch with a direction: the touch he means,
    off by TOUCH_AIM_ERROR, plus the jump along it -- the ball runs further
    than he meant by what he could not cushion. A first-time pass, shot or
    header REDIRECTS the ball: he aims off by his estimate of the pull (mind:
    aim_off) and the incoming ball does the rest (control.redirect)."""
    from .constants import TOUCH_AIM_ERROR
    from .decisions import control as _control

    v = np.asarray(action.velocity, float)
    if action.action_type == "dribble":
        s = float(np.hypot(v[0], v[1]))
        if s < 1e-9:
            return v.copy(), None
        graded = _control.graded(state)
        j = _jump_now(player, state, v if graded else None)
        sd = (_control.graded_aim_sd(player.first_touch_speed, player, player.first_touch_height > 0.0)
              if graded else TOUCH_AIM_ERROR)
        out = _rotate(v, float(_luck.rng(state, "touch_aim_dribble", player).normal(0.0, sd))) * ((s + j) / s)
        _count("touch_jumped" if j > 0.0 else "touch_clean")
        return out, _control.touch_jump_extra(player, action.touch or DRIBBLE_NUDGE, s, j)
    if action.action_type in ("pass", "shot"):
        from .decisions import mind as _mind

        u = _control.incoming_relative(player)
        read = _mind.of(state.get_team(player.team_id), player).JUDGE_AIM_OFF
        _count("redirect")
        if _control.heads_it(player, state):
            # A header: the bounce off his head, not his foot (constants HEAD_*; GameState.aerial).
            from .constants import HEAD_REBOUND
            return _control.redirect(u, _control.aim_off(u, v, read), HEAD_REBOUND), None
        return _control.redirect(u, _control.aim_off(u, v, read)), None
    return v.copy(), None


def _tame(player: Player, state: GameState, direction) -> None:
    """He tames the fast ball he has pending (TOUCH_PHYSICS): no success or
    failure. The ball takes the direction he chose, off by TOUCH_AIM_ERROR,
    and what he cannot cushion jumps on along it (control.jump_share). A jump
    that stays within his capture radius leaves the ball at his feet; a longer
    one rolls like a dribble touch -- he follows it, and an opponent near
    enough can take it first."""
    from .constants import (CAPTURE_RADIUS, DRIBBLE_FRICTION_COEFF, DRIBBLE_TOUCH_INTERVAL,
                            KICK_LOCKOUT_TICKS, TOUCH_AIM_ERROR)
    from .decisions import control as _control

    ball = state.ball
    graded = _control.graded(state)
    j = 0.0 if graded else _jump_now(player, state)
    d = np.asarray(direction, float)[:2]
    nd = float(np.hypot(d[0], d[1]))
    if nd < 1e-9:
        f = getattr(player, "facing", None)
        if f is not None and float(np.hypot(f[0], f[1])) > 1e-9:
            d = np.asarray(f, float)[:2] / float(np.hypot(f[0], f[1]))
        else:
            d = np.array([1.0, 0.0])
    else:
        d = d / nd
    sd = TOUCH_AIM_ERROR
    if graded:
        # The graded touch: the aim error grows with the pace, and the jump depends on the way it goes.
        sd = _control.graded_aim_sd(player.first_touch_speed, player, player.first_touch_height > 0.0)
    d = _rotate(d, float(_luck.rng(state, "touch_aim", player).normal(0.0, sd)))
    if graded:
        j = _jump_now(player, state, d)
    player.first_touch_speed = 0.0
    player.first_touch_velocity = None
    player.first_touch_height = 0.0
    roll = _control.roll_distance(j)
    start = _at_his_feet(ball.pos, player.pos)
    if roll <= CAPTURE_RADIUS:
        ball.pos = start                    # tamed: his ball, at his feet
        _count("tame_kept")
        return
    _count("tame_jumped")
    nudge = CAPTURE_RADIUS + 0.1            # clear of his feet at once, then it rolls the rest
    state.ball_prev_pos = None
    ball.pos = start + d * nudge
    ball.velocity = np.asarray(player.velocity, float)[:2] + d * _speed_for_roll(roll - nudge)
    ball.vz = 0.0
    ball.height = 0.0
    ball.curl = 0.0
    ball.state = _BALL_STATE_MAP["dribble"]
    ball.owner_id = None
    player.has_ball = False
    ball.is_cross = False
    ball.to_runner = False
    ball.intended_receiver_id = None
    ball.last_toucher_team_id = player.team_id
    ball.no_capture_id = player.player_id
    ball.no_capture_until = state.tick + KICK_LOCKOUT_TICKS
    ball.struck_from = ball.pos.copy()
    ball.struck_tick = state.tick
    ball.struck_error = None
    if ball.cross_team_id != player.team_id:
        ball.cross_team_id = None
    ball.last_shooter_id = None
    ball.last_passer_id = None
    ball.last_dribbler_id = player.player_id
    # Where he meets it: where it is when the jump has died out, had he run on as he was.
    t = j / DRIBBLE_FRICTION_COEFF
    ball.dribble_meet = player.pos + np.asarray(player.velocity, float)[:2] * t + d * roll
    ball.dribble_meet_tick = state.tick + int(round(max(DRIBBLE_TOUCH_INTERVAL, t)))
    if graded:
        # Out of his reach under the graded touch: a loose ball, both sides race for it.
        ball.state = "in_pass"
        ball.last_dribbler_id = None


def _miscontrol(player: Player, state: GameState) -> None:
    """The first touch he has pending fails: the ball squirms loose off him."""
    incoming = player.first_touch_velocity
    player.first_touch_speed = 0.0
    player.first_touch_velocity = None
    player.first_touch_height = 0.0
    if incoming is None:
        state.ball.pos = _at_his_feet(state.ball.pos, player.pos)
        return
    _loose_touch(player, state, incoming)


def _loose_touch(player: Player, state: GameState, incoming) -> None:
    """A fraction of the incoming pace, knocked off its line by up to
    MISCONTROL_SPREAD; he cannot retouch it for MISCONTROL_LOCKOUT ticks."""
    from .constants import (
        CAPTURE_RADIUS,
        MISCONTROL_LOCKOUT,
        MISCONTROL_RESTITUTION,
        MISCONTROL_SPREAD,
    )

    ball = state.ball
    spread = float(_luck.rng(state, "miscontrol", player).uniform(-MISCONTROL_SPREAD, MISCONTROL_SPREAD))
    loose = _rotate(np.asarray(incoming, float), spread) * MISCONTROL_RESTITUTION
    n = float(np.linalg.norm(loose))
    state.ball_prev_pos = None             # he touched it this tick
    player.has_ball = False
    ball.owner_id = None
    ball.velocity = loose
    ball.state = "in_pass" if n > 1e-9 else "stationary"
    ball.last_toucher_team_id = player.team_id
    ball.last_passer_id = None
    ball.intended_receiver_id = None
    if n > 1e-9:
        ball.pos = player.pos + loose / n * (CAPTURE_RADIUS + 0.3)
    ball.no_capture_id = player.player_id
    ball.no_capture_until = state.tick + MISCONTROL_LOCKOUT
    state.stats.player(state, player).touches += 1


def _decision_order(state: GameState) -> list[Player]:
    """Players sorted by how well placed they are to reach the ball.

    Ties break on player_id so the order is a pure function of the snapshot --
    reproducible regardless of roster list order.
    """
    ball_pos = state.ball.pos

    # Ties break on a per-match shuffled ranking rather than player_id: home
    # ids are 1-10 and away 12-21, so an id tie-break silently let a home
    # player commit first in every 50/50 race.
    rank = _tiebreak_rank(state)

    if kinematics.INERTIA:
        # Best placed = soonest there from how he is actually moving.
        everyone = state.all_players()
        movers = [p for p in everyone if p.speed > 1e-9]
        eta = {}
        if movers:
            t = kinematics.reach_ticks(
                np.array([p.pos for p in movers]), np.array([p.velocity for p in movers]),
                np.array([p.speed for p in movers]), ball_pos[None, :],
            )
            eta = {p.player_id: float(x) for p, x in zip(movers, t)}
        return sorted(
            everyone, key=lambda p: (eta.get(p.player_id, float("inf")), rank[p.player_id])
        )

    def key(p: Player) -> tuple[float, int]:
        if p.speed <= 1e-9:
            return (float("inf"), rank[p.player_id])
        return (float(np.linalg.norm(p.pos - ball_pos)) / p.speed, rank[p.player_id])

    return sorted(state.all_players(), key=key)


def _tiebreak_rank(state: GameState) -> dict[int, int]:
    """A stable, match-specific shuffle of player ids.

    Derived from the seeded RNG once per match and cached, so ordering stays
    deterministic for a given seed while carrying no home/away bias.
    """
    if state._tiebreak_rank is None:
        ids = [p.player_id for p in state.all_players()]
        order = _luck.rng(state, "tiebreak_order", per_match=True).permutation(len(ids))
        state._tiebreak_rank = {pid: int(order[i]) for i, pid in enumerate(ids)}
    return state._tiebreak_rank
