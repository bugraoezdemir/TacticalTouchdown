//! decisions/off_ball.py, the defending side and the keeper (lines 519-794 and 1823-3092), bit for bit.
//!
//! Python's module-level state lives in `Scratch` (the one the match owns, passed to every function):
//!  * `_ENGAGED` (who has left his zone to go at the ball this tick, per team)    -> `Scratch.engaged`
//!  * def_pool `_LAST` (a defender's last chosen spot)                            -> `Scratch.last`
//!  * the mind caches (`mind_at` / `mind_key`) that `_mind.of(team, X)` writes on X -> `Scratch.writes`, applied to the
//!    state by `Scratch::apply` (the public entry points `out_of_possession` and `gk_decision` do it themselves).
//! The tick_cache lookups are not ported (a cache: computed directly, the same numbers).  `_mind.cur` is the `m` argument
//! (the decider's mind), `_mind.of(team, player)` is `mind_of(st, sc, team_id, Some(player))`.
//! A player is given as his index into `GameState.players` (`usize`) where a mind is needed, else as `&Player`.
//!
//! LEFT OUT (switches off in both configurations): `_press_set` / COVER_PRESS (FB_COVER_PRESS=0), the ZONAL_MARKING=false
//! branch of `_out_of_possession`, TRIANGLE_RECOVERY=false in `_zone_centre_compute`, SOFT_BRANCH (`_soft`), DEF_POOL_HOOK.
//! kinematics.INERTIA is always on (the non-inertia branches are not ported).
//!
//! TEMPORARY COPIES of the other half (off_ball.rs, ported in fb_engine_wG): see the `// temporary copy of off_ball.<name>`
//! comments: replace at merge.

use crate::actions::OffBallAction;
use crate::ball_flight::{air_ticks, airborne, height_after, trajectory, within_reach};
use crate::ball_physics::{nominal_pass_speeds, travel_distance};
use crate::carrier_view::CarrierViews;
use crate::consts::constants::*;
use crate::consts::decisions_off_ball::{FRONT_MAN, GK_BISECTOR, GK_GROUND_READ, GK_SWEEP, GK_SWEEP_HORIZON, PACE_BAND_M,
                                        PACE_BAND_SPEED, STICKY_MARKS};
use crate::consts::decisions_shape_call::SHAPE_CALL;
use crate::consts::kinematics::INERTIA;
use crate::def_pool::{self, Last, PoolOption};
pub use crate::def_pool::clamp_to_pitch;
use crate::geometry::normalize;
use crate::interception::{caught_out, control_radius, keeper_reach, route_survival_many};
use crate::kinematics;
use crate::mind::{Mind, MindKind, ENGINE};
use crate::models::{Ball, BallState, GameState, Player, Position, Team};
use crate::num::{self, add, crt, distance, div, dot2, mul, np_clip, np_minimum, np_norm2, sub, py_max, py_min, py_pow, V2};
use crate::pursuit;
use crate::tunables::{ci, compactness_bias, defensive_bias, man_marking_bias, offensiveness_bias, press_aggression_bias};
use crate::value::{position_value, threat};
use pyo3::prelude::*;
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

const I_DANGER_PRESS_GAIN: usize = ci("DANGER_PRESS_GAIN");
const I_CLAIM_MARGIN_TICKS: usize = ci("CLAIM_MARGIN_TICKS");
const I_RECOVER_DEPTH: usize = ci("RECOVER_DEPTH");
const I_LINE_SHARE: usize = ci("LINE_SHARE");
const I_ZONE_RADIUS: usize = ci("ZONE_RADIUS");
const I_MARK_STANDOFF_FAR: usize = ci("MARK_STANDOFF_FAR");
const I_MARK_STANDOFF_NEAR: usize = ci("MARK_STANDOFF_NEAR");
const I_FRONT_MAN_TICKS: usize = ci("FRONT_MAN_TICKS");
const I_GK_SWEEP_MARGIN_TICKS: usize = ci("GK_SWEEP_MARGIN_TICKS");
const I_GK_ADVANCE: usize = ci("GK_ADVANCE");

// ---- scratch: the module-level state of Python ------------------------------------------------------------------

/// What the defending code keeps between calls (see the module doc).
pub struct Scratch {
    /// off_ball.SMOOTH_PACE (the configuration's)
    pub smooth_pace: std::cell::Cell<bool>,
    /// pending mind caches: (player index or None for the side, team id, (place, moment) key)
    writes: RefCell<Vec<(Option<usize>, i64, (i64, i64))>>,
    /// `_ENGAGED`: (team id, tick, ids in decision order)
    engaged: RefCell<Vec<(i64, i64, Vec<i64>)>>,
    /// def_pool `_LAST`
    pub last: RefCell<Last>,
    /// tick_cache: the answers shared within one decision phase (only while an epoch is open, as in Python)
    cache: RefCell<Option<EpochCache>>,
}

/// What Python's tick_cache memoises for this module: the danger level per team, a defender's zone centre, the zonal assignment.
#[derive(Default)]
struct EpochCache {
    danger_level: Vec<(i64, f64)>,
    zone_centre: HashMap<usize, (V2, bool)>,
    zonal: Vec<((i64, Option<i64>, Vec<i64>), Zonal)>,
}

impl Scratch {
    pub fn new(smooth_pace: bool) -> Self {
        Scratch { smooth_pace: std::cell::Cell::new(smooth_pace), writes: RefCell::new(Vec::new()), engaged: RefCell::new(Vec::new()), last: RefCell::new(HashMap::new()),
                  cache: RefCell::new(None) }
    }

    /// tick_cache.open_epoch(): a decision phase starts (the state must not change until `close_epoch`).  Optional: without
    /// it every answer is computed directly, with the same numbers.
    pub fn open_epoch(&self) {
        *self.cache.borrow_mut() = Some(EpochCache::default());
    }

    /// tick_cache.close_epoch().
    pub fn close_epoch(&self) {
        *self.cache.borrow_mut() = None;
    }

    /// Write the mind caches Python's `_mind.of` left on the players and sides.
    pub fn apply(&self, st: &mut GameState) {
        let now = st.tick;
        for (player, team_id, k) in self.writes.borrow_mut().drain(..) {
            match player {
                Some(i) => {
                    st.players[i].mind_at = now;
                    st.players[i].mind_key = Some(k);
                }
                None => {
                    let t = if st.home.team_id == team_id { &mut st.home } else { &mut st.away };
                    t.mind_at = now;
                    t.mind_key = Some(k);
                }
            }
        }
    }

    /// `_engaged_this_tick(state, team, committed)`: the ids engaged so far this tick (a copy; `engaged_push` adds).
    pub fn engaged_this_tick(&self, tick: i64, team_id: i64, committed_empty: bool) -> Vec<i64> {
        let mut e = self.engaged.borrow_mut();
        let pos = e.iter().position(|x| x.0 == team_id);
        match pos {
            Some(k) if !committed_empty && e[k].1 == tick => e[k].2.clone(),
            Some(k) => {
                e[k] = (team_id, tick, Vec::new());
                Vec::new()
            }
            None => {
                e.push((team_id, tick, Vec::new()));
                Vec::new()
            }
        }
    }

    /// `engaged.append(player_id)` on the list `_engaged_this_tick` returned.
    pub fn engaged_push(&self, team_id: i64, player_id: i64) {
        let mut e = self.engaged.borrow_mut();
        if let Some(k) = e.iter().position(|x| x.0 == team_id) {
            e[k].2.push(player_id);
        }
    }
}

/// mind.of(team, player) (`player` None: the side's own mind): `mind::of` without the cache writes; they are queued in
/// the scratch (the value is the same: positions and the moment do not change during the decision phase).
pub fn mind_of(st: &GameState, sc: &Scratch, team_id: i64, player: Option<usize>) -> Arc<Mind> {
    let _prof = crate::prof::scope("off_ball_def::mind_of");
    let now = st.tick;
    let home = st.home.team_id == team_id;
    let own = player.and_then(|i| st.players[i].mind.clone());
    let m = match own {
        Some(m) => m,
        None => {
            let t = if home { &st.home } else { &st.away };
            match &t.mind {
                Some(m) => m.clone(),
                None => return ENGINE.clone(),
            }
        }
    };
    let set = match &*m {
        MindKind::Plain(p) => return p.clone(),
        MindKind::Set(s) => s,
    };
    let t = if home { &st.home } else { &st.away };
    let (at, key) = match player {
        Some(i) => (st.players[i].mind_at, st.players[i].mind_key),
        None => (t.mind_at, t.mind_key),
    };
    if at == now {
        if let Some(k) = key {
            return set.variant(k.0, k.1);
        }
    }
    let pos = match player {
        Some(i) => st.players[i].pos,
        None => st.mind_ball.unwrap_or([PITCH_LENGTH / 2.0, PITCH_WIDTH / 2.0]),
    };
    let k = (crate::mind::place_class(pos, t.direction, PITCH_LENGTH, PITCH_WIDTH),
             crate::mind::moment_of(t.in_possession, t.won_tick, t.lost_tick, now));
    sc.writes.borrow_mut().push((player, team_id, k));
    set.variant(k.0, k.1)
}

// ---- small helpers ------------------------------------------------------------------------------------------------

#[inline]
fn own_goal_of(team: &Team) -> f64 {
    if team.direction == 1 { LEFT_GOAL_X } else { RIGHT_GOAL_X }
}

#[inline]
fn is_gk(p: &Player) -> bool {
    p.position == Position::GK
}

/// state.opponents_of(team_id) as players.
fn opponents<'a>(st: &'a GameState, team_id: i64) -> Vec<&'a Player> {
    crate::offside::opponents_of(st, team_id).iter().map(|&i| &st.players[i]).collect()
}

/// team.players as players.
fn squad<'a>(st: &'a GameState, team: &Team) -> Vec<&'a Player> {
    team.players.iter().map(|&i| &st.players[i]).collect()
}

/// state.get_ball_owner().
fn ball_owner(st: &GameState) -> Option<usize> {
    st.ball.owner_id.and_then(|id| st.idx(id))
}

/// np.hypot of two floats (the C library's).
#[inline]
fn nphyp(x: f64, y: f64) -> f64 {
    crt::c_hypot(x, y)
}

#[inline]
fn foresight() -> bool {
    kinematics::foresight(None, None)
}

// ---- temporary copies of the other half (off_ball.py 195-518, 795-1822) --------------------------------------------

/// temporary copy of off_ball._ramp: replace at merge
pub fn ramp(x: f64, cut: f64, band: f64) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::ramp");
    if band <= 0.0 {
        return if x > cut { 1.0 } else { 0.0 };
    }
    py_min(1.0, py_max(0.0, (x - cut) / band + 0.5))
}

/// temporary copy of off_ball._paced: replace at merge
pub fn paced(target: V2, share: f64) -> OffBallAction {
    let _prof = crate::prof::scope("off_ball_def::paced");
    let mut a = OffBallAction::to(target, share > 0.5);
    a.sprint_share = Some(share);
    a
}

/// temporary copy of off_ball._danger: replace at merge
pub fn danger(pos: V2, own_goal_x: f64) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::danger");
    let d = nphyp(pos[0] - own_goal_x, pos[1] - GOAL_CENTER_Y);
    py_min(1.0, py_max(0.0, (DANGER_FAR - d) / (DANGER_FAR - DANGER_NEAR)))
}

/// temporary copy of off_ball._dribbler: replace at merge
pub fn dribbler(st: &GameState, team: &Team) -> Option<usize> {
    let _prof = crate::prof::scope("off_ball_def::dribbler");
    let ball = &st.ball;
    if ball.state != BallState::InDribble || ball.last_dribbler_id.is_none() {
        return None;
    }
    let i = st.idx(ball.last_dribbler_id.unwrap())?;
    if st.players[i].team_id != team.team_id { Some(i) } else { None }
}

/// temporary copy of off_ball._ball_friction: replace at merge
pub fn ball_friction(ball: &Ball) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::ball_friction");
    match ball.state {
        BallState::InShot => SHOT_FRICTION_COEFF,
        BallState::InDribble => DRIBBLE_FRICTION_COEFF,
        _ => BALL_FRICTION_COEFF,
    }
}

/// temporary copy of off_ball._shot_line_weight: replace at merge
pub fn shot_line_weight(pos: V2, own_goal_x: f64) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::shot_line_weight");
    if !crate::consts::decisions_off_ball::SHOT_LINE {
        return 0.0;
    }
    let d = nphyp(pos[0] - own_goal_x, pos[1] - GOAL_CENTER_Y);
    py_min(1.0, py_max(0.0, (SHOT_LINE_FAR - d) / (SHOT_LINE_FAR - SHOT_LINE_NEAR)))
}

/// temporary copy of off_ball._running_at_goal: replace at merge
pub fn running_at_goal(carrier: &Player, own_goal_x: f64) -> bool {
    let _prof = crate::prof::scope("off_ball_def::running_at_goal");
    let to_goal = normalize(sub([own_goal_x, GOAL_CENTER_Y], carrier.pos));
    FRONT_MAN && dot2(carrier.velocity, to_goal) * TICK_RATE as f64 >= FRONT_MAN_RUN
}

/// temporary copy of off_ball._goal_side_of: replace at merge
pub fn goal_side_of(defender: &Player, carrier: &Player, own_goal_x: f64) -> bool {
    let _prof = crate::prof::scope("off_ball_def::goal_side_of");
    let to_goal = sub([own_goal_x, GOAL_CENTER_Y], carrier.pos);
    let length = np_norm2(to_goal);
    if length < 1e-9 {
        return true;
    }
    let ahead = dot2(sub(defender.pos, carrier.pos), to_goal) / length;
    ahead > GOAL_SIDE_MIN_AHEAD
}

/// temporary copy of off_ball._in_the_shot: replace at merge
pub fn in_the_shot(st: &GameState, player: &Player, carrier: &Player, own_goal_x: f64, engaged: &[i64]) -> bool {
    let _prof = crate::prof::scope("off_ball_def::in_the_shot");
    if shot_line_weight(carrier.pos, own_goal_x) <= 0.0 {
        return false;
    }
    if !goal_side_of(player, carrier, own_goal_x) {
        return false;
    }
    !engaged.iter().any(|&pid| pid != player.player_id && goal_side_of(st.get_player(pid).expect("player"), carrier, own_goal_x))
}

/// temporary copy of off_ball._should_engage: replace at merge
#[allow(clippy::too_many_arguments)]
pub fn should_engage(st: &GameState, m: &Mind, target: V2, t_arrive: f64, committed: &[(i64, V2)], pressing: f64,
                     carrier: Option<&Player>, own_goal_x: Option<f64>, danger: f64) -> bool {
    let _prof = crate::prof::scope("off_ball_def::should_engage");
    if t_arrive == f64::INFINITY {
        return false;
    }
    let claim_margin = m.vals[I_CLAIM_MARGIN_TICKS] * py_max(pressing, 1e-6);
    for &(pid, mate_target) in committed {
        let mate = match st.get_player(pid) {
            Some(p) => p,
            None => continue,
        };
        if mate.speed <= 1e-9 {
            continue;
        }
        if distance(mate_target, target) > CONTEST_SAME_POINT_RADIUS {
            continue;
        }
        if let (Some(c), Some(g)) = (carrier, own_goal_x) {
            if (danger > 0.0 || running_at_goal(c, g)) && !goal_side_of(mate, c, g) {
                continue;
            }
        }
        if eta(mate, target) + claim_margin < t_arrive {
            return false;
        }
    }
    true
}

/// temporary copy of off_ball.press_lane_share: replace at merge
pub fn press_lane_share(aggression: f64) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::press_lane_share");
    0.5 * (1.0 - crt::log2(aggression))
}

/// temporary copy of off_ball._best_outlet: replace at merge
pub fn best_outlet(st: &GameState, carrier: &Player, attacking_goal_x: f64) -> Option<V2> {
    // one function and one cache for both halves (off_ball._best_outlet with its _BEST_OUTLET)
    let k = st.idx(carrier.player_id).expect("carrier");
    crate::off_ball::best_outlet(st, k, attacking_goal_x)
}

/// temporary copy of off_ball._press_lane_spot: replace at merge
pub fn press_lane_spot(st: &GameState, player: &Player, carrier: &Player, attacking_goal_x: f64) -> Option<V2> {
    let _prof = crate::prof::scope("off_ball_def::press_lane_spot");
    let outlet = best_outlet(st, carrier, attacking_goal_x)?;
    let lane = sub(outlet, carrier.pos);
    let length = np_norm2(lane);
    let unit = div(lane, py_max(length, 1e-9));
    let along = dot2(sub(player.pos, carrier.pos), unit);
    Some(add(carrier.pos, mul(unit, py_min(length, py_max(PRESS_LANE_MIN_M, along)))))
}

/// temporary copy of off_ball._danger_level: replace at merge
pub fn danger_level(st: &GameState, team_id: i64, own_goal_x: f64) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::danger_level");
    // one function and one cache for both halves (off_ball._danger_level with its _DANGER_LEVEL)
    crate::off_ball::danger_level(st, team_id, own_goal_x)
}

/// `_danger_level` through the epoch cache (Python: once per team per tick)
pub fn danger_level_cached(st: &GameState, sc: &Scratch, team_id: i64, own_goal_x: f64) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::danger_level_cached");
    if let Some(c) = sc.cache.borrow().as_ref() {
        if let Some(hit) = c.danger_level.iter().find(|x| x.0 == team_id) {
            return hit.1;
        }
    }
    let v = danger_level(st, team_id, own_goal_x);
    if let Some(c) = sc.cache.borrow_mut().as_mut() {
        c.danger_level.push((team_id, v));
    }
    v
}

/// temporary copy of off_ball._shape_anchor (with a state): replace at merge
pub fn shape_anchor(st: &GameState, p: usize, team: &Team) -> V2 {
    let _prof = crate::prof::scope("off_ball_def::shape_anchor");
    let player = &st.players[p];
    let ball = &st.ball;
    let follow = COMPACT_SLIDE_NEUTRAL * py_pow(compactness_bias(player, team), COMPACT_SLIDE_GAIN);
    let slide_x = (ball.pos[0] - PITCH_LENGTH / 2.0) * py_min(0.95, SHAPE_BLOCK_SLIDE_X * follow);
    let slide_y = (ball.pos[1] - PITCH_WIDTH / 2.0) * py_min(0.95, SHAPE_BLOCK_SLIDE_Y * follow);
    let mut anchor = clamp_to_pitch(add(player.assigned_pos, [slide_x, slide_y]));
    let level = if we_have_the_ball(st, team) { crate::depth::offensive(team) } else { crate::depth::defensive(team) };
    let dx = crate::depth::station_shift(player, team, level);
    if dx != 0.0 {
        anchor = clamp_to_pitch(add(anchor, [dx, 0.0]));
    }
    hold_onside(anchor, crate::offside::onside_limit(st, team, None), team.direction)
}

/// temporary copy of off_ball._hold_shape: replace at merge
pub fn hold_shape(st: &GameState, sc: &Scratch, p: usize, team: &Team, pressing: f64, committed: &[(i64, V2)]) -> OffBallAction {
    let _prof = crate::prof::scope("off_ball_def::hold_shape");
    let player = &st.players[p];
    let (anchor, recovering) = zone_centre_with(st, sc, p, team, pressing);
    let anchor = spread_from_teammates(st, anchor, p, committed);
    let cut = if recovering { RECOVER_SPRINT_GAP } else { 10.0 };
    if sc.smooth_pace.get() {
        return paced(anchor, ramp(distance(player.pos, anchor), cut, PACE_BAND_M));
    }
    OffBallAction::to(anchor, distance(player.pos, anchor) > cut)
}

// ---- _out_of_possession and the pool -------------------------------------------------------------------------------

/// What a pool option plays (`DefOption.make`).
#[derive(Clone, Copy, Debug)]
enum Make {
    GoAtBall,
    MarkHisMan,
    Hold,
    MarkOther(usize),
    Cut(usize),
    Recover,
}

/// `DefOption`: kind, rule_order, opponent_id, eligible and action once resolved.
#[derive(Clone, Debug)]
pub struct DefOption {
    pub kind: String,
    pub rule_order: i64,
    pub opponent_id: Option<i64>,
    make: Make,
    pub eligible: Option<bool>,
    pub action: Option<OffBallAction>,
}

/// Everything `_defending_pool` closes over.
struct PoolCx<'a> {
    st: &'a GameState,
    sc: &'a Scratch,
    m: &'a Mind,
    player: usize,
    team: &'a Team,
    owner: Option<usize>,
    committed: &'a [(i64, V2)],
    engaged: &'a [i64],
    target: V2,
    t_arrive: f64,
    wait: bool,
    pressing: f64,
    own_goal_x: f64,
    danger: f64,
    full: bool,
}

impl DefOption {
    /// `resolve()`: work out whether the rules allow the option (`eligible`) and the action that plays it.
    fn resolve(&mut self, c: &PoolCx) -> bool {
        if self.eligible.is_none() {
            let (e, a) = make_option(self.make, c);
            self.eligible = Some(e);
            self.action = a;
        }
        self.eligible.unwrap()
    }
}

fn make_option(make: Make, c: &PoolCx) -> (bool, Option<OffBallAction>) {
    let st = c.st;
    let player = &st.players[c.player];
    let owner = c.owner.map(|i| &st.players[i]);
    let goal = [c.own_goal_x, GOAL_CENTER_Y];
    match make {
        Make::GoAtBall => {
            let ok = !c.wait
                && should_engage(st, c.m, c.target, c.t_arrive, c.committed, c.pressing, owner, Some(c.own_goal_x), c.danger)
                && may_leave_zone(st, c.sc, c.player, c.team, owner, c.own_goal_x, c.danger, c.target, c.t_arrive, c.engaged);
            if !ok && !c.full {
                return (false, None);
            }
            let first = c.engaged.is_empty();
            let in_shot = owner.is_some_and(|o| in_the_shot(st, player, o, c.own_goal_x, c.engaged));
            let aim = if (first || in_shot) && owner.is_some() { c.target } else { spread_from_teammates(st, c.target, c.player, c.committed) };
            let mut a = OffBallAction::to(aim, true);
            a.through = owner.is_none();
            a.press_velocity = owner.map(|o| o.velocity);
            (ok, Some(a))
        }
        Make::MarkHisMan => {
            let ex: BTreeSet<i64> = c.engaged.iter().copied().collect();
            let mark = mark_action(st, c.sc, c.player, c.team, owner, c.own_goal_x, &ex);
            (mark.is_some(), mark)
        }
        Make::Hold => {
            let kept: Vec<(i64, V2)> = if FRONT_MAN {
                c.committed.iter().copied().filter(|(pid, _)| !c.engaged.contains(pid)).collect()
            } else {
                c.committed.to_vec()
            };
            (true, Some(hold_shape(st, c.sc, c.player, c.team, defensive_bias(player, c.team), &kept)))
        }
        Make::MarkOther(oi) => {
            let o = &st.players[oi];
            let spot = add(o.pos, mul(normalize(sub(goal, o.pos)), DEF_MARK_GOALSIDE_M));
            let mut a = OffBallAction::to(clamp_to_pitch(spot), true);
            a.marking_id = Some(o.player_id);
            (false, Some(a))
        }
        Make::Cut(oi) => {
            let o = &st.players[oi];
            let owner = owner.expect("cut needs a carrier");
            let seg = sub(o.pos, owner.pos);
            let n2 = py_max(dot2(seg, seg), 1e-9);
            let f = py_min(0.8, py_max(0.2, dot2(sub(player.pos, owner.pos), seg) / n2));
            (false, Some(OffBallAction::to(clamp_to_pitch(add(owner.pos, mul(seg, f))), true)))
        }
        Make::Recover => {
            let ball = st.ball.pos;
            let spot = add(ball, mul(sub(goal, ball), DEF_RECOVER_SHARE));
            (false, Some(OffBallAction::to(clamp_to_pitch(spot), true)))
        }
    }
}

use crate::consts::decisions_off_ball::{DEF_EXTRA_MARKS, DEF_EXTRA_OUTLETS, DEF_MARK_GOALSIDE_M, DEF_RECOVER_SHARE};

/// `_defending_pool`: the options (unresolved).
fn defending_pool(c: &PoolCx) -> Vec<DefOption> {
    let st = c.st;
    let owner = c.owner.map(|i| &st.players[i]);
    let player = &st.players[c.player];
    let mut pool = vec![
        DefOption { kind: if owner.is_some() { "press" } else { "loose" }.into(), rule_order: 0, opponent_id: owner.map(|o| o.player_id),
                    make: Make::GoAtBall, eligible: None, action: None },
        DefOption { kind: "mark".into(), rule_order: 1, opponent_id: None, make: Make::MarkHisMan, eligible: None, action: None },
        DefOption { kind: "hold".into(), rule_order: 2, opponent_id: None, make: Make::Hold, eligible: None, action: None },
    ];
    if !c.full {
        return pool;
    }
    let opps: Vec<usize> = crate::offside::opponents_of(st, player.team_id)
        .iter()
        .copied()
        .filter(|&i| !is_gk(&st.players[i]) && owner.map_or(true, |o| st.players[i].player_id != o.player_id))
        .collect();
    // sorted(opps, key=distance)[:n]: stable
    let mut near = opps.clone();
    near.sort_by(|&a, &b| distance(st.players[a].pos, player.pos).partial_cmp(&distance(st.players[b].pos, player.pos)).unwrap_or(std::cmp::Ordering::Equal));
    for &oi in near.iter().take(DEF_EXTRA_MARKS as usize) {
        pool.push(DefOption { kind: "mark_other".into(), rule_order: 99, opponent_id: Some(st.players[oi].player_id), make: Make::MarkOther(oi),
                              eligible: None, action: None });
    }
    if let Some(o) = owner {
        let mut outlets = opps.clone();
        outlets.sort_by(|&a, &b| distance(st.players[a].pos, o.pos).partial_cmp(&distance(st.players[b].pos, o.pos)).unwrap_or(std::cmp::Ordering::Equal));
        for &oi in outlets.iter().take(DEF_EXTRA_OUTLETS as usize) {
            pool.push(DefOption { kind: "cut".into(), rule_order: 99, opponent_id: Some(st.players[oi].player_id), make: Make::Cut(oi),
                                  eligible: None, action: None });
        }
    }
    pool.push(DefOption { kind: "recover".into(), rule_order: 99, opponent_id: None, make: Make::Recover, eligible: None, action: None });
    pool
}

/// `_rule_pick(pool, resolve_all)`: the index (into the pool after dropping the options without an action) of the first
/// option, in rule order, that applies.  The pool is mutated as Python does.
fn rule_pick(pool: &mut Vec<DefOption>, resolve_all: bool, c: &PoolCx) -> usize {
    if resolve_all {
        for o in pool.iter_mut() {
            o.resolve(c);
        }
        pool.retain(|o| o.action.is_some());
    }
    let mut order: Vec<usize> = (0..pool.len()).filter(|&i| pool[i].rule_order < 99).collect();
    order.sort_by_key(|&i| pool[i].rule_order); // stable
    for i in order {
        if pool[i].resolve(c) {
            return i;
        }
    }
    panic!("hold always applies");
}

/// `_out_of_possession(player, state, team, owner, committed)`.  `m` is the decider's mind (`_mind.cur`, which is also
/// `_mind.of(team, player)`).  `views` and `state_id`: the carrier views (carrier_view.py) of the match and the id of
/// the state they were kept for.  `owner`: the ball owner (`state.get_ball_owner()`).  Applies the mind caches to `st`.
#[allow(clippy::too_many_arguments)]
pub fn out_of_possession_with(st: &mut GameState, sc: &Scratch, views: &CarrierViews, state_id: u64, m: &Mind, player: usize,
                         owner: Option<usize>, committed: &[(i64, V2)]) -> OffBallAction {
    let _prof = crate::prof::scope("off_ball_def::out_of_possession_with");
    let r = out_of_possession_ro(st, sc, views, state_id, m, player, owner, committed);
    sc.apply(st);
    r
}

#[allow(clippy::too_many_arguments)]
pub fn out_of_possession_ro(st: &GameState, sc: &Scratch, views: &CarrierViews, state_id: u64, m: &Mind, pi: usize,
                            owner: Option<usize>, committed: &[(i64, V2)]) -> OffBallAction {
    let _prof = crate::prof::scope("off_ball_def::out_of_possession_ro");
    let player = &st.players[pi];
    let team = st.team(player.team_id);
    let ball = &st.ball;
    let mut t_arrive = ticks_to_reach(player, ball.pos);
    let mut pressing = defensive_bias(player, team);
    let own_goal_x = own_goal_of(team);
    let danger = danger(ball.pos, own_goal_x);
    pressing *= 1.0 + m.vals[I_DANGER_PRESS_GAIN] * danger;

    let owner = match owner {
        Some(o) => Some(o),
        None => dribbler(st, team),
    };
    let target: V2;
    if owner.is_none() {
        let friction = ball_friction(ball);
        let attacking_goal_x = if team.direction == 1 { RIGHT_GOAL_X } else { LEFT_GOAL_X };
        let opps = opponents(st, player.team_id);
        let (t, ta) = pursuit::best_meeting_point(ball.pos, ball.velocity, friction, player, attacking_goal_x, &opps, 120, ball.height,
                                                  ball.vz, false, m);
        target = t;
        t_arrive = ta;
        if t_arrive <= 0.0 {
            t_arrive = ticks_to_reach(player, target);
        }
    } else {
        let o = &st.players[owner.unwrap()];
        let heading = normalize(o.velocity);
        let carrier_speed = np_norm2(o.velocity);
        let confidence = pursuit::prediction_confidence(carrier_speed, pursuit::carrier_straightness(o), t_arrive);
        let (_, cover) = crate::marginal::marginal_contribution(player, ball.pos, t_arrive, committed, st);
        let outlets = pursuit::opponent_outlets(st, o);
        let lam = pursuit::compute_lambda(confidence, cover, outlets, 1.0 + m.vals[I_DANGER_PRESS_GAIN] * danger);
        let mut tg = pursuit::aim_point(ball.pos, heading, carrier_speed, t_arrive, lam);
        let lead = tg;
        let share = press_lane_share(press_aggression_bias(player, team));
        if share > 0.0 && !(running_at_goal(o, own_goal_x) && goal_side_of(player, o, own_goal_x)) {
            if let Some(spot) = press_lane_spot(st, player, o, own_goal_x) {
                tg = add(tg, mul(sub(spot, tg), share));
            }
        }
        let (mut weight, mut base) = (danger, o.pos);
        if goal_side_of(player, o, own_goal_x) {
            let line = shot_line_weight(o.pos, own_goal_x);
            if line > weight {
                weight = line;
                base = lead;
            }
        }
        if weight > 0.0 {
            let to_goal = normalize(sub([own_goal_x, GOAL_CENTER_Y], base));
            let goal_side = add(base, mul(to_goal, GOAL_SIDE_STANDOFF));
            tg = add(tg, mul(sub(goal_side, tg), weight));
        }
        target = tg;
    }
    let target = clamp_to_pitch(target);
    let wait = owner.is_some() && !crate::depth::engage_here(team, ball.pos);

    // (ZONAL_MARKING is on in both configurations; the old branch is not ported.)
    let engaged = sc.engaged_this_tick(st.tick, team.team_id, committed.is_empty());
    // (COVER_PRESS is off in both configurations: not ported.)
    let scored = crate::consts::decisions_def_pool::DEF_POOL && owner.is_some();
    let full = scored;
    let cx = PoolCx { st, sc, m, player: pi, team, owner, committed, engaged: &engaged, target, t_arrive, wait, pressing, own_goal_x,
                      danger, full };
    let mut pool = defending_pool(&cx);
    let mut chosen: Option<(String, OffBallAction)> = None;
    if scored {
        chosen = choose_scored(&cx, &mut pool, views, state_id, sc);
    }
    let (kind, action) = match chosen {
        Some(x) => x,
        None => {
            let i = rule_pick(&mut pool, full, &cx);
            (pool[i].kind.clone(), pool[i].action.clone().expect("the chosen option has an action"))
        }
    };
    if kind == "press" || kind == "loose" || kind == "choke" {
        sc.engaged_push(team.team_id, player.player_id);
    }
    action
}

/// `_def_pool.choose(...)` over the resolved pool; the chosen option's (kind, action), or None (then the rules decide).
fn choose_scored(c: &PoolCx, pool: &mut Vec<DefOption>, views: &CarrierViews, state_id: u64, sc: &Scratch) -> Option<(String, OffBallAction)> {
    let st = c.st;
    let team = c.team;
    let view = views.of_opponents(st.tick, state_id, team.team_id);
    if c.owner.is_none() || view.is_none() || view.unwrap().options.is_empty() {
        return None;
    }
    let owner = &st.players[c.owner.unwrap()];
    // o.resolve() for every option; the ones without an action are dropped (choose does the same)
    for o in pool.iter_mut() {
        o.resolve(c);
    }
    // the options choose keeps, in order: an action, a kind of KINDS (or hold), not a press/loose while waiting
    let survivors: Vec<usize> = (0..pool.len())
        .filter(|&i| {
            let o = &pool[i];
            o.action.is_some()
                && (def_pool::KINDS.contains(&o.kind.as_str()) || o.kind == "hold")
                && !(c.wait && (o.kind == "press" || o.kind == "loose"))
        })
        .collect();
    let mut rpool: Vec<PoolOption> = pool
        .iter()
        .map(|o| PoolOption { kind: o.kind.clone(), rule_order: o.rule_order, opponent_id: o.opponent_id, eligible: o.eligible.unwrap(),
                              target: o.action.as_ref().map(|a| a.target_pos), made: false })
        .collect();
    let committed: Vec<(i64, Option<V2>)> = c.committed.iter().map(|&(p, s)| (p, Some(s))).collect();
    let player = &st.players[c.player];
    let mut centre_of = |d: &Player| -> V2 {
        let di = st.idx(d.player_id).expect("defender");
        zone_centre_with(st, sc, di, team, defensive_bias(d, team)).0
    };
    let mut zonal = |centres: &HashMap<i64, V2>, away: &BTreeSet<i64>| -> Vec<(i64, i64)> {
        let away_v: Vec<i64> = away.iter().copied().collect();
        let r = zonal_assignment(st, sc, team, Some(owner), &away_v, Some(centres));
        r.marks.iter().map(|&(did, ti)| (did, st.players[ti].player_id)).collect()
    };
    let mut last = sc.last.borrow_mut();
    let r = def_pool::choose(st, state_id, player, team, Some(owner), view, &committed, c.engaged, &mut rpool, c.own_goal_x, c.wait, c.m,
                             &mut last, &mut centre_of, &mut zonal);
    let (b, _u) = r?;
    let chosen = &rpool[b];
    if chosen.made {
        return Some((chosen.kind.clone(), OffBallAction::to(chosen.target.expect("a made option has its spot"), true)));
    }
    let before = rpool[..b].iter().filter(|o| !o.made).count();
    let orig = survivors[before];
    Some((chosen.kind.clone(), pool[orig].action.clone().unwrap()))
}

// ---- zone centre ----------------------------------------------------------------------------------------------------

/// `_zone_centre`: (the middle of the ground this player defends, whether he is recovering to it).  Python caches it per
/// tick; computed directly here.
pub fn zone_centre_with(st: &GameState, sc: &Scratch, p: usize, team: &Team, pressing: f64) -> (V2, bool) {
    let _prof = crate::prof::scope("off_ball_def::zone_centre_with");
    let _ = pressing; // part of Python's cache key only: `_zone_centre_compute` does not read it
    if let Some(c) = sc.cache.borrow().as_ref() {
        if let Some(hit) = c.zone_centre.get(&p) {
            return *hit;
        }
    }
    let r = zone_centre_compute(st, sc, p, team);
    if let Some(c) = sc.cache.borrow_mut().as_mut() {
        c.zone_centre.insert(p, r);
    }
    r
}

pub fn zone_centre_compute(st: &GameState, sc: &Scratch, p: usize, team: &Team) -> (V2, bool) {
    let _prof = crate::prof::scope("off_ball_def::zone_centre_compute");
    let player = &st.players[p];
    if SHAPE_CALL && !we_have_the_ball(st, team) {
        if let Some((_, call)) = st.shape_calls.iter().find(|(t, _)| *t == team.team_id) {
            return called_centre(st, p, team, call);
        }
    }
    let mut anchor = shape_anchor(st, p, team);
    let pull = (offensiveness_bias(player, team) - 1.0) * HOLD_BALL_PULL;
    let pull = py_min(HOLD_BALL_PULL_MAX, py_max(-HOLD_BALL_PULL_MAX, pull));
    if pull.abs() > 1e-9 {
        anchor = clamp_to_pitch(add(anchor, mul(sub(st.ball.pos, anchor), pull)));
    }
    let own_goal_x = own_goal_of(team);
    let level = danger_level_cached(st, sc, team.team_id, own_goal_x);
    let funnel = FUNNEL_MAX * (1.0 - crt::exp(-py_pow(level / FUNNEL_SCALE, FUNNEL_POWER)));
    if funnel > 1e-9 {
        let goal = [own_goal_x, GOAL_CENTER_Y];
        anchor = clamp_to_pitch(add(goal, mul(sub(anchor, goal), 1.0 - funnel)));
    }
    let mut recovering = false;
    // (TRIANGLE_RECOVERY is on in both configurations: the old line across the pitch is not ported.)
    if !is_outlet(st, p, team) {
        let ball = st.ball.pos;
        let to_goal = sub([own_goal_x, GOAL_CENTER_Y], ball);
        let dist = nphyp(to_goal[0], to_goal[1]);
        if dist > 1e-6 {
            let u = div(to_goal, dist);
            let dgr = danger(ball, own_goal_x);
            let need = py_min(mind_of(st, sc, team.team_id, Some(p)).vals[I_RECOVER_DEPTH], dist);
            let ahead = need - dot2(sub(anchor, ball), u);
            let mut strength = dgr;
            if ahead > 0.0 {
                strength = RECOVER_BASE + (1.0 - RECOVER_BASE) * dgr;
                anchor = add(anchor, mul(u, ahead * strength));
                recovering = strength > 0.0;
            }
            let depth = dot2(sub(anchor, ball), u);
            if strength > 0.0 && depth > 0.0 {
                let lateral = sub(sub(anchor, ball), mul(u, depth));
                let width = (GOAL_BOTTOM_Y - GOAL_TOP_Y) / 2.0 * py_min(depth, dist) / dist + RECOVER_TRIANGLE_MARGIN;
                let off = nphyp(lateral[0], lateral[1]);
                if off > width {
                    anchor = sub(anchor, mul(div(lateral, off), (off - width) * strength));
                }
            }
            anchor = clamp_to_pitch(anchor);
        }
    }
    (not_too_deep(st, sc, anchor, team), recovering)
}

/// `_called_centre`.
pub fn called_centre(st: &GameState, p: usize, team: &Team, call: &crate::models::ShapeCall) -> (V2, bool) {
    let _prof = crate::prof::scope("off_ball_def::called_centre");
    let player = &st.players[p];
    let station = crate::shape_call::called_station(st, p, call, team.direction, st.tick);
    let mut anchor = hold_onside(station, crate::offside::onside_limit(st, team, None), team.direction);
    let pull = (offensiveness_bias(player, team) - 1.0) * HOLD_BALL_PULL;
    let pull = py_min(HOLD_BALL_PULL_MAX, py_max(-HOLD_BALL_PULL_MAX, pull));
    if pull.abs() > 1e-9 {
        anchor = clamp_to_pitch(add(anchor, mul(sub(st.ball.pos, anchor), pull)));
    }
    (anchor, (player.pos[0] - anchor[0]) * team.direction as f64 > 0.0)
}

/// `_not_too_deep`.
pub fn not_too_deep(st: &GameState, sc: &Scratch, anchor: V2, team: &Team) -> V2 {
    let _prof = crate::prof::scope("off_ball_def::not_too_deep");
    let own_goal_x = own_goal_of(team);
    let goal = [own_goal_x, GOAL_CENTER_Y];
    let ball = st.ball.pos;
    let bg = sub(ball, goal);
    let ball_r = nphyp(bg[0], bg[1]);
    let weight = py_min(1.0, py_max(0.0, (LINE_FADE_FAR - ball_r) / (LINE_FADE_FAR - DANGER_FAR)));
    if weight <= 0.0 {
        return anchor;
    }
    let floor = py_max(STATION_MIN_FROM_GOAL, mind_of(st, sc, team.team_id, None).vals[I_LINE_SHARE] * ball_r);
    let out = sub(anchor, goal);
    let r = nphyp(out[0], out[1]);
    if r >= floor {
        return anchor;
    }
    let direction = if r > 1e-6 { div(out, r) } else { div(sub(ball, goal), py_max(ball_r, 1e-6)) };
    clamp_to_pitch(add(anchor, mul(direction, (floor - r) * weight)))
}

// ---- zonal marking --------------------------------------------------------------------------------------------------

/// The result of `_zonal_assignment`: the marks (defender id, the marked man's index) in assignment order, and the
/// zone centres (defender id, centre) of the defenders in squad order.
#[derive(Clone)]
pub struct Zonal {
    pub marks: Vec<(i64, usize)>,
    pub centres: Vec<(i64, V2)>,
}

impl Zonal {
    pub fn mark_of(&self, defender_id: i64) -> Option<usize> {
        self.marks.iter().find(|m| m.0 == defender_id).map(|m| m.1)
    }
    pub fn centre_of(&self, defender_id: i64) -> Option<V2> {
        self.centres.iter().find(|m| m.0 == defender_id).map(|m| m.1)
    }
}

/// fb_core `zonal_pairs`, moved in: the sticky marks kept first, then every (gap, defender, attacker) in sorted order
/// taken greedily while within reach.  Returns the (defender, attacker) indices in the order they were assigned.
#[allow(clippy::too_many_arguments)]
pub fn zonal_pairs(dpos: &[V2], centres: &[V2], tpos: &[V2], dangers: &[f64], settings: &[f64], radius: f64, w: f64, sticky_j: &[i64],
                   sticky: bool, keep: f64) -> Vec<(usize, usize)> {
    let _prof = crate::prof::scope("off_ball_def::zonal_pairs");
    let (nd, nt) = (dpos.len(), tpos.len());
    let gap = |i: usize, j: usize| {
        w * num::py_hypot(dpos[i][0] - tpos[j][0], dpos[i][1] - tpos[j][1])
            + (1.0 - w) * num::py_hypot(centres[i][0] - tpos[j][0], centres[i][1] - tpos[j][1])
    };
    let reach = |i: usize, j: usize| radius * (settings[i] + (1.0 - settings[i]).max(0.0) * dangers[j]);
    let mut out = Vec::new();
    let mut marked = vec![false; nd];
    let mut taken = vec![false; nt];
    if sticky {
        for i in 0..nd {
            let j = sticky_j[i];
            if j < 0 {
                continue;
            }
            let j = j as usize;
            if !taken[j] && gap(i, j) < keep * reach(i, j) {
                marked[i] = true;
                taken[j] = true;
                out.push((i, j));
            }
        }
    }
    let mut pairs: Vec<(f64, usize, usize)> = Vec::with_capacity(nd * nt);
    for i in 0..nd {
        for j in 0..nt {
            pairs.push((gap(i, j), i, j));
        }
    }
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    for (g, i, j) in pairs {
        if g >= reach(i, j) || marked[i] || taken[j] {
            continue;
        }
        marked[i] = true;
        taken[j] = true;
        out.push((i, j));
    }
    out
}

/// `_zonal_assignment(state, team, carrier, exclude, centres)`: share the attackers out among the defenders still holding
/// their zones.  `carrier`: the carrier (not anyone's mark).  `exclude`: ids of the defenders not in the sharing.
/// `centres`: given when the caller assigns repeatedly from one snapshot.
pub fn zonal_assignment(st: &GameState, sc: &Scratch, team: &Team, carrier: Option<&Player>, exclude: &[i64],
                        centres: Option<&HashMap<i64, V2>>) -> Zonal {
    let _prof = crate::prof::scope("off_ball_def::zonal_assignment");
    if centres.is_some() {
        return zonal_assignment_compute(st, sc, team, carrier, exclude, centres);
    }
    let mut ex: Vec<i64> = exclude.to_vec();
    ex.sort();
    ex.dedup();
    let key = (team.team_id, carrier.map(|c| c.player_id), ex);
    if let Some(c) = sc.cache.borrow().as_ref() {
        if let Some(hit) = c.zonal.iter().find(|x| x.0 == key) {
            return hit.1.clone();
        }
    }
    let r = zonal_assignment_compute(st, sc, team, carrier, exclude, None);
    if let Some(c) = sc.cache.borrow_mut().as_mut() {
        c.zonal.push((key, r.clone()));
    }
    r
}

/// `_zonal_assignment_compute`.
pub fn zonal_assignment_compute(st: &GameState, sc: &Scratch, team: &Team, carrier: Option<&Player>, exclude: &[i64],
                                centres: Option<&HashMap<i64, V2>>) -> Zonal {
    let _prof = crate::prof::scope("off_ball_def::zonal_assignment_compute");
    let own_goal = [own_goal_of(team), GOAL_CENTER_Y];
    let defenders: Vec<usize> = team.players.iter().copied()
        .filter(|&i| !is_gk(&st.players[i]) && !exclude.contains(&st.players[i].player_id))
        .collect();
    let threats: Vec<usize> = crate::offside::opponents_of(st, team.team_id).iter().copied()
        .filter(|&i| {
            let o = &st.players[i];
            !is_gk(o) && carrier.map_or(true, |c| o.player_id != c.player_id) && distance(o.pos, own_goal) < ZONE_THREAT_FAR
        })
        .collect();
    let cs: Vec<(i64, V2)> = defenders.iter().map(|&i| {
        let p = &st.players[i];
        let c = match centres.and_then(|m| m.get(&p.player_id)) {
            Some(c) => *c,
            None => zone_centre_with(st, sc, i, team, defensive_bias(p, team)).0,
        };
        (p.player_id, c)
    }).collect();
    if defenders.is_empty() || threats.is_empty() {
        return Zonal { marks: Vec::new(), centres: cs };
    }
    let dangers: Vec<f64> = threats.iter().map(|&t| danger(st.players[t].pos, own_goal[0])).collect();
    let dpos: Vec<V2> = defenders.iter().map(|&i| st.players[i].pos).collect();
    let cpos: Vec<V2> = cs.iter().map(|c| c.1).collect();
    let tpos: Vec<V2> = threats.iter().map(|&i| st.players[i].pos).collect();
    let settings: Vec<f64> = defenders.iter().map(|&i| man_marking_bias(&st.players[i], team)).collect();
    let sticky_j: Vec<i64> = defenders.iter().map(|&i| {
        match st.players[i].marking_id {
            Some(mid) => threats.iter().position(|&t| st.players[t].player_id == mid).map_or(-1, |j| j as i64),
            None => -1,
        }
    }).collect();
    let radius = mind_of(st, sc, team.team_id, None).vals[I_ZONE_RADIUS];
    let order = zonal_pairs(&dpos, &cpos, &tpos, &dangers, &settings, radius, ZONE_POS_WEIGHT, &sticky_j, STICKY_MARKS, MARK_KEEP);
    Zonal { marks: order.iter().map(|&(i, j)| (st.players[defenders[i]].player_id, threats[j])).collect(), centres: cs }
}

/// `_zone_reach`: how far from his ground a man can be and still be his.
pub fn zone_reach(st: &GameState, sc: &Scratch, defender: &Player, team: &Team, danger: f64) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::zone_reach");
    let setting = man_marking_bias(defender, team);
    mind_of(st, sc, team.team_id, None).vals[I_ZONE_RADIUS] * (setting + py_max(0.0, 1.0 - setting) * danger)
}

/// `_zone_gap`: how far `threat` is from this defender's ground.
pub fn zone_gap(defender: &Player, centre: V2, threat: &Player) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::zone_gap");
    ZONE_POS_WEIGHT * distance(defender.pos, threat.pos) + (1.0 - ZONE_POS_WEIGHT) * distance(centre, threat.pos)
}

/// `_zonal_mark`: (where to stand to defend my zone or None, how strongly I am marking).
pub fn zonal_mark(st: &GameState, sc: &Scratch, p: usize, team: &Team, carrier: Option<&Player>, own_goal_x: f64, exclude: &[i64]) -> (Option<V2>, f64) {
    let _prof = crate::prof::scope("off_ball_def::zonal_mark");
    let (spot, strength, _) = zonal_mark_detail(st, sc, p, team, carrier, own_goal_x, exclude);
    (spot, strength)
}

/// `_mark_action`: the move that marks my man, or None if I have none.
pub fn mark_action(st: &GameState, sc: &Scratch, p: usize, team: &Team, carrier: Option<&Player>, own_goal_x: f64,
                   exclude: &BTreeSet<i64>) -> Option<OffBallAction> {
    let _prof = crate::prof::scope("off_ball_def::mark_action");
    let player = &st.players[p];
    let ex: Vec<i64> = exclude.iter().copied().collect();
    let (spot, strength, man) = zonal_mark_detail(st, sc, p, team, carrier, own_goal_x, &ex);
    let spot = spot?;
    if strength <= 0.0 {
        return None;
    }
    let man = &st.players[man.unwrap()];
    let man_speed = nphyp(man.velocity[0], man.velocity[1]);
    let mut sprint = distance(player.pos, spot) > MARK_SPRINT_GAP || man_speed > JOG_SHARE * player.speed;
    let mut share = None;
    if sc.smooth_pace.get() {
        let s = py_max(ramp(distance(player.pos, spot), MARK_SPRINT_GAP, PACE_BAND_M),
                       ramp(man_speed, JOG_SHARE * player.speed, PACE_BAND_SPEED * player.speed));
        share = Some(s);
        sprint = s > 0.5;
    }
    Some(OffBallAction {
        target_pos: spot, sprint, pace: None, through: false, dive: false,
        press_velocity: if INERTIA { Some(mul(man.velocity, strength)) } else { None },
        marking_id: Some(man.player_id), sprint_share: share,
    })
}

/// `_zonal_mark_detail`: `_zonal_mark`, plus the man being marked (his index).
pub fn zonal_mark_detail(st: &GameState, sc: &Scratch, p: usize, team: &Team, carrier: Option<&Player>, own_goal_x: f64,
                         exclude: &[i64]) -> (Option<V2>, f64, Option<usize>) {
    let _prof = crate::prof::scope("off_ball_def::zonal_mark_detail");
    let player = &st.players[p];
    let z = zonal_assignment(st, sc, team, carrier, exclude, None);
    let mi = match z.mark_of(player.player_id) {
        Some(m) => m,
        None => return (None, 0.0, None),
    };
    let man = &st.players[mi];
    let centre = z.centre_of(player.player_id).expect("a defender's centre");
    let goal = [own_goal_x, GOAL_CENTER_Y];
    let from_goal = distance(man.pos, goal);
    let closeness = py_min(1.0, py_max(0.0, (ZONE_THREAT_FAR - from_goal) / (ZONE_THREAT_FAR - ZONE_THREAT_NEAR)));
    let dgr = danger(man.pos, own_goal_x);
    let mut reach = zone_reach(st, sc, player, team, dgr);
    if STICKY_MARKS && player.marking_id == Some(man.player_id) {
        reach *= MARK_KEEP;
    }
    let full = ZONE_FULL * reach / ZONE_RADIUS;
    let in_zone = py_min(1.0, py_max(0.0, (reach - zone_gap(player, centre, man)) / (reach - full)));
    let mut strength = in_zone * (ZONE_MARK_FLOOR + (1.0 - ZONE_MARK_FLOOR) * closeness);
    strength = py_pow(strength, 1.0 / man_marking_bias(player, team));
    strength = py_max(strength, dgr);
    let side = add(normalize(sub(goal, man.pos)), mul(normalize(sub(st.ball.pos, man.pos)), MARK_BALL_SIDE));
    let side = normalize(side);
    let mp = mind_of(st, sc, team.team_id, Some(p));
    let standoff = mp.vals[I_MARK_STANDOFF_FAR] + (mp.vals[I_MARK_STANDOFF_NEAR] - mp.vals[I_MARK_STANDOFF_FAR]) * closeness;
    let spot = add(man.pos, mul(side, standoff));
    (Some(clamp_to_pitch(add(centre, mul(sub(spot, centre), strength)))), strength, Some(mi))
}

/// `_first_collect_tick(state, players, horizon)`: the earliest tick at which any of `players` can reach the loose ball.
pub fn first_collect_tick(st: &GameState, players: &[&Player], horizon: usize) -> f64 {
    // tick_cache key ("first_collect", ids, horizon), only while an epoch is open (as Python)
    let ids: Vec<i64> = players.iter().map(|p| p.player_id).collect();
    let epoch = EPOCH.with(|e| e.get());
    if let Some(ep) = epoch {
        if let Some(v) = FIRST_COLLECT.with(|c| c.borrow().iter().find(|x| x.0 == ep && x.1 == ids && x.2 == horizon).map(|x| x.3)) {
            return v;
        }
    }
    let v = first_collect_tick_compute(st, players, horizon);
    if let Some(ep) = epoch {
        FIRST_COLLECT.with(|c| c.borrow_mut().push((ep, ids, horizon, v)));
    }
    v
}

thread_local! {
    /// the open tick_cache epoch (a counter), or None between decision phases
    static EPOCH: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    static EPOCH_N: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static FIRST_COLLECT: RefCell<Vec<(u64, Vec<i64>, usize, f64)>> = const { RefCell::new(Vec::new()) };
}

fn first_collect_tick_compute(st: &GameState, players: &[&Player], horizon: usize) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::first_collect_tick");
    let ball = &st.ball;
    let movers: Vec<&Player> = players.iter().copied().filter(|p| p.speed > 1e-9).collect();
    if movers.is_empty() {
        return f64::INFINITY;
    }
    let speed = np_norm2(ball.velocity);
    let k: Vec<f64> = (0..=horizon).map(|i| i as f64).collect();
    let mut low = vec![true; horizon + 1];
    let path: Vec<V2>;
    if airborne(ball.height, ball.vz) {
        let (p, hs) = trajectory(ball.pos, ball.velocity, ball.height, ball.vz, ball_friction(ball), horizon);
        let mut full = vec![ball.pos];
        full.extend(p);
        path = full;
        let now = ball.height <= if ball.vz > 0.0 { RISING_REACH } else { HEADER_HEIGHT };
        low = std::iter::once(now).chain(within_reach(ball.height, &hs, HEADER_HEIGHT)).collect();
    } else if speed > 1e-9 {
        let f = ball_friction(ball);
        let stop = speed / f;
        let dir = normalize(ball.velocity);
        path = k.iter().map(|&kv| {
            let kk = np_minimum(kv, stop.floor());
            let travelled = speed * kk - f * kk * (kk + 1.0) / 2.0;
            add(ball.pos, mul(dir, travelled))
        }).collect();
    } else {
        path = vec![ball.pos; horizon + 1];
    }
    // every other tick of the path (INERTIA)
    let mut i = 0;
    while i < path.len() {
        if low[i] {
            let kv = k[i];
            let reach = movers.iter().any(|m| {
                kinematics::reach_within(m.pos, m.velocity, m.speed, path[i], OUTFIELD_CONTROL_RADIUS, None, kv)
            });
            if reach {
                return kv;
            }
        }
        i += 2;
    }
    f64::INFINITY
}

/// `_may_leave_zone`: may this player leave his zone to go at the ball?
#[allow(clippy::too_many_arguments)]
pub fn may_leave_zone(st: &GameState, sc: &Scratch, p: usize, team: &Team, carrier: Option<&Player>, own_goal_x: f64, danger: f64,
                      _target: V2, t_arrive: f64, engaged: &[i64]) -> bool {
    let _prof = crate::prof::scope("off_ball_def::may_leave_zone");
    let player = &st.players[p];
    let others: Vec<i64> = engaged.iter().copied().filter(|&pid| pid != player.player_id).collect();
    let mind = mind_of(st, sc, team.team_id, Some(p));
    if others.is_empty() {
        if carrier.is_none() {
            return true;
        }
        let s = defensive_bias(player, team) * (1.0 + mind.vals[I_DANGER_PRESS_GAIN] * danger);
        return s >= 1.0 || t_arrive <= PRESS_FIRST_TICKS * s / (1.0 - s);
    }
    let carrier = match carrier {
        None => {
            let opps = opponents(st, team.team_id);
            return t_arrive <= first_collect_tick(st, &opps, 120);
        }
        Some(c) => c,
    };
    let mates: Vec<&Player> = others.iter().map(|&pid| st.get_player(pid).expect("a teammate")).collect();
    let in_front = danger > 0.0 || (running_at_goal(carrier, own_goal_x) && t_arrive <= mind.vals[I_FRONT_MAN_TICKS] * defensive_bias(player, team));
    if in_front && goal_side_of(player, carrier, own_goal_x) && !mates.iter().any(|m| goal_side_of(m, carrier, own_goal_x)) {
        return true;
    }
    let mut pressers = others.len() as i64;
    if in_front && pressers >= 2 && !goal_side_of(mates[0], carrier, own_goal_x) {
        pressers -= 1;
    }
    let extras = PRESS_EXTRA_PER_UNIT * py_max(0.0, defensive_bias(player, team) - 1.0);
    let whole = (extras + 1e-9).trunc() as i64;
    if pressers > whole && (pressers > whole + 1 || t_arrive > PRESS_EXTRA_WINDOW * (extras - whole as f64)) {
        return false;
    }
    let (_, strength) = zonal_mark(st, sc, p, team, Some(carrier), own_goal_x, &others);
    strength < MARK_KEEP_CLOSENESS
}

/// `_is_outlet`: the one player left up the pitch for the counter.
pub fn is_outlet(st: &GameState, p: usize, team: &Team) -> bool {
    let _prof = crate::prof::scope("off_ball_def::is_outlet");
    let outfield: Vec<usize> = team.players.iter().copied().filter(|&i| !is_gk(&st.players[i])).collect();
    if outfield.is_empty() {
        return false;
    }
    let mut top = outfield[0];
    for &i in &outfield[1..] {
        if st.players[i].pos[0] * team.direction as f64 > st.players[top].pos[0] * team.direction as f64 {
            top = i;
        }
    }
    st.players[top].player_id == st.players[p].player_id
}

/// `_we_have_the_ball`: is this move ours?
pub fn we_have_the_ball(st: &GameState, team: &Team) -> bool {
    let _prof = crate::prof::scope("off_ball_def::we_have_the_ball");
    match ball_owner(st) {
        Some(o) => st.players[o].team_id == team.team_id,
        None => st.ball.last_toucher_team_id == Some(team.team_id),
    }
}

/// `_hold_onside`: pull a candidate point back to the offside line, keeping its width.
pub fn hold_onside(point: V2, onside_x: f64, direction: i64) -> V2 {
    let _prof = crate::prof::scope("off_ball_def::hold_onside");
    let px = point[0];
    if (px - onside_x) * direction as f64 <= 0.0 {
        return point;
    }
    [onside_x, point[1]]
}

/// `_onside_factor`: how much a candidate point is discounted for straying offside.
pub fn onside_factor(st: &GameState, point: V2, team: &Team) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::onside_factor");
    let limit = crate::offside::onside_limit(st, team, None);
    let over = (point[0] - limit) * team.direction as f64;
    if over <= 0.0 {
        return 1.0;
    }
    let fade = py_max(0.0, 1.0 - over / OFFSIDE_FADE_DISTANCE);
    OFFSIDE_MIN_FACTOR + (1.0 - OFFSIDE_MIN_FACTOR) * fade
}

// ---- goalkeeper ------------------------------------------------------------------------------------------------------

/// `_gk_decision(player, state, own_goal_x, team)`.  Writes the keeper's leap (`leapt_at`, `leap_y`) and the mind caches
/// to `st`.
pub fn gk_decision_with(st: &mut GameState, sc: &Scratch, p: usize, own_goal_x: f64) -> OffBallAction {
    let _prof = crate::prof::scope("off_ball_def::gk_decision_with");
    let mut leap: Option<(i64, f64)> = None;
    let r = gk_decision_ro(st, sc, p, own_goal_x, &mut leap);
    if let Some((at, y)) = leap {
        st.players[p].leapt_at = at;
        st.players[p].leap_y = y;
    }
    sc.apply(st);
    r
}

/// As `gk_decision`, without writing: the keeper's new (leapt_at, leap_y) is returned through `leap`.
pub fn gk_decision_ro(st: &GameState, sc: &Scratch, p: usize, own_goal_x: f64, leap: &mut Option<(i64, f64)>) -> OffBallAction {
    let _prof = crate::prof::scope("off_ball_def::gk_decision_ro");
    let player = &st.players[p];
    let team = st.team(player.team_id);
    let ball = &st.ball;

    if ball.state == BallState::InShot {
        if let Some(crossing_y) = predict_goal_crossing_y(ball, own_goal_x) {
            let target_y = np_clip(crossing_y, GOAL_TOP_Y - 1.0, GOAL_BOTTOM_Y + 1.0);
            let mut target = [own_goal_x + 0.5 * team.direction as f64, target_y];
            if airborne(ball.height, ball.vz) && caught_out(player.pos, own_goal_x) {
                let mut a = OffBallAction::to(target, true);
                a.through = true;
                return a;
            }
            if crossing_height(ball, own_goal_x) > GK_HIGH_SHOT {
                if ((st.tick - ball.struck_tick) as f64) < GK_REACTION_TICKS {
                    let mut a = OffBallAction::to(player.pos, false);
                    a.dive = true;
                    a.pace = Some(0.0);
                    return a;
                }
                let (mut leapt_at, mut leap_y) = (player.leapt_at, player.leap_y);
                if leapt_at != ball.struck_tick && (own_goal_x - ball.pos[0]) / ball.velocity[0] <= GK_LEAP_TICKS {
                    leapt_at = ball.struck_tick;
                    leap_y = target_y;
                    *leap = Some((leapt_at, leap_y));
                }
                if leapt_at == ball.struck_tick {
                    target[1] = leap_y;
                }
                let mut a = OffBallAction::to(target, true);
                a.dive = true;
                a.pace = Some(GK_DIVE_SPEED);
                return a;
            }
            if GK_GROUND_READ {
                if ((st.tick - ball.struck_tick) as f64) < GK_REACTION_TICKS {
                    let mut a = OffBallAction::to(player.pos, false);
                    a.dive = true;
                    a.pace = Some(0.0);
                    return a;
                }
                let mut a = OffBallAction::to(target, true);
                a.dive = true;
                a.pace = Some(GK_DIVE_SPEED);
                return a;
            }
            let mut a = OffBallAction::to(target, true);
            a.dive = true;
            return a;
        }
    }

    if GK_SWEEP && ball.owner_id.is_none() && ball.state != BallState::InShot {
        if let Some(action) = gk_loose_ball(st, sc, p, own_goal_x) {
            return action;
        }
    }
    if ball.owner_id.is_none() && distance(ball.pos, player.pos) < 10.0 {
        return OffBallAction::to(ball.pos, true);
    }

    let target = gk_spot(st, sc, ball.pos, own_goal_x, team);
    let owner = ball_owner(st);
    let moving = match owner {
        Some(o) => st.players[o].velocity,
        None => ball.velocity,
    };
    let tracking = sub(gk_spot(st, sc, add(ball.pos, moving), own_goal_x, team), target);
    let urgent = danger(ball.pos, own_goal_x) > 0.0;
    let share = if sc.smooth_pace.get() { Some(if urgent { 1.0 } else { ramp(distance(player.pos, target), 4.0, PACE_BAND_M) }) } else { None };
    OffBallAction {
        target_pos: target, sprint: urgent || distance(player.pos, target) > 4.0, pace: None, through: false, dive: false,
        press_velocity: if INERTIA && urgent { Some(tracking) } else { None }, marking_id: None, sprint_share: share,
    }
}

/// `_gk_loose_ball`.
pub fn gk_loose_ball(st: &GameState, sc: &Scratch, p: usize, own_goal_x: f64) -> Option<OffBallAction> {
    let _prof = crate::prof::scope("off_ball_def::gk_loose_ball");
    let player = &st.players[p];
    let team = st.team(player.team_id);
    let ball = &st.ball;
    let friction = ball_friction(ball);
    let reach = keeper_reach(player, 0.0);
    let (path, hs) = ball_path(ball, friction, GK_SWEEP_HORIZON as usize)?;
    // Heading into his goal?
    let beyond: Vec<bool> = path.iter().map(|q| (q[0] - own_goal_x) * team.direction as f64 <= 0.0).collect();
    if let Some(k) = beyond.iter().position(|&b| b) {
        let y = path[k][1];
        if GOAL_TOP_Y - 0.3 <= y && y <= GOAL_BOTTOM_Y + 0.3 && hs[k] <= CROSSBAR_HEIGHT {
            let (mut meet, _t) = pursuit::ball_intercept_point(ball.pos, ball.velocity, friction, player, k.max(1), ball.height, ball.vz, reach, false);
            if (meet[0] - own_goal_x) * (team.direction as f64) < 0.5 {
                meet = [own_goal_x + 0.5 * team.direction as f64, np_clip(y, GOAL_TOP_Y, GOAL_BOTTOM_Y)];
            }
            return Some(OffBallAction::to(meet, true));
        }
    }
    // His to claim?
    if !path.iter().step_by(5).any(|&pt| crate::physics::in_penalty_area(pt, own_goal_x)) {
        return None;
    }
    let (meet, t_me) = pursuit::ball_intercept_point(ball.pos, ball.velocity, friction, player, GK_SWEEP_HORIZON as usize, ball.height, ball.vz,
                                                     reach, true);
    if t_me >= GK_SWEEP_HORIZON as f64 || !crate::physics::in_penalty_area(meet, own_goal_x) {
        return None;
    }
    let mut t_opp = f64::INFINITY;
    for o in opponents(st, player.team_id) {
        if is_gk(o) {
            continue;
        }
        let t = pursuit::ball_intercept_point(ball.pos, ball.velocity, friction, o, GK_SWEEP_HORIZON as usize, ball.height, ball.vz,
                                              control_radius(o), true).1;
        t_opp = py_min(t_opp, t);
    }
    let mut margin = mind_of(st, sc, team.team_id, Some(p)).vals[I_GK_SWEEP_MARGIN_TICKS];
    if st.aerial {
        // A high ball (GameState.aerial): his hands reach above any head and win a level race.
        let k = ((t_me.round_ties_even() as i64).max(1).min(hs.len() as i64) - 1) as usize;
        if hs[k] > CONTROL_HEIGHT {
            margin = 0.0;
        }
    }
    if t_me + margin > t_opp {
        return None;
    }
    let mate_id = if ball.state == BallState::InPass { ball.intended_receiver_id } else { None };
    if let Some(mid) = mate_id {
        if mid != player.player_id {
            let mate = st.get_player(mid).expect("the intended receiver");
            if mate.team_id == player.team_id {
                let t_mate = pursuit::ball_intercept_point(ball.pos, ball.velocity, friction, mate, GK_SWEEP_HORIZON as usize, ball.height,
                                                           ball.vz, control_radius(mate), true).1;
                if t_mate < t_opp {
                    return None;
                }
            }
        }
    }
    Some(OffBallAction::to(meet, true))
}

/// `_ball_path`: the ball's next `horizon` positions and heights (its own physics), or None when it is not moving.
pub fn ball_path(ball: &Ball, friction: f64, horizon: usize) -> Option<(Vec<V2>, Vec<f64>)> {
    let _prof = crate::prof::scope("off_ball_def::ball_path");
    if airborne(ball.height, ball.vz) {
        return Some(trajectory(ball.pos, ball.velocity, ball.height, ball.vz, friction, horizon));
    }
    let speed = nphyp(ball.velocity[0], ball.velocity[1]);
    if speed < 1e-6 {
        return None;
    }
    let u = div(ball.velocity, speed);
    let path = (1..=horizon).map(|t| add(ball.pos, mul(u, travel_distance(speed, friction, t as f64)))).collect();
    Some((path, vec![0.0; horizon]))
}

/// `_gk_spot`: where the keeper stands.
pub fn gk_spot(st: &GameState, sc: &Scratch, ball_pos: V2, own_goal_x: f64, team: &Team) -> V2 {
    let _prof = crate::prof::scope("off_ball_def::gk_spot");
    let goal = [own_goal_x, GOAL_CENTER_Y];
    let mut hit = goal;
    if GK_BISECTOR {
        let to_top = normalize(sub([own_goal_x, GOAL_TOP_Y], ball_pos));
        let to_bottom = normalize(sub([own_goal_x, GOAL_BOTTOM_Y], ball_pos));
        let half = add(to_top, to_bottom);
        if half[0].abs() > 1e-9 {
            let t = (own_goal_x - ball_pos[0]) / half[0];
            hit = [own_goal_x, ball_pos[1] + t * half[1]];
        }
    }
    let mut u = normalize(sub(ball_pos, hit));
    if nphyp(u[0], u[1]) < 1e-9 {
        u = [team.direction as f64, 0.0];
    }
    let mut spot = add(hit, mul(u, mind_of(st, sc, team.team_id, None).vals[I_GK_ADVANCE]));
    let line = own_goal_x + 0.5 * team.direction as f64;
    if (spot[0] - line) * (team.direction as f64) < 0.0 {
        spot[0] = line;
    }
    spot
}

/// `_predict_goal_crossing_y`.
pub fn predict_goal_crossing_y(ball: &Ball, goal_x: f64) -> Option<f64> {
    let _prof = crate::prof::scope("off_ball_def::predict_goal_crossing_y");
    let vx = ball.velocity[0];
    if vx.abs() < 1e-9 {
        return None;
    }
    let t = (goal_x - ball.pos[0]) / vx;
    if t < 0.0 {
        return None;
    }
    if crossing_height(ball, goal_x) > CROSSBAR_HEIGHT + GK_LEAVE_OVER_BAR {
        return None;
    }
    Some(ball.pos[1] + ball.velocity[1] * t)
}

/// `_crossing_height`: how high the ball is when it reaches the line; below 0, it has landed.
pub fn crossing_height(ball: &Ball, goal_x: f64) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::crossing_height");
    let mut t = (goal_x - ball.pos[0]) / ball.velocity[0];
    if airborne(ball.height, ball.vz) && t > 0.0 {
        let pace = nphyp(ball.velocity[0], ball.velocity[1]);
        t = air_ticks(pace, pace * t);
        if !t.is_finite() {
            return f64::NEG_INFINITY;
        }
    }
    height_after(ball.height, ball.vz, t)
}

/// `_shot_threatens`: is this shot travelling toward our goal?
pub fn shot_threatens(ball: &Ball, own_goal_x: f64) -> bool {
    let _prof = crate::prof::scope("off_ball_def::shot_threatens");
    (own_goal_x - ball.pos[0]) * ball.velocity[0] > 0.0
}

/// `_intercept_action`.
pub fn intercept_action(player: &Player, ball: &Ball) -> Option<OffBallAction> {
    let _prof = crate::prof::scope("off_ball_def::intercept_action");
    let ball_dir = normalize(ball.velocity);
    if np_norm2(ball_dir) < 1e-9 {
        return None;
    }
    let proj = dot2(sub(player.pos, ball.pos), ball_dir);
    if proj <= 0.0 {
        return None;
    }
    Some(OffBallAction::to(clamp_to_pitch(add(ball.pos, mul(ball_dir, proj))), true))
}

// ---- utilities ----------------------------------------------------------------------------------------------------------

/// `_ticks_to_reach`.
pub fn ticks_to_reach(player: &Player, point: V2) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::ticks_to_reach");
    if player.speed <= 1e-9 {
        return f64::INFINITY;
    }
    eta(player, point)
}

/// `_spacing_radius`.
pub fn spacing_radius(st: &GameState, player: &Player) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::spacing_radius");
    TEAMMATE_SPACING_RADIUS / compactness_bias(player, st.team(player.team_id))
}

/// `_teammate_spacing`.
pub fn teammate_spacing(st: &GameState, point: V2, p: usize, committed: Option<&[(i64, V2)]>) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::teammate_spacing");
    let player = &st.players[p];
    let claimed = |id: i64, default: V2| -> V2 {
        // dict(committed): a later entry of the same id wins
        committed.and_then(|c| c.iter().rev().find(|(pid, _)| *pid == id)).map_or(default, |x| x.1)
    };
    let radius = spacing_radius(st, player);
    let mut worst = 1.0;
    for mate in pursuit::teammates_of(st, player) {
        let gap = distance(point, claimed(mate.player_id, mate.pos));
        if gap >= radius {
            continue;
        }
        worst = py_min(worst, gap / radius);
    }
    py_max(TEAMMATE_SPACING_FLOOR, worst)
}

/// `_spread_from_teammates`: nudge a target off ground a teammate has claimed.
pub fn spread_from_teammates(st: &GameState, target: V2, p: usize, committed: &[(i64, V2)]) -> V2 {
    let _prof = crate::prof::scope("off_ball_def::spread_from_teammates");
    let player = &st.players[p];
    let radius = spacing_radius(st, player);
    let mut target = target;
    for &(pid, spot) in committed {
        let mut offset = sub(target, spot);
        let mut gap = nphyp(offset[0], offset[1]);
        if gap >= radius {
            continue;
        }
        if gap < 1e-6 {
            let sign = if player.player_id > pid { 1.0 } else { -1.0 };
            offset = [0.0, sign];
            gap = 1.0;
        }
        let push = (radius - gap) * TEAMMATE_SPREAD_STRENGTH;
        target = add(target, mul(div(offset, gap), push));
    }
    clamp_to_pitch(target)
}

/// `_ball_is_contested`: is an opponent close enough to this loose ball to make it a race?
pub fn ball_is_contested(st: &GameState, player: &Player) -> bool {
    let _prof = crate::prof::scope("off_ball_def::ball_is_contested");
    if player.speed <= 1e-9 {
        return true;
    }
    let mine = eta_to_ball(st, player);
    for o in opponents(st, player.team_id) {
        if o.speed <= 1e-9 {
            continue;
        }
        if eta_to_ball(st, o) <= mine + CONTEST_MARGIN_TICKS {
            return true;
        }
    }
    false
}

/// `_eta_to_ball`: ticks for `player` to reach the ball where it lies now (Python caches all 22 per tick).
pub fn eta_to_ball(st: &GameState, player: &Player) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::eta_to_ball");
    kinematics::reach_ticks(player.pos, player.velocity, player.speed, st.ball.pos, 0.0, None)
}

/// `_eta`: ticks for `player` to reach `point` from his actual motion.
pub fn eta(player: &Player, point: V2) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::eta");
    kinematics::reach_ticks(player.pos, player.velocity, player.speed, point, 0.0, kinematics::face_if(player, foresight()))
}

/// `_etas`: `_eta` to many points.
pub fn etas(player: &Player, points: &[V2]) -> Vec<f64> {
    let _prof = crate::prof::scope("off_ball_def::etas");
    points.iter().map(|&q| eta(player, q)).collect()
}

/// `_just_passed_safely`.
pub fn just_passed_safely(st: &GameState, player: &Player) -> bool {
    let _prof = crate::prof::scope("off_ball_def::just_passed_safely");
    let ball = &st.ball;
    if ball.last_passer_id != Some(player.player_id) {
        return false;
    }
    if (st.tick - ball.last_pass_tick) as f64 > ONE_TWO_WINDOW_TICKS {
        return false;
    }
    if ball.owner_id.is_some() {
        return false;
    }
    teammate_is_favourite(st, player)
}

/// `ball_progression`: how fast the ball is advancing toward the goal this team attacks, m/tick.
pub fn ball_progression(ball: &Ball, team: &Team) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::ball_progression");
    ball.velocity[0] * team.direction as f64
}

/// `_breaking_forward`: how strongly a break is on, in [0, 1].
pub fn breaking_forward(ball: &Ball, team: &Team) -> f64 {
    let _prof = crate::prof::scope("off_ball_def::breaking_forward");
    let rate = ball_progression(ball, team);
    if rate <= ATTACK_CALL_MIN_RATE {
        return 0.0;
    }
    let span = py_max(1e-6, ATTACK_CALL_FULL_RATE - ATTACK_CALL_MIN_RATE);
    py_min(1.0, (rate - ATTACK_CALL_MIN_RATE) / span)
}

/// `_our_ball_in_flight`: is a loose ball ours to support rather than to chase?
pub fn our_ball_in_flight(st: &GameState, player: &Player) -> bool {
    let _prof = crate::prof::scope("off_ball_def::our_ball_in_flight");
    let ball = &st.ball;
    if ball.last_toucher_team_id != Some(player.team_id) {
        return false;
    }
    if nphyp(ball.velocity[0], ball.velocity[1]) < 1e-6 {
        return false;
    }
    teammate_is_favourite(st, player)
}

/// `_is_our_best_collector(player, state, at)`.
pub fn is_our_best_collector(st: &GameState, player: &Player, at: Option<V2>) -> bool {
    let _prof = crate::prof::scope("off_ball_def::is_our_best_collector");
    let target = at.unwrap_or(st.ball.pos);
    if player.speed <= 1e-9 {
        return false;
    }
    let taker_id = st.ball.restart_taker_id;
    if taker_id == Some(player.player_id) {
        return false;
    }
    let etf = |p: &Player| -> f64 { if at.is_none() { eta_to_ball(st, p) } else { eta(p, target) } };
    let mine = etf(player);
    for mate in pursuit::teammates_of(st, player) {
        if mate.speed <= 1e-9 || Some(mate.player_id) == taker_id {
            continue;
        }
        if etf(mate) < mine {
            return false;
        }
    }
    true
}

/// `_can_win_the_ball`: can THIS player reach the loose ball before any opponent?
pub fn can_win_the_ball(st: &GameState, player: &Player) -> bool {
    let _prof = crate::prof::scope("off_ball_def::can_win_the_ball");
    if player.speed <= 1e-9 {
        return false;
    }
    let mine = eta_to_ball(st, player);
    for o in opponents(st, player.team_id) {
        if o.speed <= 1e-9 {
            continue;
        }
        if eta_to_ball(st, o) < mine {
            return false;
        }
    }
    true
}

/// `_teammate_is_favourite`: will one of our players reach this loose ball clearly before any of theirs?
pub fn teammate_is_favourite(st: &GameState, player: &Player) -> bool {
    let _prof = crate::prof::scope("off_ball_def::teammate_is_favourite");
    let mut ours = f64::INFINITY;
    for mate in pursuit::teammates_of(st, player) {
        if mate.speed <= 1e-9 {
            continue;
        }
        ours = py_min(ours, eta_to_ball(st, mate));
    }
    let mut theirs = f64::INFINITY;
    for o in opponents(st, player.team_id) {
        if o.speed <= 1e-9 {
            continue;
        }
        theirs = py_min(theirs, eta_to_ball(st, o));
    }
    ours + ONE_TWO_SAFETY_TICKS < theirs
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::off_ball_def_twins::register(m)
}


// ---- the entry points in the form off_ball_decision calls them -------------------------------------------------------
// The defending code needs a `Scratch` (the per-tick `engaged` list, def_pool's `_LAST`, the mind caches), the carrier
// views and the state id.  `Ctx` has no room for them yet, so they live in a thread-local until the merge moves them into
// `Ctx`: `set_views` / `set_state_id` are what the carrier's decision (carrier_view.keep) and the match setup must call.

thread_local! {
    static DEF: (Scratch, RefCell<CarrierViews>, std::cell::Cell<u64>) = (Scratch::new(false), RefCell::new(CarrierViews::new()), std::cell::Cell::new(0));
}

/// Hand the carrier views of the match (carrier_view._VIEWS) to the defenders: call after every `CarrierViews::keep`.
pub fn set_views(v: &CarrierViews) {
    DEF.with(|d| *d.1.borrow_mut() = v.clone());
}

/// Python's `id(state)` for the match (the views are valid for one state id).
pub fn set_state_id(id: u64) {
    DEF.with(|d| d.2.set(id));
}

/// The match's id as set by `set_state_id`.
pub fn state_id() -> u64 {
    DEF.with(|d| d.2.get())
}

/// `_out_of_possession(player, state, team, owner, committed)`; `m` = the decider's mind (`_mind.cur`).
pub fn out_of_possession(st: &mut GameState, ctx: &mut crate::config::Ctx, m: &Mind, pi: usize, owner: Option<usize>,
                         committed: &[(i64, V2)]) -> OffBallAction {
    let _prof = crate::prof::scope("off_ball_def::out_of_possession");
    DEF.with(|d| {
        // Scratch.smooth_pace is plain data: set it from the run's configuration
        let sc = &d.0;
        sc.smooth_pace.set(ctx.cfg.smooth_pace);
        out_of_possession_with(st, sc, &d.1.borrow(), d.2.get(), m, pi, owner, committed)
    })
}

/// `_gk_decision(player, state, own_goal_x, team)`.
pub fn gk_decision(st: &mut GameState, ctx: &mut crate::config::Ctx, _m: &Mind, pi: usize, own_goal_x: f64) -> OffBallAction {
    let _prof = crate::prof::scope("off_ball_def::gk_decision");
    DEF.with(|d| {
        let sc = &d.0;
        sc.smooth_pace.set(ctx.cfg.smooth_pace);
        gk_decision_with(st, sc, pi, own_goal_x)
    })
}

/// `_zone_centre(player, state, team, pressing)`: (anchor, recovering).
pub fn zone_centre(st: &mut GameState, ctx: &mut crate::config::Ctx, _m: &Mind, pi: usize, pressing: f64) -> (V2, bool) {
    let _prof = crate::prof::scope("off_ball_def::zone_centre");
    DEF.with(|d| {
        let sc = &d.0;
        sc.smooth_pace.set(ctx.cfg.smooth_pace);
        let team_id = st.players[pi].team_id;
        let r = zone_centre_with(st, sc, pi, st.team(team_id), pressing);
        sc.apply(st);
        r
    })
}

/// tick_cache.open_epoch() / close_epoch() for the defending half's shared answers (danger level, zone centres, the
/// zonal assignment), around a decision phase as game_loop does.
pub fn open_epoch() {
    DEF.with(|d| d.0.open_epoch());
    let n = EPOCH_N.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    EPOCH.with(|e| e.set(Some(n)));
    FIRST_COLLECT.with(|c| c.borrow_mut().clear());
}
pub fn close_epoch() {
    DEF.with(|d| d.0.close_epoch());
    EPOCH.with(|e| e.set(None));
    FIRST_COLLECT.with(|c| c.borrow_mut().clear());
}
