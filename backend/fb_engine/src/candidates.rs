//! decisions/candidates.py, bit for bit: every option the man on the ball is offered (shots, passes, crosses, lofted
//! balls, balls into space, dribbles at three paces, hold) as `Candidate`s, in Python's order.
//!
//! Port notes (Workplan WP11, porter F):
//! * switches taken from the generated consts (all on by default): LOFTED_SHOTS, BENT_SHOTS, SHOT_AIM,
//!   AIM_IN_THE_AIR, OWN_MOMENTUM, TOUCH_TIME, CLIP_RUNWAY, CROSS_REASONING, FLANK_BALLS_ARE_CROSSES, RUNWAY_RUST,
//!   pace::PACE; runs::RUNNER_CALLS is on, so the called run (playmaking.find_signal_target) is not offered.
//! * LEFT OUT: the `else` branch of the dribbles (DRIBBLE_TOUCH_MODEL off: eight fixed directions at DRIBBLE_SPEED);
//!   the Python fallback of `_runway_leads` when fb_core's `runway_leads` is absent (FB_RUST=1 in both configurations).
//! * `_mind.cur.NAME` is the decider's mind, handed in as `mind: &Mind`; `_mind.of(team, player)` is looked up
//!   (cached per tick on the holder, as Python), so the builders take `&mut GameState`.
//! * tick_cache lookups are only caches: computed directly.

use crate::ball_flight::{air_eq, air_pace, chip_launch, drive_launch, loft_launch};
use crate::ball_physics::{nominal_pass_speed, speed_for_arrival, travel_ticks};
use crate::consts::decisions_candidates::P_DRIBBLE_ANGLES_16;
use crate::consts::constants as C;
use crate::consts::decisions_candidates as K;
use crate::consts::decisions_pace::PACE;
use crate::geometry::normalize;
use crate::interception::{route_survival, SurvOpts};
use crate::kinematics;
use crate::mind::{self, Mind};
use crate::models::{AttackCall, GameState, Player, Position, Team};
use crate::num::{degrees, dot2, np_maximum, np_norm2, py_hypot, py_max, py_min, radians, V2, crt};
use crate::offside::is_offside_position;
use crate::tunables::ci;
use crate::value::position_value;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

pub use crate::control::{dribble_nudge, dribble_top_speed};

const I_RUNWAY_MAX_LEAD: usize = ci("RUNWAY_MAX_LEAD");
const I_RUNWAY_LATE_TOLERANCE: usize = ci("RUNWAY_LATE_TOLERANCE");
const I_RUNWAY_ARRIVE_MARGIN: usize = ci("RUNWAY_ARRIVE_MARGIN");
const I_RUNWAY_CROSS_MARGIN: usize = ci("RUNWAY_CROSS_MARGIN");
const I_RUNWAY_LOFT_DEEPER: usize = ci("RUNWAY_LOFT_DEEPER");
const I_CROSS_FROM: usize = ci("CROSS_FROM");
const I_CROSS_WHIP_DEG: usize = ci("CROSS_WHIP_DEG");
const I_CROSS_FLOAT_DEG: usize = ci("CROSS_FLOAT_DEG");
const I_CROSS_LOFTS: usize = ci("CROSS_LOFTS");

// ── the candidate ────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Shot,
    Pass,
    Dribble,
    Hold,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Shot => "shot",
            Kind::Pass => "pass",
            Kind::Dribble => "dribble",
            Kind::Hold => "hold",
        }
    }
}

/// candidates.Candidate, field for field (same names, same defaults).
/// The new pass decision's race, worked out once per candidate (on_ball::pass_race; Python Candidate.race_info):
/// the chance, the tick the receiver has it, where, and the ball's direction there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaceInfo {
    pub p: f64,
    pub t_r: f64,
    pub spot: V2,
    pub dir: V2,
    /// the index of `spot` on the race's path (key of Candidate.worth_cache; 0 when he never has it)
    pub i_r: usize,
}

/// pass_race_on(state, team_id): does this side decide its passes by the new pass decision (GameState.pass_race)?
/// Every side does when it is on, except the one that plays the old decision (pass_race_old_team, the yardstick).
#[inline]
pub fn pass_race_on(st: &GameState, team_id: i64) -> bool {
    st.pass_race && team_id != st.pass_race_old_team
}

#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub kind: Kind,
    pub target: V2,
    pub speed: f64,
    pub friction: f64,
    pub recipient_id: Option<i64>,
    pub is_runway: bool,
    pub is_called_run: bool,
    pub signal_runners: Vec<i64>,
    pub vz: f64,
    pub curl: f64,
    pub is_cross: bool,
    pub is_clearance: bool,
    pub lane: Option<f64>,
    pub ground_lane: Option<f64>,
    pub reception: Option<f64>,
    /// "walk" / "run" / "sprint" for a paced dribble
    pub pace: Option<&'static str>,
    pub pace_share: f64,
    pub race: Option<f64>,
    pub late: f64,
    pub touch_p: Option<f64>,
    pub turn: f64,
    pub flavour: f64,
    pub plain: f64,
    pub clip: bool,
    pub learn_cell: Option<String>,
    pub raw_p: f64,
    pub raw_v: f64,
    pub learn_cost: f64,
    pub learn_through: bool,
    // filled in by the scorer
    pub p: f64,
    pub v: f64,
    pub context: f64,
    pub utility: f64,
    pub v_fail: f64,
    pub soft_g: Option<f64>,
    /// the new pass decision's race (on_ball::pass_race), once worked out
    pub race_info: Option<RaceInfo>,
    /// an upper bound of worth_at_reception, set while best_two_stage bounds a race pass (no Python field: a speed
    /// step that cannot change a choice, 2026-12-06)
    pub worth_bound: Option<f64>,
    /// worth_at_reception at each of the receiver's two possible spots, worked out by the bound (index on the path,
    /// worth): the exact worth reuses the one the race picks
    pub worth_cache: [Option<(usize, f64)>; 2],
    /// a race pass best_two_stage left with its bound's p / v / utility (not raced): view_exact races it if the
    /// defenders' view of the carrier could show it
    pub race_bounded: bool,
}

impl Candidate {
    /// Candidate(kind=..., target=..., speed=..., friction=...) with every other field at its default.
    pub fn new(kind: Kind, target: V2, speed: f64, friction: f64) -> Self {
        Candidate {
            kind,
            target,
            speed,
            friction,
            recipient_id: None,
            is_runway: false,
            is_called_run: false,
            signal_runners: Vec::new(),
            vz: 0.0,
            curl: 0.0,
            is_cross: false,
            is_clearance: false,
            lane: None,
            ground_lane: None,
            reception: None,
            pace: None,
            pace_share: 0.0,
            race: None,
            late: 0.0,
            touch_p: None,
            turn: 0.0,
            flavour: 1.0,
            plain: 0.0,
            clip: false,
            learn_cell: None,
            raw_p: 0.0,
            raw_v: 0.0,
            learn_cost: 0.0,
            learn_through: false,
            p: 0.0,
            v: 0.0,
            context: 1.0,
            utility: 0.0,
            v_fail: 0.0,
            soft_g: None,
            race_info: None,
            worth_bound: None,
            worth_cache: [None, None],
            race_bounded: false,
        }
    }
}

// ── small Python/NumPy helpers ───────────────────────────────────────────────

/// Python's `round(x, 4)`: correctly rounded decimal, half to even on exact ties.
fn round4(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{:.4}", x).parse::<f64>().unwrap_or(x)
}

/// Python's `round(x, 6)`, as round4.
fn round6(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{:.6}", x).parse::<f64>().unwrap_or(x)
}

/// np.linspace(start, stop, num) (endpoint included).
pub fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let div = (num - 1) as f64;
    let delta = stop - start;
    let step = delta / div;
    let mut y: Vec<f64> = (0..num)
        .map(|i| {
            let k = i as f64;
            if step == 0.0 { k / div * delta + start } else { k * step + start }
        })
        .collect();
    if num > 1 {
        y[num - 1] = stop;
    }
    y
}

/// np.argmax of a float array: the first NaN if any, else the first maximum.
pub fn np_argmax(a: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in a.iter().enumerate() {
        if x.is_nan() {
            return i;
        }
        if x > a[best] {
            best = i;
        }
    }
    best
}

/// np.max / .min over a float array with NaN propagation.
fn np_max_all(a: &[f64]) -> f64 {
    let mut m = a[0];
    for &x in a {
        if x.is_nan() {
            return x;
        }
        if x > m {
            m = x;
        }
    }
    m
}

/// CPython's hash of a float (`_Py_HashDouble`).
fn py_float_hash(v: f64) -> i64 {
    const BITS: u32 = 61;
    const MODULUS: u64 = (1u64 << BITS) - 1;
    if v.is_nan() {
        return 0;
    }
    if v.is_infinite() {
        return if v > 0.0 { 314159 } else { -314159 };
    }
    // frexp
    let (mut m, mut e) = if v == 0.0 {
        (0.0f64, 0i32)
    } else {
        let bits = v.to_bits();
        let exp = ((bits >> 52) & 0x7ff) as i32;
        if exp == 0 {
            // subnormal: scale up
            let s = v * 18014398509481984.0; // 2^54
            let b = s.to_bits();
            let ex = ((b >> 52) & 0x7ff) as i32;
            let mant = f64::from_bits((b & 0x800f_ffff_ffff_ffff) | (1022u64 << 52));
            (mant, ex - 1022 - 54)
        } else {
            let mant = f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | (1022u64 << 52));
            (mant, exp - 1022)
        }
    };
    let mut sign: i64 = 1;
    if m < 0.0 {
        sign = -1;
        m = -m;
    }
    let mut x: u64 = 0;
    while m != 0.0 {
        x = ((x << 28) & MODULUS) | (x >> (BITS - 28));
        m *= 268435456.0;
        e -= 28;
        let y = m as u64;
        m -= y as f64;
        x += y;
        if x >= MODULUS {
            x -= MODULUS;
        }
    }
    let e = if e >= 0 { e % BITS as i32 } else { BITS as i32 - 1 - ((-1 - e) % BITS as i32) };
    let e = e as u32;
    x = ((x << e) & MODULUS) | (x >> (BITS - e));
    let mut h = (x as i64).wrapping_mul(sign);
    if h == -1 {
        h = -2;
    }
    h
}

/// The iteration order of the Python set `{a, b}` of two floats (built in that order): CPython's table of 8 slots,
/// open addressing (a set literal of two elements never resizes). Equal values collapse to one.
fn set_order2(a: f64, b: f64) -> Vec<f64> {
    if a == b {
        return vec![a];
    }
    let mask: usize = 7;
    let mut table: [Option<(i64, f64)>; 8] = [None; 8];
    for v in [a, b] {
        let hash = py_float_hash(v);
        let mut i = (hash as u64 as usize) & mask;
        let mut perturb = hash as u64;
        loop {
            if table[i].is_none() {
                table[i] = Some((hash, v));
                break;
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb as usize)) & mask;
        }
    }
    table.iter().filter_map(|e| e.map(|(_, v)| v)).collect()
}

#[inline]
fn norm_to(a: V2, b: V2) -> f64 {
    np_norm2([a[0] - b[0], a[1] - b[1]])
}

#[inline]
fn add_scaled(p: V2, v: V2, k: f64) -> V2 {
    [p[0] + v[0] * k, p[1] + v[1] * k]
}

fn team_of<'a>(st: &'a GameState, pi: usize) -> &'a Team {
    st.team(st.players[pi].team_id)
}

/// state.teammates_of(player_id): his squad without him (indices into `players`).
pub fn teammates_of(st: &GameState, pi: usize) -> Vec<usize> {
    team_of(st, pi).players.iter().copied().filter(|&q| q != pi).collect()
}

fn on_pitch_mask_one(s: V2) -> bool {
    (s[0] >= C::TOUCHLINE_MARGIN) & (s[0] <= C::PITCH_LENGTH - C::TOUCHLINE_MARGIN)
        & (s[1] >= C::TOUCHLINE_MARGIN)
        & (s[1] <= C::PITCH_WIDTH - C::TOUCHLINE_MARGIN)
}

// ── pieces taken from modules not ported yet ─────────────────────────────────

// temporary copy of off_ball._in_their_box: replace at merge
pub fn in_their_box(point: V2, team: &Team) -> bool {
    let up = if team.direction == 1 { point[0] } else { C::PITCH_LENGTH - point[0] };
    up >= C::PITCH_LENGTH - C::PENALTY_AREA_DEPTH && (C::PENALTY_AREA_TOP <= point[1] && point[1] <= C::PENALTY_AREA_BOTTOM)
}

// temporary copy of off_ball.box_slots: replace at merge
// BOX_SLOTS and BOX_EDGE_SLOT are tuples with names: not in the generated consts
const BOX_SLOTS: [(&str, f64, f64); 4] =
    [("penalty spot", 94.0, 0.0), ("near post", 99.0, 4.0), ("far post", 99.0, -5.0), ("cut-back", 87.0, 7.0)];
const BOX_EDGE_SLOT: (&str, f64, f64) = ("edge of the box", 85.0, -8.0);

pub fn box_slots(m: &Mind) -> Vec<(&'static str, f64, f64, f64)> {
    let belief_of = |role: &str| -> f64 {
        match role {
            "near post" => m.get(ci("BOX_NEAR_POST")),
            "far post" => m.get(ci("BOX_FAR_POST")),
            "cut-back" => m.get(ci("BOX_CUT_BACK")),
            _ => 1.0,
        }
    };
    let mut out = Vec::new();
    for &(role, mut depth, mut across) in BOX_SLOTS.iter() {
        if m.get(ci("BOX_DEPTH_SCALE")) != 1.0 {
            depth = C::PITCH_LENGTH - py_min(C::BOX_DEPTH_MAX, (C::PITCH_LENGTH - depth) * m.get(ci("BOX_DEPTH_SCALE")));
        }
        if m.get(ci("BOX_SPREAD_SCALE")) != 1.0 {
            let half = C::PENALTY_AREA_WIDTH / 2.0 - 1.0;
            across = py_min(half, py_max(-half, across * m.get(ci("BOX_SPREAD_SCALE"))));
        }
        out.push((role, depth, across, belief_of(role)));
    }
    if out.iter().any(|s| s.3 != 1.0) {
        // sort(key=-belief): stable
        out.sort_by(|a, b| (-a.3).partial_cmp(&(-b.3)).unwrap_or(std::cmp::Ordering::Equal));
    }
    if m.get(ci("BOX_NUMBERS")) > out.len() as f64 {
        out.push((BOX_EDGE_SLOT.0, BOX_EDGE_SLOT.1, BOX_EDGE_SLOT.2, 1.0));
    }
    let n = py_max(1.0, m.get(ci("BOX_NUMBERS"))) as usize;
    out.truncate(n);
    out
}

// temporary copy of off_ball._box_roles: replace at merge (the per-tick cache is left out)
/// (attack level, {player id: box spot} in the order the roles were filled).
pub fn box_roles(st: &mut GameState, team_id: i64) -> (f64, Vec<(i64, V2)>) {
    let m = mind::of(st, team_id, None, None, false);
    let (direction, players) = {
        let t = st.team(team_id);
        (t.direction, t.players.clone())
    };
    let ball = st.ball.pos;
    let up = if direction == 1 { ball[0] } else { C::PITCH_LENGTH - ball[0] };
    let from = m.get(ci("BOX_ATTACK_FROM"));
    let t = py_min(1.0, py_max(0.0, (up - from) / (C::BOX_ATTACK_FULL - from)));
    let level = t * t * (3.0 - 2.0 * t);
    let mut roles: Vec<(i64, V2)> = Vec::new();
    if level > 0.0 {
        let side = if ball[1] >= C::GOAL_CENTER_Y { 1.0 } else { -1.0 };
        let carrier = st.ball.owner_id.and_then(|id| st.idx(id));
        let mut eligible: Vec<usize> = players
            .iter()
            .copied()
            .filter(|&i| {
                let p = &st.players[i];
                !matches!(p.position, Position::GK | Position::LD | Position::CD | Position::RD) && carrier != Some(i)
            })
            .collect();
        for (_, depth, across, _belief) in box_slots(&m) {
            if eligible.is_empty() {
                break;
            }
            let x = if direction == 1 { depth } else { C::PITCH_LENGTH - depth };
            let spot = [x, C::GOAL_CENTER_Y + side * across];
            let mut hi = 0;
            let mut hd = crate::geometry::distance(st.players[eligible[0]].pos, spot);
            for (k, &i) in eligible.iter().enumerate() {
                let d = crate::geometry::distance(st.players[i].pos, spot);
                if d < hd {
                    hd = d;
                    hi = k;
                }
            }
            let holder = eligible[hi];
            let pid = st.players[holder].player_id;
            if let Some(slot) = roles.iter_mut().find(|r| r.0 == pid) {
                slot.1 = spot;
            } else {
                roles.push((pid, spot));
            }
            eligible.remove(hi);
        }
    }
    (level, roles)
}

// ── build_candidates ─────────────────────────────────────────────────────────

/// build_candidates(player, state): `mind` is the decider's (`_mind.cur`).
pub fn build_candidates(st: &mut GameState, pi: usize, mind: &Mind) -> Vec<Candidate> {
    let _prof = crate::prof::scope("candidates::build_candidates");
    let team_id = st.players[pi].team_id;
    let direction = st.team(team_id).direction;
    let attacking_goal_x = if direction == 1 { 105.0 } else { 0.0 };
    let teammates = teammates_of(st, pi);
    let opponents: Vec<usize> = crate::offside::opponents_of(st, team_id).to_vec();
    let mut out: Vec<Candidate> = Vec::new();

    {
        let s: &GameState = st;
        let player = &s.players[pi];
        let team = s.team(team_id);
        let opps: Vec<&Player> = opponents.iter().map(|&i| &s.players[i]).collect();

        // shots: both corners plus the centre of the goal
        for y in [C::GOAL_TOP_Y + 0.5, C::GOAL_CENTER_Y, C::GOAL_BOTTOM_Y - 0.5] {
            let aim = [attacking_goal_x, y];
            out.push(Candidate::new(
                Kind::Shot,
                aim,
                crate::control::strike_speed(player, [aim[0] - player.pos[0], aim[1] - player.pos[1]], C::SHOT_SPEED),
                C::SHOT_FRICTION_COEFF,
            ));
            if K::LOFTED_SHOTS && player.position != Position::GK {
                out.extend(lofted_shots(player, [attacking_goal_x, y], y != C::GOAL_CENTER_Y));
            }
            if K::BENT_SHOTS && player.position != Position::GK && y != C::GOAL_CENTER_Y {
                out.extend(bent_shots(player, [attacking_goal_x, y]));
            }
        }
        if K::SHOT_AIM {
            for y in [C::GOAL_TOP_Y + C::SHOT_AIM_INSIDE_M, C::GOAL_BOTTOM_Y - C::SHOT_AIM_INSIDE_M] {
                let aim = [attacking_goal_x, y];
                out.push(Candidate::new(
                    Kind::Shot,
                    aim,
                    crate::control::strike_speed(player, [aim[0] - player.pos[0], aim[1] - player.pos[1]], C::SHOT_SPEED),
                    C::SHOT_FRICTION_COEFF,
                ));
                if K::AIM_IN_THE_AIR && player.position != Position::GK {
                    if K::LOFTED_SHOTS {
                        out.extend(lofted_shots(player, [attacking_goal_x, y], true));
                    }
                    if K::BENT_SHOTS {
                        out.extend(bent_shots(player, [attacking_goal_x, y]));
                    }
                }
            }
        }

        // passes
        for &mi in &teammates {
            let mate = &s.players[mi];
            if is_offside_position(mi, s, team, Some(player.pos[0])) {
                continue;
            }
            let dist = norm_to(mate.pos, player.pos);
            if dist < C::MIN_PASS_DIST {
                continue;
            }
            // the new pass decision (GameState.pass_race): pace and spot searched together -- every pace of the range,
            // each with its own spot on his run (lead_point), and the race scores each pair
            let mut strikes: Vec<f64> = if pass_race_on(s, player.team_id) {
                C::PASS_RACE_PACES.to_vec()
            } else {
                let base = weight_for_lane(player.pos, mate.pos, mate, &opps);
                C::PASS_PACE_FACTORS.iter().map(|f| base * f).collect()
            };
            strikes.push(crate::control::comfortable_strike(dist, mate, C::BALL_FRICTION_COEFF));
            let mut paces: Vec<f64> = strikes.iter().map(|&x| round4(py_min(C::PASS_SPEED_MAX, py_max(C::PASS_SPEED_MIN, x)))).collect();
            paces.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            paces.dedup();
            for pace in paces {
                let mut c = Candidate::new(Kind::Pass, lead_point(player.pos, mate, pace), pace, C::BALL_FRICTION_COEFF);
                c.recipient_id = Some(mate.player_id);
                out.push(c);
            }
            if dist >= C::LOFT_MIN_DIST {
                for angle in C::LOFT_ANGLES_DEG {
                    let (spot, launch) = lofted_lead(player.pos, mate, angle);
                    if let Some(launch) = launch {
                        let mut c = Candidate::new(Kind::Pass, spot, launch.0, C::BALL_FRICTION_COEFF);
                        c.recipient_id = Some(mate.player_id);
                        c.vz = launch.1;
                        out.push(c);
                    }
                }
            }
            let mate_speed = np_norm2(mate.velocity);
            let mut route: Option<V2> = None;
            let spot = calling_spot(mate, s);
            if let (Some(sp), Some(ac)) = (spot, mate.attack_call.as_ref()) {
                if let Some(behind) = ac.behind {
                    route = Some(normalize([behind[0] - mate.pos[0], behind[1] - mate.pos[1]]));
                } else if np_norm2([sp[0] - mate.pos[0], sp[1] - mate.pos[1]]) >= C::CALL_ROUTE_MIN_M {
                    route = Some(normalize([sp[0] - mate.pos[0], sp[1] - mate.pos[1]]));
                }
            }
            if mate_speed > 1e-9 || route.is_some() {
                let run_dir = match route {
                    Some(r) => r,
                    None => normalize(mate.velocity),
                };
                let leads = runway_leads(player, mate, mate_speed, Some(run_dir), mind);
                let deeper = mind.get(I_RUNWAY_LOFT_DEEPER);
                if deeper > 0.0 && !leads.is_empty() {
                    for share in [0.5, 1.0] {
                        let mut mx = leads[0];
                        for &l in &leads {
                            if l > mx {
                                mx = l;
                            }
                        }
                        let lead = add_scaled(mate.pos, run_dir, mx * (1.0 + deeper * share));
                        if !(1.0 <= lead[0] && lead[0] <= C::PITCH_LENGTH - 1.0 && 1.0 <= lead[1] && lead[1] <= C::PITCH_WIDTH - 1.0) {
                            continue;
                        }
                        if let Some(lofted) = lofted_runway(player.pos, lead, mate) {
                            let mut c = Candidate::new(Kind::Pass, lead, lofted.0, C::BALL_FRICTION_COEFF);
                            c.recipient_id = Some(mate.player_id);
                            c.is_runway = true;
                            c.vz = lofted.1;
                            out.push(c);
                        }
                    }
                }
                for lead_dist in leads {
                    let lead = add_scaled(mate.pos, run_dir, lead_dist);
                    // the new pass decision: the ball's arrival searched over shares of his own time to the spot
                    let paces: Vec<f64> = if pass_race_on(s, player.team_id) {
                        let mut v: Vec<f64> = C::PASS_RACE_RUNWAY_MARGINS
                            .iter()
                            .map(|&mg| round6(runway_weight_m(player.pos, lead, mate, Some(mind), Some(mg))))
                            .collect();
                        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                        v.dedup();
                        v
                    } else {
                        vec![runway_weight(player.pos, lead, mate, Some(mind))]
                    };
                    for pace in paces {
                        let mut c = Candidate::new(Kind::Pass, lead, pace, C::BALL_FRICTION_COEFF);
                        c.recipient_id = Some(mate.player_id);
                        c.is_runway = true;
                        out.push(c);
                    }
                    let lofted = lofted_runway(player.pos, lead, mate);
                    if let Some(lofted) = lofted {
                        let mut c = Candidate::new(Kind::Pass, lead, lofted.0, C::BALL_FRICTION_COEFF);
                        c.recipient_id = Some(mate.player_id);
                        c.is_runway = true;
                        c.vz = lofted.1;
                        out.push(c);
                    }
                    let clip = if K::CLIP_RUNWAY { clipped_runway(player.pos, lead, mate) } else { None };
                    if let Some(clip) = clip {
                        let mut c = Candidate::new(Kind::Pass, lead, clip.0, C::BALL_FRICTION_COEFF);
                        c.recipient_id = Some(mate.player_id);
                        c.is_runway = true;
                        c.vz = clip.1;
                        c.clip = true;
                        out.push(c);
                    }
                }
            }
        }
    }

    // crosses (the mind of the side and of the player are looked up, and cached, as Python does)
    out.extend(crosses(st, pi));

    {
        let s: &GameState = st;
        let player = &s.players[pi];
        let opps: Vec<&Player> = opponents.iter().map(|&i| &s.players[i]).collect();

        // dribbles
        if C::DRIBBLE_TOUCH_MODEL && PACE && player.position != Position::GK {
            for angle in P_DRIBBLE_ANGLES_16 {
                let d = [crt::cos(angle), crt::sin(angle)];
                for (band, target, share, p_win) in solve_sprint(player, d, &opps, attacking_goal_x) {
                    let touch = norm_to(target, player.pos);
                    let roll = py_max(0.0, touch - dribble_nudge(touch));
                    let ticks = touch_ticks(player, touch);
                    let speed = if roll > 1e-6 { speed_for_arrival(C::DRIBBLE_FRICTION_COEFF, roll, ticks) } else { 0.0 };
                    let mut c = Candidate::new(Kind::Dribble, target, speed, C::DRIBBLE_FRICTION_COEFF);
                    c.pace = Some(band);
                    c.pace_share = share;
                    c.race = Some(p_win);
                    c.late = touch_late(player, touch, target);
                    out.push(c);
                }
            }
            for (band, target, share, p_win) in paced_slow(player, &opps) {
                let touch = norm_to(target, player.pos);
                let roll = py_max(0.0, touch - dribble_nudge(touch));
                let speed = if roll > 1e-6 {
                    speed_for_arrival(C::DRIBBLE_FRICTION_COEFF, roll, touch_ticks(player, touch))
                } else {
                    0.0
                };
                let mut c = Candidate::new(Kind::Dribble, target, speed, C::DRIBBLE_FRICTION_COEFF);
                c.pace = Some(band);
                c.pace_share = share;
                c.race = Some(p_win);
                out.push(c);
            }
        } else if C::DRIBBLE_TOUCH_MODEL {
            for angle in P_DRIBBLE_ANGLES_16 {
                let d = [crt::cos(angle), crt::sin(angle)];
                let touch = match solve_touch(player, d, &opps, attacking_goal_x) {
                    Some(t) => t,
                    None => continue,
                };
                let roll = py_max(0.0, touch - C::DRIBBLE_NUDGE as f64);
                let ticks = touch_ticks(player, touch);
                let speed = if roll > 1e-6 { speed_for_arrival(C::DRIBBLE_FRICTION_COEFF, roll, ticks) } else { 0.0 };
                out.push(Candidate::new(Kind::Dribble, add_scaled(player.pos, d, touch), speed, C::DRIBBLE_FRICTION_COEFF));
            }
        } else {
            unimplemented!("DRIBBLE_TOUCH_MODEL off is not ported");
        }

        // called run: off under runner calls
        if !crate::consts::decisions_runs::RUNNER_CALLS {
            unimplemented!("FB_RUNNER_CALLS=0 (find_signal_target in build_candidates) is not wired");
        }

        // hold
        if (!C::DRIBBLE_TOUCH_MODEL || player.position == Position::GK) && player.hold_ticks < C::HOLD_MAX_TICKS {
            out.push(Candidate::new(Kind::Hold, player.pos, 0.0, C::BALL_FRICTION_COEFF));
        }
    }
    flank_balls_are_crosses(st, pi, &mut out);
    out
}

// ── shots ────────────────────────────────────────────────────────────────────

/// _lofted_shots(player, target, corner)
pub fn lofted_shots(player: &Player, target: V2, corner: bool) -> Vec<Candidate> {
    let dist = norm_to(target, player.pos);
    if !(C::LOFT_SHOT_MIN_DIST <= dist && dist <= C::LOFT_SHOT_MAX_DIST) {
        return Vec::new();
    }
    let mut launches: Vec<(f64, f64, f64)> = Vec::new();
    if corner {
        launches.push(drive_launch(dist - C::SHOT_SPEED, C::TOP_CORNER_HEIGHT, C::SHOT_SPEED));
    }
    if dist <= C::CHIP_MAX_DIST {
        if let Some(l) = chip_launch(dist - C::CAPTURE_RADIUS - 0.3, C::CHIP_HEIGHT, C::CHIP_ANGLE_DEG, C::SHOT_SPEED) {
            launches.push(l);
        }
    }
    launches
        .into_iter()
        .map(|l| {
            let mut c = Candidate::new(Kind::Shot, target, l.0, C::SHOT_FRICTION_COEFF);
            c.vz = l.1;
            c
        })
        .collect()
}

/// _bent_shots(player, target)
pub fn bent_shots(player: &Player, target: V2) -> Vec<Candidate> {
    let dist = norm_to(target, player.pos);
    if !(C::BEND_MIN_DIST <= dist && dist <= C::BEND_MAX_DIST) {
        return Vec::new();
    }
    let pace = C::SHOT_SPEED * C::BEND_PACE;
    let (vh, vz, _) = drive_launch(dist - pace, C::TOP_CORNER_HEIGHT, pace);
    [C::BEND_CURL, -C::BEND_CURL]
        .into_iter()
        .map(|curl| {
            let mut c = Candidate::new(Kind::Shot, target, vh, C::SHOT_FRICTION_COEFF);
            c.vz = vz;
            c.curl = curl;
            c
        })
        .collect()
}

// ── leading the receiver ─────────────────────────────────────────────────────

/// _moving(mate): running, not standing or shuffling (under grip only).
pub fn moving(mate: &Player) -> bool {
    crate::consts::kinematics::GRIP && np_norm2(mate.velocity) > C::LEAD_MIN_SPEED_SHARE * mate.speed
}

/// _on_pitch(point)
pub fn on_pitch(point: V2) -> V2 {
    [
        py_min(py_max(point[0], 1.0), C::PITCH_LENGTH - 1.0),
        py_min(py_max(point[1], 1.0), C::PITCH_WIDTH - 1.0),
    ]
}

/// _lead_point(passer_pos, mate, speed)
pub fn lead_point(passer_pos: V2, mate: &Player, speed: f64) -> V2 {
    if !moving(mate) {
        return mate.pos;
    }
    let mut point = mate.pos;
    for _ in 0..3 {
        let t = travel_ticks(speed, C::BALL_FRICTION_COEFF, norm_to(point, passer_pos));
        if !t.is_finite() {
            return mate.pos;
        }
        point = on_pitch(add_scaled(mate.pos, mate.velocity, py_min(t, C::LEAD_MAX_TICKS as f64)));
    }
    point
}

/// _lofted_lead(passer_pos, mate, angle): (spot, launch)
pub fn lofted_lead(passer_pos: V2, mate: &Player, angle: f64) -> (V2, Option<(f64, f64, f64)>) {
    lofted_lead_h(passer_pos, mate, angle, None)
}

/// head_launch(dist, angle, height): there at `height` coming down (chip_launch, at most LOFT_SPEED_MAX)
pub fn head_launch(dist: f64, angle: f64, height: f64) -> Option<(f64, f64, f64)> {
    let l = chip_launch(dist, height, angle, C::LOFT_SPEED_MAX)?;
    if l.1 - C::BALL_GRAVITY * l.2 >= 0.0 {
        return None;
    }
    Some(l)
}

/// _lofted_lead(passer_pos, mate, angle, height)
pub fn lofted_lead_h(passer_pos: V2, mate: &Player, angle: f64, height: Option<f64>) -> (V2, Option<(f64, f64, f64)>) {
    let launch_of = |d: f64| match height { None => loft_launch(d, angle), Some(h) => head_launch(d, angle, h) };
    let mut spot = mate.pos;
    let mut launch = launch_of(norm_to(spot, passer_pos));
    if launch.is_none() || !moving(mate) {
        return (spot, launch);
    }
    for _ in 0..3 {
        let l = launch.unwrap();
        spot = on_pitch(add_scaled(mate.pos, mate.velocity, py_min(l.2, C::LEAD_MAX_TICKS as f64)));
        launch = launch_of(norm_to(spot, passer_pos));
        if launch.is_none() {
            return (spot, None);
        }
    }
    (spot, launch)
}

/// _ticks_to(player, point, reach): from his actual motion (INERTIA is on).
pub fn ticks_to(player: &Player, point: V2, reach: f64) -> f64 {
    kinematics::reach_ticks(player.pos, player.velocity, player.speed, point, reach, kinematics::face_of(player))
}

/// _touch_ticks(player, touch)
pub fn touch_ticks(player: &Player, touch: f64) -> f64 {
    py_max(C::DRIBBLE_TOUCH_INTERVAL, touch / py_max(dribble_top_speed(player), 1e-9))
}

// ── the dribble ──────────────────────────────────────────────────────────────

/// _solve_touch(player, direction, opponents, attacking_goal_x): the touch length, or None.
pub fn solve_touch(player: &Player, direction: V2, opponents: &[&Player], attacking_goal_x: f64) -> Option<f64> {
    let skill = py_min(1.0, py_max(0.0, player.dribbling / 100.0));
    let reach = C::DRIBBLE_MAX_TOUCH_POOR + (C::DRIBBLE_MAX_TOUCH_GREAT - C::DRIBBLE_MAX_TOUCH_POOR) * skill;
    let lengths = linspace(C::DRIBBLE_MIN_TOUCH, reach, C::DRIBBLE_TOUCH_SAMPLES as usize);
    let spots: Vec<V2> = lengths.iter().map(|&l| [player.pos[0] + l * direction[0], player.pos[1] + l * direction[1]]).collect();
    let inside: Vec<bool> = spots.iter().map(|&s| on_pitch_mask_one(s)).collect();
    if !inside.iter().any(|&b| b) {
        return None;
    }
    let p_win = touch_race(player, &lengths, &spots, opponents);
    let value: Vec<f64> = spots.iter().map(|&s| position_value(s, attacking_goal_x)).collect();
    let utility: Vec<f64> = (0..spots.len()).map(|i| if inside[i] { p_win[i] * value[i] } else { -1.0 }).collect();
    Some(lengths[np_argmax(&utility)])
}

/// _solve_sprint(...): [(band, target, pace share 1.0, race)], or [].
pub fn solve_sprint(player: &Player, direction: V2, opponents: &[&Player], attacking_goal_x: f64) -> Vec<(&'static str, V2, f64, f64)> {
    let skill = py_min(1.0, py_max(0.0, player.dribbling / 100.0));
    let reach = C::DRIBBLE_MAX_TOUCH_POOR + (C::DRIBBLE_MAX_TOUCH_GREAT - C::DRIBBLE_MAX_TOUCH_POOR) * skill;
    let lo = py_max(C::DRIBBLE_MIN_TOUCH, C::PACE_SPRINT_FROM * C::DRIBBLE_TOUCH_INTERVAL * dribble_top_speed(player));
    if reach <= lo + 1e-6 {
        return Vec::new();
    }
    let lengths = linspace(lo, reach, C::PACE_TOUCH_SAMPLES as usize);
    let spots: Vec<V2> = lengths.iter().map(|&l| [player.pos[0] + l * direction[0], player.pos[1] + l * direction[1]]).collect();
    let inside: Vec<bool> = spots.iter().map(|&s| on_pitch_mask_one(s)).collect();
    if !inside.iter().any(|&b| b) {
        return Vec::new();
    }
    let p_win = touch_race(player, &lengths, &spots, opponents);
    let value: Vec<f64> = spots.iter().map(|&s| position_value(s, attacking_goal_x)).collect();
    let w: Vec<f64> = (0..spots.len()).map(|i| if inside[i] { p_win[i] * value[i] } else { -1.0 }).collect();
    let k = np_argmax(&w);
    vec![("sprint", spots[k], 1.0, p_win[k])]
}

/// _paced_slow(player, opponents): the walk and the run in each of the 16 directions.
pub fn paced_slow(player: &Player, opponents: &[&Player]) -> Vec<(&'static str, V2, f64, f64)> {
    let pace_slow: [(&'static str, f64); 2] = [("walk", 0.30), ("run", 0.60)]; // constants.PACE_SLOW
    let top = dribble_top_speed(player);
    let dirs: Vec<V2> = P_DRIBBLE_ANGLES_16.iter().map(|&a| [crt::cos(a), crt::sin(a)]).collect();
    let mut bands: Vec<(&'static str, f64)> = Vec::new();
    let mut desired: Vec<V2> = Vec::new();
    for &(b, s) in &pace_slow {
        for d in &dirs {
            bands.push((b, s));
            desired.push([d[0] * (s * top), d[1] * (s * top)]);
        }
    }
    let mut v: Vec<V2> = vec![player.velocity; desired.len()];
    let mut moved: Vec<V2> = vec![[0.0, 0.0]; desired.len()];
    for _ in 0..(C::DRIBBLE_TOUCH_INTERVAL as i64) {
        v = kinematics::step_velocity_rows(&v, &desired, player.speed);
        for i in 0..moved.len() {
            moved[i] = [moved[i][0] + v[i][0], moved[i][1] + v[i][1]];
        }
    }
    let spots: Vec<V2> = moved.iter().map(|m| [player.pos[0] + m[0], player.pos[1] + m[1]]).collect();
    let lengths: Vec<f64> = moved.iter().map(|m| crt::c_hypot(m[0], m[1])).collect();
    let keep: Vec<usize> = (0..spots.len()).filter(|&i| on_pitch_mask_one(spots[i]) && lengths[i] >= C::PACE_MIN_TOUCH).collect();
    if keep.is_empty() {
        return Vec::new();
    }
    let kl: Vec<f64> = keep.iter().map(|&i| lengths[i]).collect();
    let ks: Vec<V2> = keep.iter().map(|&i| spots[i]).collect();
    let p_win = touch_race(player, &kl, &ks, opponents);
    keep.iter().zip(p_win.iter()).map(|(&i, &p)| (bands[i].0, spots[i], bands[i].1, p)).collect()
}

/// _touch_late(player, length, spot)
pub fn touch_late(player: &Player, length: f64, spot: V2) -> f64 {
    if !(K::TOUCH_TIME && crate::consts::kinematics::INERTIA) || length <= 1e-9 || !crate::control::touch_side(player.team_id) {
        return 0.0;
    }
    let reach = C::OUTFIELD_CONTROL_RADIUS;
    let top = dribble_top_speed(player);
    let way = [(spot[0] - player.pos[0]) / length, (spot[1] - player.pos[1]) / length];
    let face = kinematics::face_of(player);
    let still = kinematics::reach_ticks(player.pos, [0.0, 0.0], top, spot, reach, if face.is_none() { None } else { Some(way) });
    let real = kinematics::reach_ticks(player.pos, player.velocity, top, spot, reach, face);
    py_max(0.0, real - still)
}

/// _touch_race(player, lengths, spots, opponents): P(he gets to his own ball first), per touch length.
pub fn touch_race(player: &Player, lengths: &[f64], spots: &[V2], opponents: &[&Player]) -> Vec<f64> {
    let reach = C::OUTFIELD_CONTROL_RADIUS;
    let mut t_me: Vec<f64> = lengths.iter().map(|&l| touch_ticks(player, l) * py_max(0.0, l - reach) / l).collect();
    if K::OWN_MOMENTUM && crate::consts::kinematics::INERTIA {
        let top = dribble_top_speed(player);
        let f = kinematics::face_of(player);
        for (i, s) in spots.iter().enumerate() {
            let r = kinematics::reach_ticks(player.pos, player.velocity, top, *s, reach, f);
            t_me[i] = np_maximum(t_me[i], r);
        }
    }
    let outfield: Vec<&Player> = opponents.iter().copied().filter(|o| o.speed > 1e-9).collect();
    if outfield.is_empty() {
        return vec![1.0; lengths.len()];
    }
    let fs = kinematics::faces_of(&outfield);
    let mut out = Vec::with_capacity(spots.len());
    for (i, s) in spots.iter().enumerate() {
        let mut risks = Vec::with_capacity(outfield.len());
        for (j, o) in outfield.iter().enumerate() {
            let t_opp = kinematics::reach_ticks(o.pos, o.velocity, o.speed, *s, 0.0, fs.as_ref().map(|f| f[j]));
            risks.push(1.0 / (1.0 + crt::exp(-(t_me[i] - t_opp) / C::DRIBBLE_RACE_TAU)));
        }
        out.push(1.0 - np_max_all(&risks));
    }
    out
}

// ── balls into space ─────────────────────────────────────────────────────────

/// _runway_leads(passer, mate, mate_speed, run_dir): lead distances that put the receiver on the ball as it arrives
/// (fb_core's runway_leads: the Rust search of the Python original, FB_RUNWAY_RUST on).
pub fn runway_leads(passer: &Player, mate: &Player, _mate_speed: f64, run_dir: Option<V2>, mind: &Mind) -> Vec<f64> {
    let run_dir = match run_dir {
        Some(r) => r,
        None => normalize(mate.velocity),
    };
    if np_norm2(run_dir) < 1e-9 {
        return Vec::new();
    }
    let max_lead = mind.get(I_RUNWAY_MAX_LEAD);
    let late_tolerance = mind.get(I_RUNWAY_LATE_TOLERANCE);
    let face = kinematics::face_of(mate);
    let mismatch = |lead: f64| -> f64 {
        let target = [mate.pos[0] + run_dir[0] * lead, mate.pos[1] + run_dir[1] * lead];
        let ball_dist = norm_to(target, passer.pos);
        let t_ball = travel_ticks(nominal_pass_speed(C::BALL_FRICTION_COEFF, ball_dist), C::BALL_FRICTION_COEFF, ball_dist);
        if t_ball == f64::INFINITY {
            return f64::INFINITY;
        }
        kinematics::reach_ticks(mate.pos, mate.velocity, mate.speed, target, 0.0, face) - t_ball
    };
    let (mut lo, mut hi) = (0.0f64, max_lead);
    let matched = if mismatch(hi) < 0.0 {
        hi
    } else {
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            if mismatch(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        hi
    };
    let mut leads = Vec::new();
    for frac in [0.4, 0.7, 1.0] {
        let lead = matched * frac;
        if lead < C::RUNWAY_MIN_LEAD {
            continue;
        }
        let m = mismatch(lead);
        if m != f64::INFINITY && m <= late_tolerance {
            leads.push(lead);
        }
    }
    leads
}

/// _reachable_overruns(receiver, dist)
pub fn reachable_overruns(receiver: &Player, _dist: f64) -> (f64, f64) {
    let reach = kinematics::reach_distance(receiver.speed, C::PASS_CHASE_TICKS, 0.0);
    (C::PASS_OVERRUN_MIN, py_min(C::PASS_OVERRUN_MAX, py_max(C::PASS_OVERRUN_MIN, reach)))
}

/// _runway_weight(origin, lead, mate, mind): the passer's own margins when `mind` is given.
pub fn runway_weight(origin: V2, lead: V2, mate: &Player, mind: Option<&Mind>) -> f64 {
    runway_weight_m(origin, lead, mate, mind, None)
}

/// _runway_weight(origin, lead, mate, mind, margin): `margin`, the share of his time to the spot the ball takes, given
/// (the new pass decision's search, GameState.pass_race) in place of the along / across rule.
pub fn runway_weight_m(origin: V2, lead: V2, mate: &Player, mind: Option<&Mind>, margin: Option<f64>) -> f64 {
    let ball_dist = norm_to(lead, origin);
    let run_dist = norm_to(lead, mate.pos);
    let t_mate = ticks_to(mate, lead, 0.0);
    let mut cross = 0.0;
    if run_dist > 1e-6 && ball_dist > 1e-6 {
        let cos_a = dot2([lead[0] - mate.pos[0], lead[1] - mate.pos[1]], [lead[0] - origin[0], lead[1] - origin[1]]) / (run_dist * ball_dist);
        cross = py_max(0.0, 1.0 - cos_a * cos_a).sqrt();
    }
    let along = match mind {
        None => C::RUNWAY_ARRIVE_MARGIN,
        Some(m) => m.get(I_RUNWAY_ARRIVE_MARGIN),
    };
    let across = match mind {
        None => C::RUNWAY_CROSS_MARGIN,
        Some(m) => m.get(I_RUNWAY_CROSS_MARGIN),
    };
    let margin = match margin {
        Some(mg) => mg,
        None => along + (across - along) * cross,
    };
    let ticks = py_max(1.0, t_mate * margin);
    py_min(C::PASS_SPEED_MAX, py_max(C::PASS_SPEED_MIN, speed_for_arrival(C::BALL_FRICTION_COEFF, ball_dist, ticks)))
}

/// _lofted_runway(origin, lead, mate): (horizontal pace, vz0) or None.
pub fn lofted_runway(origin: V2, lead: V2, mate: &Player) -> Option<(f64, f64)> {
    lofted_runway_h(origin, lead, mate, 0.0)
}

/// _lofted_runway(origin, lead, mate, height): with `height`, there at that height coming down as he arrives.
pub fn lofted_runway_h(origin: V2, lead: V2, mate: &Player, height: f64) -> Option<(f64, f64)> {
    let dist = norm_to(lead, origin);
    if dist < C::LOFT_MIN_DIST {
        return None;
    }
    let t = ticks_to(mate, lead, 0.0);
    if !t.is_finite() || t < 1.0 {
        return None;
    }
    let vh = air_eq(dist) / t;
    let mut vz0 = C::BALL_GRAVITY * (t + 1.0) / 2.0;
    if height > 0.0 {
        vz0 = (height + C::BALL_GRAVITY * t * (t + 1.0) / 2.0) / t;
        if vz0 - C::BALL_GRAVITY * t >= 0.0 {
            return None; // still rising when it gets to him
        }
    }
    let angle = degrees(crt::atan2(vz0, vh));
    if angle < C::LOFT_RUNWAY_MIN_DEG || angle > C::LOFT_RUNWAY_MAX_DEG {
        return None;
    }
    if py_hypot(vh, vz0) > C::LOFT_SPEED_MAX {
        return None;
    }
    Some((vh, vz0))
}

/// _clipped_runway(origin, lead, mate): (horizontal pace, vz0) or None.
pub fn clipped_runway(origin: V2, lead: V2, mate: &Player) -> Option<(f64, f64)> {
    let dist = norm_to(lead, origin);
    if dist < C::LOFT_MIN_DIST {
        return None;
    }
    let t_run = ticks_to(mate, lead, 0.0);
    if !t_run.is_finite() {
        return None;
    }
    let flight = |h: f64| -> f64 { (8.0 * h / C::BALL_GRAVITY).sqrt() - 1.0 };
    let t = py_min(t_run - C::CLIP_ROLL_TICKS as f64, flight(C::CLIP_PEAK_MAX_M));
    if t < flight(C::CLIP_PEAK_MIN_M) {
        return None;
    }
    let vz0 = C::BALL_GRAVITY * (t + 1.0) / 2.0;
    let rest = t_run - t;
    let mut land = dist;
    for _ in 0..4 {
        let vh = air_eq(land) / t;
        land = py_max(C::CLIP_LAND_MIN_SHARE * dist, dist - air_pace(vh, t) * C::BOUNCE_KEEP * rest);
    }
    let vh = air_eq(land) / t;
    if vh > C::CLIP_PACE_MAX || py_hypot(vh, vz0) > C::LOFT_SPEED_MAX {
        return None;
    }
    Some((vh, vz0))
}

/// _weight_for_lane(origin, target, receiver, opponents): the speed to strike a ball, from how threatened its lane is.
pub fn weight_for_lane(origin: V2, target: V2, receiver: &Player, opponents: &[&Player]) -> f64 {
    let dist = norm_to(target, origin);
    if dist < 1e-9 {
        return C::PASS_SPEED_MAX;
    }
    let normal_ticks = C::PASS_TICKS_BASE + C::PASS_TICKS_PER_M * dist;
    let gentle = py_min(
        C::PASS_SPEED_MAX,
        py_max(C::PASS_SPEED_MIN, speed_for_arrival(C::BALL_FRICTION_COEFF, dist, normal_ticks)),
    );
    let safety = route_survival(origin, target, gentle, C::BALL_FRICTION_COEFF, opponents, &SurvOpts::default());
    if safety >= C::LANE_SAFE_ENOUGH {
        return gentle;
    }
    let urgency = 1.0 - safety / C::LANE_SAFE_ENOUGH;
    let mut ticks = normal_ticks * (1.0 - (1.0 - C::PASS_TICKS_DRIVEN) * urgency);
    let run = norm_to(target, receiver.pos);
    if run > C::PASS_RECEIVER_FREE_REACH {
        let t_mate = ticks_to(receiver, target, C::PASS_RECEIVER_FREE_REACH);
        ticks = py_max(ticks, t_mate * C::RUNWAY_ARRIVE_MARGIN);
    }
    py_min(C::PASS_SPEED_MAX, py_max(C::PASS_SPEED_MIN, speed_for_arrival(C::BALL_FRICTION_COEFF, dist, ticks)))
}

/// runs.calling_spot(mate, state): where a calling runner is going right now (RUNNER_CALLS is on), or None.
pub fn calling_spot(mate: &Player, st: &GameState) -> Option<V2> {
    let call: &AttackCall = mate.attack_call.as_ref()?;
    if !crate::consts::decisions_runs::RUNNER_CALLS || call.spot.is_none() || call.sender_id != mate.player_id {
        return None;
    }
    Some(crate::signals::join_spot_now(call, st))
}

// ── crosses ──────────────────────────────────────────────────────────────────

/// _in_cross_zone(player, team): on the flank in the final third (CROSS_FROM as his mind has it, CROSS_WIDE).
pub fn in_cross_zone(st: &mut GameState, pi: usize) -> bool {
    let team_id = st.players[pi].team_id;
    let m = mind::of(st, team_id, Some(pi), None, false);
    let direction = st.team(team_id).direction;
    let p = &st.players[pi];
    let up = if direction == 1 { p.pos[0] } else { C::PITCH_LENGTH - p.pos[0] };
    up >= m.get(I_CROSS_FROM) && (p.pos[1] - C::PITCH_WIDTH / 2.0).abs() >= C::CROSS_WIDE
}

/// _cross_lofts(player, team): the lofts he weighs for a cross, in degrees.
pub fn cross_lofts(st: &mut GameState, pi: usize) -> Vec<f64> {
    let team_id = st.players[pi].team_id;
    let m = mind::of(st, team_id, Some(pi), None, false);
    cross_lofts_of(&m)
}

fn cross_lofts_of(m: &Mind) -> Vec<f64> {
    let (low, high, n) = (m.get(I_CROSS_WHIP_DEG), m.get(I_CROSS_FLOAT_DEG), m.get(I_CROSS_LOFTS));
    if n == 2.0 {
        return vec![low, high];
    }
    if n <= 1.0 {
        return vec![(low + high) / 2.0];
    }
    let n = n as i64;
    (0..n).map(|k| low + (high - low) * (k as f64) / ((n - 1) as f64)).collect()
}

/// _flank_balls_are_crosses(player, team, out): from the flank, any pass into their box is a cross.
pub fn flank_balls_are_crosses(st: &mut GameState, pi: usize, out: &mut Vec<Candidate>) {
    if !(K::FLANK_BALLS_ARE_CROSSES && in_cross_zone(st, pi)) {
        return;
    }
    let team = team_of(st, pi);
    for c in out.iter_mut() {
        if c.kind == Kind::Pass && !c.is_cross && !c.is_clearance && in_their_box(c.target, team) {
            c.is_cross = true;
        }
    }
}

/// _crosses(player, state, team): balls from the flank into the box roles.
pub fn crosses(st: &mut GameState, pi: usize) -> Vec<Candidate> {
    if !in_cross_zone(st, pi) {
        return Vec::new();
    }
    let team_id = st.players[pi].team_id;
    let (_, roles) = box_roles(st, team_id);
    let lofts_deg = cross_lofts(st, pi);
    let s: &GameState = st;
    let player = &s.players[pi];
    let team = s.team(team_id);
    let mut out: Vec<Candidate> = Vec::new();
    for &(pid, spot) in &roles {
        let mi = s.idx(pid).expect("box role holder");
        let mate = &s.players[mi];
        if is_offside_position(mi, s, team, Some(player.pos[0])) {
            continue;
        }
        let dist = norm_to(spot, player.pos);
        if dist < C::MIN_PASS_DIST {
            continue;
        }
        let mk = |speed: f64, vz: f64| -> Candidate {
            let mut c = Candidate::new(Kind::Pass, spot, speed, C::BALL_FRICTION_COEFF);
            c.recipient_id = Some(pid);
            c.is_runway = true;
            c.is_cross = true;
            c.vz = vz;
            c
        };
        for pace in set_order2(runway_weight(player.pos, spot, mate, None), C::PASS_SPEED_MAX) {
            out.push(mk(pace, 0.0));
        }
        let mut lofts: Vec<Option<(f64, f64)>> = vec![lofted_runway(player.pos, spot, mate)];
        for &angle in &lofts_deg {
            lofts.push(loft_launch(dist, angle).map(|l| (l.0, l.1)));
        }
        for loft in lofts.into_iter().flatten() {
            out.push(mk(loft.0, loft.1));
        }
        if s.aerial {
            // ...and to his head at the spot (CROSS_HEAD_HEIGHT): timed to his run, and at each loft.
            if let Some(l) = lofted_runway_h(player.pos, spot, mate, C::CROSS_HEAD_HEIGHT) {
                out.push(mk(l.0, l.1));
            }
            for &angle in &lofts_deg {
                if let Some(l) = head_launch(dist, angle, C::CROSS_HEAD_HEIGHT) {
                    out.push(mk(l.0, l.1));
                }
            }
        }
    }
    if crate::consts::kinematics::GRIP && K::CROSS_REASONING {
        let taken: Vec<i64> = roles.iter().map(|r| r.0).collect();
        out.extend(crosses_to_players_of(s, pi, &lofts_deg, &taken));
    }
    out
}

/// _crosses_to_players(player, state, team, taken)
pub fn crosses_to_players(st: &mut GameState, pi: usize, taken: &[i64]) -> Vec<Candidate> {
    let lofts_deg = cross_lofts(st, pi);
    crosses_to_players_of(st, pi, &lofts_deg, taken)
}

fn crosses_to_players_of(s: &GameState, pi: usize, lofts_deg: &[f64], _taken: &[i64]) -> Vec<Candidate> {
    let player = &s.players[pi];
    let team = team_of(s, pi);
    let mut out = Vec::new();
    for &mi in &team.players {
        let mate = &s.players[mi];
        if mate.player_id == player.player_id || matches!(mate.position, Position::GK | Position::LD | Position::CD | Position::RD) {
            continue;
        }
        if is_offside_position(mi, s, team, Some(player.pos[0])) {
            continue;
        }
        let ground_spot = lead_point(player.pos, mate, C::PASS_SPEED_MAX);
        if !in_their_box(ground_spot, team) {
            continue;
        }
        let mk = |target: V2, speed: f64, vz: f64| -> Candidate {
            let mut c = Candidate::new(Kind::Pass, target, speed, C::BALL_FRICTION_COEFF);
            c.recipient_id = Some(mate.player_id);
            c.is_cross = true;
            c.vz = vz;
            c
        };
        if norm_to(ground_spot, player.pos) >= C::MIN_PASS_DIST {
            out.push(mk(ground_spot, C::PASS_SPEED_MAX, 0.0));
        }
        for &angle in lofts_deg {
            let (spot, launch) = lofted_lead(player.pos, mate, angle);
            if let Some(l) = launch {
                if in_their_box(spot, team) {
                    out.push(mk(spot, l.0, l.1));
                }
            }
        }
        if s.aerial {
            // ...and to his head where his run takes him (CROSS_HEAD_HEIGHT).
            for &angle in lofts_deg {
                let (spot, launch) = lofted_lead_h(player.pos, mate, angle, Some(C::CROSS_HEAD_HEIGHT));
                if let Some(l) = launch {
                    if in_their_box(spot, team) {
                        out.push(mk(spot, l.0, l.1));
                    }
                }
            }
        }
    }
    out
}

// ── Python-callable twins ─────────────────────────────────────────────────────

use crate::wstate::WState;

pub fn cand_dict<'py>(py: Python<'py>, c: &Candidate) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("kind", c.kind.name())?;
    d.set_item("target", (c.target[0], c.target[1]))?;
    d.set_item("speed", c.speed)?;
    d.set_item("friction", c.friction)?;
    d.set_item("recipient_id", c.recipient_id)?;
    d.set_item("is_runway", c.is_runway)?;
    d.set_item("is_called_run", c.is_called_run)?;
    d.set_item("signal_runners", c.signal_runners.clone())?;
    d.set_item("vz", c.vz)?;
    d.set_item("curl", c.curl)?;
    d.set_item("is_cross", c.is_cross)?;
    d.set_item("is_clearance", c.is_clearance)?;
    d.set_item("lane", c.lane)?;
    d.set_item("ground_lane", c.ground_lane)?;
    d.set_item("reception", c.reception)?;
    d.set_item("pace", c.pace)?;
    d.set_item("pace_share", c.pace_share)?;
    d.set_item("race", c.race)?;
    d.set_item("late", c.late)?;
    d.set_item("touch_p", c.touch_p)?;
    d.set_item("turn", c.turn)?;
    d.set_item("flavour", c.flavour)?;
    d.set_item("plain", c.plain)?;
    d.set_item("clip", c.clip)?;
    d.set_item("learn_cell", c.learn_cell.clone())?;
    d.set_item("raw_p", c.raw_p)?;
    d.set_item("raw_v", c.raw_v)?;
    d.set_item("learn_cost", c.learn_cost)?;
    d.set_item("learn_through", c.learn_through)?;
    d.set_item("p", c.p)?;
    d.set_item("v", c.v)?;
    d.set_item("context", c.context)?;
    d.set_item("utility", c.utility)?;
    d.set_item("v_fail", c.v_fail)?;
    d.set_item("soft_g", c.soft_g)?;
    Ok(d)
}

fn cand_list<'py>(py: Python<'py>, v: &[Candidate]) -> PyResult<Bound<'py, PyList>> {
    let l = PyList::empty(py);
    for c in v {
        l.append(cand_dict(py, c)?)?;
    }
    Ok(l)
}

fn ps<'a>(s: &'a GameState, idx: &[usize]) -> Vec<&'a Player> {
    idx.iter().map(|&i| &s.players[i]).collect()
}

/// The decider's mind as `_mind.enter(team, player)` has it (worked out fresh), and mind.BALL set from `mind_ball`.
fn enter(st: &mut GameState, pi: usize, mind_ball: Option<V2>) -> std::sync::Arc<Mind> {
    st.mind_ball = Some(mind_ball.unwrap_or(st.ball.pos));
    let t = st.players[pi].team_id;
    mind::of(st, t, Some(pi), None, true)
}

#[pyfunction]
#[pyo3(signature = (w, pi, mind_ball=None))]
fn c_build_candidates<'py>(py: Python<'py>, mut w: PyRefMut<'py, WState>, pi: usize, mind_ball: Option<V2>) -> PyResult<Bound<'py, PyList>> {
    let m = enter(&mut w.st, pi, mind_ball);
    let v = build_candidates(&mut w.st, pi, &m);
    cand_list(py, &v)
}
#[pyfunction]
fn c_lofted_shots<'py>(py: Python<'py>, w: &WState, pi: usize, target: V2, corner: bool) -> PyResult<Bound<'py, PyList>> {
    cand_list(py, &lofted_shots(&w.st.players[pi], target, corner))
}
#[pyfunction]
fn c_bent_shots<'py>(py: Python<'py>, w: &WState, pi: usize, target: V2) -> PyResult<Bound<'py, PyList>> {
    cand_list(py, &bent_shots(&w.st.players[pi], target))
}
#[pyfunction]
fn c_moving(w: &WState, mi: usize) -> bool {
    moving(&w.st.players[mi])
}
#[pyfunction]
fn c_lead_point(w: &WState, passer_pos: V2, mi: usize, speed: f64) -> V2 {
    lead_point(passer_pos, &w.st.players[mi], speed)
}
#[pyfunction]
fn c_lofted_lead(w: &WState, passer_pos: V2, mi: usize, angle: f64) -> (V2, Option<(f64, f64, f64)>) {
    lofted_lead(passer_pos, &w.st.players[mi], angle)
}
#[pyfunction]
fn c_on_pitch(point: V2) -> V2 {
    on_pitch(point)
}
#[pyfunction]
fn c_ticks_to(w: &WState, pi: usize, point: V2, reach: f64) -> f64 {
    ticks_to(&w.st.players[pi], point, reach)
}
#[pyfunction]
fn c_touch_ticks(w: &WState, pi: usize, touch: f64) -> f64 {
    touch_ticks(&w.st.players[pi], touch)
}
#[pyfunction]
fn c_solve_touch(w: &WState, pi: usize, direction: V2, opponents: Vec<usize>, goal_x: f64) -> Option<f64> {
    solve_touch(&w.st.players[pi], direction, &ps(&w.st, &opponents), goal_x)
}
#[pyfunction]
fn c_solve_sprint(w: &WState, pi: usize, direction: V2, opponents: Vec<usize>, goal_x: f64) -> Vec<(String, V2, f64, f64)> {
    solve_sprint(&w.st.players[pi], direction, &ps(&w.st, &opponents), goal_x)
        .into_iter()
        .map(|(b, t, s, p)| (b.to_string(), t, s, p))
        .collect()
}
#[pyfunction]
fn c_paced_slow(w: &WState, pi: usize, opponents: Vec<usize>) -> Vec<(String, V2, f64, f64)> {
    paced_slow(&w.st.players[pi], &ps(&w.st, &opponents)).into_iter().map(|(b, t, s, p)| (b.to_string(), t, s, p)).collect()
}
#[pyfunction]
fn c_touch_late(w: &WState, pi: usize, length: f64, spot: V2) -> f64 {
    touch_late(&w.st.players[pi], length, spot)
}
#[pyfunction]
fn c_touch_race(w: &WState, pi: usize, lengths: Vec<f64>, spots: Vec<V2>, opponents: Vec<usize>) -> Vec<f64> {
    touch_race(&w.st.players[pi], &lengths, &spots, &ps(&w.st, &opponents))
}
#[pyfunction]
#[pyo3(signature = (w, pi, mi, mate_speed, run_dir, mind_gi))]
fn c_runway_leads(mut w: PyRefMut<'_, WState>, pi: usize, mi: usize, mate_speed: f64, run_dir: Option<V2>, mind_gi: usize) -> Vec<f64> {
    let m = enter(&mut w.st, mind_gi, None);
    runway_leads(&w.st.players[pi], &w.st.players[mi], mate_speed, run_dir, &m)
}
#[pyfunction]
fn c_reachable_overruns(w: &WState, pi: usize, dist: f64) -> (f64, f64) {
    reachable_overruns(&w.st.players[pi], dist)
}
#[pyfunction]
#[pyo3(signature = (w, origin, lead, mi, mind_gi=None))]
fn c_runway_weight(mut w: PyRefMut<'_, WState>, origin: V2, lead: V2, mi: usize, mind_gi: Option<usize>) -> f64 {
    let m = mind_gi.map(|g| enter(&mut w.st, g, None));
    runway_weight(origin, lead, &w.st.players[mi], m.as_deref())
}
#[pyfunction]
fn c_lofted_runway(w: &WState, origin: V2, lead: V2, mi: usize) -> Option<(f64, f64)> {
    lofted_runway(origin, lead, &w.st.players[mi])
}
#[pyfunction]
fn c_clipped_runway(w: &WState, origin: V2, lead: V2, mi: usize) -> Option<(f64, f64)> {
    clipped_runway(origin, lead, &w.st.players[mi])
}
#[pyfunction]
fn c_weight_for_lane(w: &WState, origin: V2, target: V2, ri: usize, opponents: Vec<usize>) -> f64 {
    weight_for_lane(origin, target, &w.st.players[ri], &ps(&w.st, &opponents))
}
#[pyfunction]
fn c_in_cross_zone(mut w: PyRefMut<'_, WState>, pi: usize, mind_ball: Option<V2>) -> bool {
    w.st.mind_ball = Some(mind_ball.unwrap_or(w.st.ball.pos));
    in_cross_zone(&mut w.st, pi)
}
#[pyfunction]
fn c_cross_lofts(mut w: PyRefMut<'_, WState>, pi: usize, mind_ball: Option<V2>) -> Vec<f64> {
    w.st.mind_ball = Some(mind_ball.unwrap_or(w.st.ball.pos));
    cross_lofts(&mut w.st, pi)
}
#[pyfunction]
fn c_crosses<'py>(py: Python<'py>, mut w: PyRefMut<'py, WState>, pi: usize, mind_ball: Option<V2>) -> PyResult<Bound<'py, PyList>> {
    w.st.mind_ball = Some(mind_ball.unwrap_or(w.st.ball.pos));
    let v = crosses(&mut w.st, pi);
    cand_list(py, &v)
}
#[pyfunction]
fn c_crosses_to_players<'py>(py: Python<'py>, mut w: PyRefMut<'py, WState>, pi: usize, taken: Vec<i64>, mind_ball: Option<V2>) -> PyResult<Bound<'py, PyList>> {
    w.st.mind_ball = Some(mind_ball.unwrap_or(w.st.ball.pos));
    let v = crosses_to_players(&mut w.st, pi, &taken);
    cand_list(py, &v)
}
#[pyfunction]
fn c_box_roles(mut w: PyRefMut<'_, WState>, team_id: i64, mind_ball: Option<V2>) -> (f64, Vec<(i64, V2)>) {
    w.st.mind_ball = Some(mind_ball.unwrap_or(w.st.ball.pos));
    box_roles(&mut w.st, team_id)
}
#[pyfunction]
fn c_in_their_box(w: &WState, team_id: i64, point: V2) -> bool {
    in_their_box(point, w.st.team(team_id))
}
#[pyfunction]
fn c_calling_spot(w: &WState, mi: usize) -> Option<V2> {
    calling_spot(&w.st.players[mi], &w.st)
}
#[pyfunction]
fn c_round4(x: f64) -> f64 {
    round4(x)
}
#[pyfunction]
fn c_set_order2(a: f64, b: f64) -> Vec<f64> {
    set_order2(a, b)
}
#[pyfunction]
fn c_state_dump<'py>(py: Python<'py>, w: &WState) -> PyResult<Bound<'py, PyDict>> {
    crate::bridge::dump(py, &w.st)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(c_build_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(c_lofted_shots, m)?)?;
    m.add_function(wrap_pyfunction!(c_bent_shots, m)?)?;
    m.add_function(wrap_pyfunction!(c_moving, m)?)?;
    m.add_function(wrap_pyfunction!(c_lead_point, m)?)?;
    m.add_function(wrap_pyfunction!(c_lofted_lead, m)?)?;
    m.add_function(wrap_pyfunction!(c_on_pitch, m)?)?;
    m.add_function(wrap_pyfunction!(c_ticks_to, m)?)?;
    m.add_function(wrap_pyfunction!(c_touch_ticks, m)?)?;
    m.add_function(wrap_pyfunction!(c_solve_touch, m)?)?;
    m.add_function(wrap_pyfunction!(c_solve_sprint, m)?)?;
    m.add_function(wrap_pyfunction!(c_paced_slow, m)?)?;
    m.add_function(wrap_pyfunction!(c_touch_late, m)?)?;
    m.add_function(wrap_pyfunction!(c_touch_race, m)?)?;
    m.add_function(wrap_pyfunction!(c_runway_leads, m)?)?;
    m.add_function(wrap_pyfunction!(c_reachable_overruns, m)?)?;
    m.add_function(wrap_pyfunction!(c_runway_weight, m)?)?;
    m.add_function(wrap_pyfunction!(c_lofted_runway, m)?)?;
    m.add_function(wrap_pyfunction!(c_clipped_runway, m)?)?;
    m.add_function(wrap_pyfunction!(c_weight_for_lane, m)?)?;
    m.add_function(wrap_pyfunction!(c_in_cross_zone, m)?)?;
    m.add_function(wrap_pyfunction!(c_cross_lofts, m)?)?;
    m.add_function(wrap_pyfunction!(c_crosses, m)?)?;
    m.add_function(wrap_pyfunction!(c_crosses_to_players, m)?)?;
    m.add_function(wrap_pyfunction!(c_box_roles, m)?)?;
    m.add_function(wrap_pyfunction!(c_in_their_box, m)?)?;
    m.add_function(wrap_pyfunction!(c_calling_spot, m)?)?;
    m.add_function(wrap_pyfunction!(c_round4, m)?)?;
    m.add_function(wrap_pyfunction!(c_set_order2, m)?)?;
    m.add_function(wrap_pyfunction!(c_state_dump, m)?)?;
    Ok(())
}
