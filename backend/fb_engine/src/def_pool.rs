//! decisions/def_pool.py, bit for bit (FB_RUST=1: choose's sums are fb_core's `def_pool_core`, moved in below as
//! `def_pool_core`).  Defending as weighted options: a defender facing a carrier scores every option of his pool.
//!
//! `_mind.of(team, player)` is the `m: &Mind` argument of `choose` (the decider's mind).
//!
//! What the caller (the off_ball port) supplies, because it lives in off_ball.py:
//!  * the pool, already built and resolved (`PoolOption`: `DefOption.resolve()` run, `target` = the action's
//!    `target_pos`, None when the action is None); `choose` filters it as Python does (no action, KINDS, `wait`) and
//!    appends the choke options (`made = true`: their action is `OffBallAction(target, sprint=True)`);
//!  * `centre_of(defender)`: `ob._zone_centre(d, state, team, ob.defensive_bias(d, team))[0]`;
//!  * `zonal(centres, away)`: `ob._zonal_assignment(state, team, owner, away, centres)` as [(defender id, marked id)];
//!  * `view`: `carrier_view.of_opponents(state, team_id)`.
//! `choose` returns the index of the chosen option in the (mutated) pool and its utility; the chosen option's `kind`
//! may have been changed from "cut" to "choke" (Python mutates it too).
//!
//! Left out (off in both configurations): `_hold` (FB_DECIDE_EVERY = 0, so `held` is always None and `keep` does
//! nothing), `_soft.pool_noise` (FB_SOFT_BRANCH off), HOOK and TRACE (measurement), the `_TABLES` cache (the tables
//! are rebuilt per call: same numbers, the state is the frozen snapshot), and the numpy fallback of choose's sums
//! (FB_POOL_RUST=0).  `KINDS` is its default set.

use crate::carrier_view::{View, ViewOption};
use crate::consts::constants::*;
use crate::consts::decisions_def_pool::*;
use crate::ball_physics::{nominal_pass_speeds, travel_ticks};
use crate::interception::route_survival_many;
use crate::kinematics;
use crate::mind::Mind;
use crate::models::{GameState, Player, Position, Team};
use crate::num::{crt, np_clip, np_maximum, np_pow, np_sum, py_max, py_min, py_pow, V2};
use crate::tunables::ci;
use crate::value::threat;
use crate::wstate::WState;
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap};

/// The kinds `choose` keeps (FB_DEF_KINDS default); "hold" is always kept.
pub const KINDS: [&str; 5] = ["press", "mark", "cut", "choke", "recover"];

pub fn block_radius(kind: &str) -> f64 {
    let _prof = crate::prof::scope("def_pool::block_radius");
    match kind {
        "pass" => 1.5,
        "dribble" => 2.5,
        "shot" => 1.2,
        _ => 1.5,
    }
}

/// `_threat(w, k)`: the carrier's threat from the weights of his options.
pub fn threat_of(w: &[f64], k: f64) -> f64 {
    if w.is_empty() {
        return 0.0;
    }
    // w.max(): the first, replaced by a larger one (NaN propagates)
    let mut m = w[0];
    for &x in &w[1..] {
        if m.is_nan() {
            break;
        }
        if x > m || x.is_nan() {
            m = x;
        }
    }
    if m <= 0.0 {
        return 0.0;
    }
    let row: Vec<f64> = w.iter().map(|&x| np_pow(x / m, k)).collect();
    m * py_pow(np_sum(&row), 1.0 / k)
}

/// `_threat_rows`: `_threat` for every row of W (numpy fallback form; the kernel does the same sums).
pub fn threat_rows(rows: &[Vec<f64>], k: f64) -> Vec<f64> {
    let _prof = crate::prof::scope("def_pool::threat_rows");
    rows.iter()
        .map(|w| {
            if w.is_empty() {
                return 0.0;
            }
            let mut m = w[0];
            for &x in &w[1..] {
                if m.is_nan() {
                    break;
                }
                if x > m || x.is_nan() {
                    m = x;
                }
            }
            if !(m > 0.0) {
                return 0.0;
            }
            let row: Vec<f64> = w.iter().map(|&x| np_pow(x / m, k)).collect();
            m * np_pow(np_sum(&row), 1.0 / k)
        })
        .collect()
}

/// `_Paths`: the carrier's options as segments, for blocking.
#[derive(Clone, Debug)]
pub struct Paths {
    pub kind: Vec<String>,
    pub s: Vec<V2>,
    pub g: Vec<V2>,
    pub w: Vec<f64>,
    pub air: Vec<bool>,
    pub d: Vec<V2>,
    pub l2: Vec<f64>,
    pub l: Vec<f64>,
    pub speed: Vec<f64>,
    pub r: Vec<f64>,
}

impl Paths {
    /// `_Paths(options, start)`: `start` is where the carrier is now (None: each option's own start).
    pub fn new(options: &[ViewOption], start: Option<V2>) -> Self {
        let kind: Vec<String> = options.iter().map(|o| o.kind.clone()).collect();
        let s: Vec<V2> = options.iter().map(|o| start.unwrap_or(o.start)).collect();
        let g: Vec<V2> = options.iter().map(|o| o.target).collect();
        let w: Vec<f64> = options.iter().map(|o| o.w).collect();
        let air: Vec<bool> = options.iter().map(|o| o.in_air).collect();
        let speed: Vec<f64> = options.iter().map(|o| py_max(0.15, o.speed)).collect();
        let d: Vec<V2> = (0..options.len()).map(|i| [g[i][0] - s[i][0], g[i][1] - s[i][1]]).collect();
        // (D ** 2).sum(axis=1): numpy's sum of two
        let l2: Vec<f64> = d.iter().map(|v| np_maximum(v[0] * v[0] + v[1] * v[1], 1e-9)).collect();
        let l: Vec<f64> = l2.iter().map(|x| x.sqrt()).collect();
        let r: Vec<f64> = kind.iter().map(|k| block_radius(k)).collect();
        Paths { kind, s, g, w, air, d, l2, l, speed, r }
    }

    /// `block_many`: rows `x[i]` from tick `t[i]`; one row per man, one column per option.
    pub fn block_many(&self, x: &[V2], t: &[f64]) -> Vec<Vec<f64>> {
        let hi = 1.0 - AIR_ENDS;
        x.iter()
            .zip(t)
            .map(|(x, &t)| {
                (0..self.w.len())
                    .map(|p| {
                        let a0 = (x[0] - self.s[p][0]) * self.d[p][0];
                        let a1 = (x[1] - self.s[p][1]) * self.d[p][1];
                        let f = np_clip((a0 + a1) / self.l2[p], 0.0, 1.0);
                        let q0 = self.s[p][0] + self.d[p][0] * f;
                        let q1 = self.s[p][1] + self.d[p][1] * f;
                        let dist = crt::c_hypot(q0 - x[0], q1 - x[1]);
                        let t_q = f * self.l[p] / self.speed[p] + DECIDE_HORIZON;
                        let close = crt::exp(-np_pow(dist / self.r[p], 2.0));
                        let early = 1.0 / (1.0 + crt::exp((t - t_q) / BLOCK_TAU));
                        let b = close * early;
                        if self.air[p] && f > AIR_ENDS && f < hi { 0.0 } else { b }
                    })
                    .collect()
            })
            .collect()
    }

    /// `block(X, t)`: the share of each option a man at X from tick t takes away.
    pub fn block(&self, x: V2, t: f64) -> Vec<f64> {
        self.block_many(&[x], &[t]).remove(0)
    }
}

/// fb_core `def_pool_core`: choose's sums for every option of a defender at once: `_Paths.block_many`, `_threat_rows`
/// of what is left, and `_Tables.cover_many` weighed into the men held.  Returns (threat left, men held) per option;
/// the second is empty when `others` is.
#[allow(clippy::too_many_arguments)]
pub fn def_pool_core(p: &Paths, w_now: &[f64], k: f64, xs: &[V2], ts: &[f64], others: &[V2], t_pass: &[f64], danger: &[f64],
                     held_wo: &[f64], d_speed: f64, press_tau: f64) -> (Vec<f64>, Vec<f64>) {
    let _prof = crate::prof::scope("def_pool::def_pool_core");
    let (np_, nx, no) = (p.s.len(), xs.len(), others.len());
    let hi = 1.0 - AIR_ENDS;
    let inv_k = 1.0 / k;
    let dsp = if d_speed > 1e-6 { d_speed } else { 1e-6 };
    let mut thr = Vec::with_capacity(nx);
    let mut hx = Vec::with_capacity(if no > 0 { nx } else { 0 });
    let mut w = vec![0.0f64; np_];
    let mut row = vec![0.0f64; np_.max(no)];
    for i in 0..nx {
        let (x0, x1, t) = (xs[i][0], xs[i][1], ts[i]);
        for q in 0..np_ {
            let a0 = (x0 - p.s[q][0]) * p.d[q][0];
            let a1 = (x1 - p.s[q][1]) * p.d[q][1];
            let f = ((0.0 + a0 + a1) / p.l2[q]).max(0.0).min(1.0);
            let q0 = p.s[q][0] + p.d[q][0] * f;
            let q1 = p.s[q][1] + p.d[q][1] * f;
            let dist = (q0 - x0).hypot(q1 - x1);
            let t_q = f * p.l[q] / p.speed[q] + DECIDE_HORIZON;
            let qq = dist / p.r[q];
            let close = (-(qq * qq)).exp();
            let early = 1.0 / (1.0 + ((t - t_q) / BLOCK_TAU).exp());
            let b = if p.air[q] && f > AIR_ENDS && f < hi { 0.0 } else { close * early };
            w[q] = w_now[q] * (1.0 - b);
        }
        let m = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        thr.push(if np_ == 0 || !(m > 0.0) {
            0.0
        } else {
            for q in 0..np_ {
                row[q] = np_pow(w[q] / m, k);
            }
            m * np_pow(np_sum(&row[..np_]), inv_k)
        });
        if no > 0 {
            for o in 0..no {
                let tt = (others[o][0] - x0).hypot(others[o][1] - x1) / dsp;
                let cover = 1.0 / (1.0 + ((tt - t_pass[o]) / press_tau).exp());
                let held = if held_wo[o] >= cover { held_wo[o] } else { cover };
                row[o] = danger[o] * held;
            }
            hx.push(np_sum(&row[..no]));
        }
    }
    (thr, hx)
}

/// `_Tables`: where the carrier's possible receivers stand and how well they are held.
pub struct Tables {
    pub others: Vec<usize>, // indices into state.players
    pub slot: HashMap<i64, usize>,
    pub danger: Vec<f64>,
    pub t_pass: Vec<f64>,
    pub defenders: Vec<usize>, // non-GK of the defending team, squad order
    pub centres: HashMap<i64, V2>,
    own_goal_x: f64,
}

impl Tables {
    /// `_Tables(state, team, carrier, own_goal_x)`; `centre_of(d)` is off_ball's `_zone_centre(...)[0]`.
    pub fn new(state: &GameState, team: &Team, carrier: &Player, own_goal_x: f64, centre_of: &mut dyn FnMut(&Player) -> V2) -> Self {
        let goal = [own_goal_x, GOAL_CENTER_Y];
        let others: Vec<usize> = crate::offside::opponents_of(state, team.team_id)
            .iter()
            .copied()
            .filter(|&i| {
                let o = &state.players[i];
                o.position != Position::GK && o.player_id != carrier.player_id
                    && crt::c_hypot(o.pos[0] - goal[0], o.pos[1] - goal[1]) < ZONE_THREAT_FAR
            })
            .collect();
        let slot: HashMap<i64, usize> = others.iter().enumerate().map(|(j, &i)| (state.players[i].player_id, j)).collect();
        let n = others.len();
        let (mut danger, mut t_pass) = (vec![0.0; n], vec![0.0; n]);
        if n > 0 {
            let pts: Vec<V2> = others.iter().map(|&i| state.players[i].pos).collect();
            let gaps: Vec<f64> = pts.iter().map(|p| crt::c_hypot(p[0] - carrier.pos[0], p[1] - carrier.pos[1])).collect();
            let paces = nominal_pass_speeds(BALL_FRICTION_COEFF, &gaps);
            let blockers: Vec<&Player> = team.players.iter().map(|&i| &state.players[i]).collect();
            let lanes = route_survival_many(carrier.pos, &pts, &paces, BALL_FRICTION_COEFF, &blockers, None, false);
            for j in 0..n {
                let reach = FUNNEL_REACH_FLOOR + (1.0 - FUNNEL_REACH_FLOOR) * lanes[j];
                danger[j] = threat(state.players[others[j]].pos, own_goal_x) * reach;
                t_pass[j] = travel_ticks(paces[j], BALL_FRICTION_COEFF, gaps[j]);
            }
        }
        let defenders: Vec<usize> = team.players.iter().copied().filter(|&i| state.players[i].position != Position::GK).collect();
        let mut centres = HashMap::new();
        for &i in &defenders {
            let d = &state.players[i];
            centres.insert(d.player_id, centre_of(d));
        }
        Tables { others, slot, danger, t_pass, defenders, centres, own_goal_x }
    }

    /// `cover_from(d, X, j)`.
    pub fn cover_from(&self, state: &GameState, d: &Player, x: V2, j: usize) -> f64 {
        let o = &state.players[self.others[j]];
        let t = crt::c_hypot(o.pos[0] - x[0], o.pos[1] - x[1]) / py_max(d.speed, 1e-6);
        1.0 / (1.0 + crt::exp((t - self.t_pass[j]) / PRESS_TAU))
    }

    /// `cover_all(d, X)`: cover_from for every man at once.
    pub fn cover_all(&self, state: &GameState, d: &Player, x: V2) -> Vec<f64> {
        let sp = py_max(d.speed, 1e-6);
        (0..self.others.len())
            .map(|j| {
                let o = &state.players[self.others[j]];
                let t = crt::c_hypot(o.pos[0] - x[0], o.pos[1] - x[1]) / sp;
                1.0 / (1.0 + crt::exp((t - self.t_pass[j]) / PRESS_TAU))
            })
            .collect()
    }

    /// `cover_many(d, Xs)`: cover_all from many spots at once, one row a spot.
    pub fn cover_many(&self, state: &GameState, d: &Player, xs: &[V2]) -> Vec<Vec<f64>> {
        xs.iter().map(|&x| self.cover_all(state, d, x)).collect()
    }

    /// `held(away)`: how well each man is held with the men in `away` out of the assignment.  `zonal(centres, away)`
    /// is off_ball's `_zonal_assignment(...)` as [(defender id, marked player id)].
    pub fn held(&self, state: &GameState, away: &BTreeSet<i64>,
                zonal: &mut dyn FnMut(&HashMap<i64, V2>, &BTreeSet<i64>) -> Vec<(i64, i64)>) -> Vec<f64> {
        let marks = zonal(&self.centres, away);
        let mut q = vec![0.0; self.others.len()];
        for (did, man) in marks {
            let d = self.defenders.iter().map(|&i| &state.players[i]).find(|p| p.player_id == did);
            if let (Some(d), Some(&j)) = (d, self.slot.get(&man)) {
                q[j] = self.cover_from(state, d, d.pos, j);
            }
        }
        q
    }

    pub fn own_goal_x(&self) -> f64 {
        self.own_goal_x
    }
}

/// One option of the defender's pool, resolved (`DefOption` after `resolve()`).
#[derive(Clone, Debug, PartialEq)]
pub struct PoolOption {
    pub kind: String,
    pub rule_order: i64,
    pub opponent_id: Option<i64>,
    pub eligible: bool,
    /// the action's `target_pos`; None when the option has no action
    pub target: Option<V2>,
    /// appended by `choose` itself (a choke: its action is `OffBallAction(target, sprint=True)`)
    pub made: bool,
}

/// off_ball._clamp_to_pitch.
pub fn clamp_to_pitch(p: V2) -> V2 {
    [py_min(PITCH_LENGTH, py_max(0.0, p[0])), py_min(PITCH_WIDTH, py_max(0.0, p[1]))]
}

/// `_LAST`: per player, (state id, tick, the spot he chose).
pub type Last = HashMap<i64, (u64, i64, V2)>;

fn worth_of(m: &Mind, kind: &str) -> f64 {
    match kind {
        "press" => m.vals[ci("DEF_PRESS_WORTH")],
        "choke" => m.vals[ci("DEF_CHOKE_WORTH")],
        "cut" => m.vals[ci("DEF_CUT_WORTH")],
        "mark" | "mark_other" => m.vals[ci("DEF_MARK_WORTH")],
        "hold" => m.vals[ci("DEF_HOLD_WORTH")],
        "recover" => m.vals[ci("DEF_RECOVER_WORTH")],
        _ => 1.0,
    }
}

/// The best option of the pool for a defender facing a carrier: (its index in `pool`, its utility), or None (then the
/// chain decides).  `committed`: [(teammate id, the spot he chose or None)] of those who decided before him this tick;
/// `engaged`: the ids of those engaged at the carrier.
#[allow(clippy::too_many_arguments)]
pub fn choose(state: &GameState, state_id: u64, player: &Player, team: &Team, owner: Option<&Player>, view: Option<&View>,
              committed: &[(i64, Option<V2>)], engaged: &[i64], pool: &mut Vec<PoolOption>, own_goal_x: f64, wait: bool,
              m: &Mind, last_map: &mut Last, centre_of: &mut dyn FnMut(&Player) -> V2,
              zonal: &mut dyn FnMut(&HashMap<i64, V2>, &BTreeSet<i64>) -> Vec<(i64, i64)>) -> Option<(usize, f64)> {
    let _prof = crate::prof::scope("def_pool::choose");
    let owner = owner?;
    let view = view?;
    if view.options.is_empty() {
        return None;
    }
    pool.retain(|o| o.target.is_some());
    pool.retain(|o| KINDS.contains(&o.kind.as_str()) || o.kind == "hold");
    if wait {
        pool.retain(|o| o.kind != "press" && o.kind != "loose");
    }
    let paths = Paths::new(&view.options, Some(owner.pos));
    // The first man goes: with nobody engaged yet this tick, the first defender to decide closes the carrier.
    if FIRST_PRESS && engaged.is_empty() && !wait {
        if let Some(i) = pool.iter().position(|o| o.kind == "press") {
            last_map.insert(player.player_id, (state_id, state.tick, pool[i].target.unwrap()));
            crate::reclog::push_def((state.tick, player.player_id, pool[i].kind.clone(), pool[i].opponent_id)); // HOOK
            return Some((i, 0.0));
        }
    }
    let k = READ_K * m.vals[ci("DEF_OUTLET_READ")];

    // What the teammates who decided before him this tick already block: heard, not weighed.
    let mut keep = vec![1.0f64; paths.w.len()];
    let mut pressing_now = 0.0f64;
    let heard: Vec<(i64, &Player, V2)> = committed
        .iter()
        .filter_map(|&(pid, spot)| {
            let mate = team.players.iter().map(|&i| &state.players[i]).find(|p| p.player_id == pid)?;
            Some((pid, mate, spot?))
        })
        .collect();
    if !heard.is_empty() {
        let spots: Vec<V2> = heard.iter().map(|h| h.2).collect();
        let who: Vec<&Player> = heard.iter().map(|h| h.1).collect();
        let faces = kinematics::faces_if(&who, kinematics::foresight(None, None));
        let tt: Vec<f64> = who
            .iter()
            .enumerate()
            .map(|(r, q)| kinematics::reach_ticks(q.pos, q.velocity, q.speed, spots[r], 0.0, faces.as_ref().map(|f| f[r])))
            .collect();
        let b = paths.block_many(&spots, &tt);
        for (r, h) in heard.iter().enumerate() {
            for c in 0..keep.len() {
                keep[c] *= 1.0 - b[r][c];
            }
            if engaged.contains(&h.0) {
                let t_m = tt[r];
                pressing_now = py_max(pressing_now, py_min(PRESS_MAX_SHARE, PRESS_CUT * crt::exp(-t_m / PRESS_HORIZON)));
            }
        }
    }
    let w_now: Vec<f64> = (0..paths.w.len()).map(|c| paths.w[c] * keep[c] * (1.0 - pressing_now)).collect();
    let t0 = threat_of(&w_now, k);

    // The choke: a stance on one of the carrier's open exits, offered once a teammate is engaged.
    if !engaged.is_empty() && t0 > 0.0 {
        // np.argsort(-w_now): stable here (ties are exact repeats of one option)
        let mut order: Vec<usize> = (0..w_now.len()).collect();
        order.sort_by(|&a, &b| (-w_now[a]).partial_cmp(&(-w_now[b])).unwrap_or(std::cmp::Ordering::Equal));
        for &i in order.iter().take(CHOKE_EXITS as usize) {
            if paths.kind[i] == "shot" {
                continue;
            }
            for &f in CHOKE_FRACTIONS.iter() {
                let x = clamp_to_pitch([paths.s[i][0] + paths.d[i][0] * f, paths.s[i][1] + paths.d[i][1] * f]);
                pool.push(PoolOption { kind: "choke".into(), rule_order: 99, opponent_id: view.options[i].recipient_id, eligible: true,
                                       target: Some(x), made: true });
            }
        }
    }

    let tables = { let _p = crate::prof::scope("def_pool::choose.tables"); Tables::new(state, team, owner, own_goal_x, centre_of) };
    // How well the men are held without him: the assignment redone with him out.
    let mut away: BTreeSet<i64> = engaged.iter().copied().collect();
    away.insert(player.player_id);
    let held_wo = { let _p = crate::prof::scope("def_pool::choose.held"); tables.held(state, &away, zonal) };
    let prod: Vec<f64> = (0..held_wo.len()).map(|j| tables.danger[j] * held_wo[j]).collect();
    let h_wo = np_sum(&prod);
    // The team's rules as a standing instruction: the option the chain would pick gets a share of the danger at stake.
    let mut rule_pick: Option<usize> = None;
    let mut ruled: Vec<usize> = (0..pool.len()).filter(|&i| pool[i].rule_order < 99).collect();
    ruled.sort_by_key(|&i| pool[i].rule_order); // stable
    for i in ruled {
        if pool[i].eligible {
            rule_pick = Some(i);
            break;
        }
    }
    let last = last_map.get(&player.player_id).copied();
    let xs: Vec<V2> = pool.iter().map(|o| o.target.unwrap()).collect();
    // his time to each spot (off_ball._etas) x DEF_REACH_DOUBT
    let f = kinematics::face_if(player, kinematics::foresight(None, None));
    let doubt = m.vals[ci("DEF_REACH_DOUBT")];
    let ts: Vec<f64> = xs.iter().map(|&x| kinematics::reach_ticks(player.pos, player.velocity, player.speed, x, 0.0, f) * doubt).collect();
    let others: Vec<V2> = if !held_wo.is_empty() { tables.others.iter().map(|&i| state.players[i].pos).collect() } else { Vec::new() };
    let (thr, hx) = def_pool_core(&paths, &w_now, k, &xs, &ts, &others,
                                  if !held_wo.is_empty() { &tables.t_pass } else { &[] },
                                  if !held_wo.is_empty() { &tables.danger } else { &[] },
                                  &held_wo, player.speed, PRESS_TAU);
    let has_hx = !held_wo.is_empty();
    let engaged_any = !engaged.is_empty();
    let (mut best, mut best_u) = (None::<usize>, f64::NEG_INFINITY);
    for i in 0..pool.len() {
        let x = xs[i];
        let t = ts[i];
        let mut gain = t0 - thr[i];
        if pool[i].kind == "press" {
            let extra = py_min(PRESS_MAX_SHARE, PRESS_CUT * crt::exp(-t / PRESS_HORIZON));
            gain += py_max(0.0, extra - pressing_now) * thr[i];
        }
        if has_hx {
            let h_x = hx[i];
            gain += m.vals[ci("DEF_COVER_WORTH")] * HOLD_SCALE * (h_x - h_wo);
        }
        if pool[i].kind == "hold" {
            gain += HOLD_PRIOR * (t0 + h_wo);
        }
        let kind: &str = if pool[i].kind == "cut" && engaged_any { "choke" } else { &pool[i].kind };
        let mut u = worth_of(m, kind) * gain;
        if rule_pick == Some(i) {
            u += RULE_PRIOR * m.vals[ci("DEF_RULE_TRUST")] * (t0 + h_wo);
        }
        if let Some(l) = last {
            if l.0 == state_id && state.tick - l.1 <= 2 && crt::c_hypot(x[0] - l.2[0], x[1] - l.2[1]) < STICK_M {
                u += STICK * t0;
            }
        }
        if u > best_u {
            best = Some(i);
            best_u = u;
        }
    }
    let b = best.expect("an empty pool"); // Python: AttributeError on None
    last_map.insert(player.player_id, (state_id, state.tick, xs[b]));
    if pool[b].kind == "cut" && engaged_any {
        pool[b].kind = "choke".into();
    }
    crate::reclog::push_def((state.tick, player.player_id, pool[b].kind.clone(), pool[b].opponent_id)); // HOOK
    Some((b, best_u))
}

// ---- twins (parity checks) --------------------------------------------------------------------------------------

type OptRow = (String, V2, V2, f64, f64, f64, Option<i64>, bool, f64);
type PoolRow = (String, i64, Option<i64>, bool, Option<V2>);

fn view_of(rows: Vec<OptRow>) -> View {
    View {
        tick: 0, state_id: 0, carrier_id: 0, team_id: 0,
        options: rows
            .into_iter()
            .map(|(kind, start, target, p, v, w, recipient_id, in_air, speed)| ViewOption { kind, start, target, p, v, w, recipient_id, in_air, speed })
            .collect(),
    }
}

#[pyfunction]
fn dp_threat(w: Vec<f64>, k: f64) -> f64 {
    threat_of(&w, k)
}

#[pyfunction]
fn dp_threat_rows(rows: Vec<Vec<f64>>, k: f64) -> Vec<f64> {
    threat_rows(&rows, k)
}

/// _Paths.block_many (and block with one row): rows of `block_many(X, t)`.
#[pyfunction]
fn dp_block_many(options: Vec<OptRow>, start: Option<V2>, x: Vec<V2>, t: Vec<f64>) -> Vec<Vec<f64>> {
    Paths::new(&view_of(options).options, start).block_many(&x, &t)
}

#[pyfunction]
fn dp_block(options: Vec<OptRow>, start: Option<V2>, x: V2, t: f64) -> Vec<f64> {
    Paths::new(&view_of(options).options, start).block(x, t)
}

/// _Paths's arrays: (S, D, L2, L, speed, R) rows.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn dp_paths(options: Vec<OptRow>, start: Option<V2>) -> (Vec<V2>, Vec<V2>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let p = Paths::new(&view_of(options).options, start);
    (p.s, p.d, p.l2, p.l, p.speed, p.r)
}

/// _Tables over a loaded state: (others' player ids, danger, t_pass, held(away) for each of `aways`), the centres
/// and the zonal assignments coming from Python.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn dp_tables(w: &WState, team_id: i64, carrier: usize, own_goal_x: f64, centres: Vec<(i64, V2)>, marks: Vec<(i64, i64)>, away: Vec<i64>,
             cover_player: usize, cover_x: Vec<V2>) -> (Vec<i64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
    let st = &w.st;
    let team = st.team(team_id);
    let cm: HashMap<i64, V2> = centres.into_iter().collect();
    let t = Tables::new(st, team, &st.players[carrier], own_goal_x, &mut |d: &Player| cm[&d.player_id]);
    let away: BTreeSet<i64> = away.into_iter().collect();
    let held = t.held(st, &away, &mut |_c, _a| marks.clone());
    let d = &st.players[cover_player];
    let ca = if cover_x.is_empty() { Vec::new() } else { t.cover_all(st, d, cover_x[0]) };
    let cmny = t.cover_many(st, d, &cover_x);
    (t.others.iter().map(|&i| st.players[i].player_id).collect(), t.danger.clone(), t.t_pass.clone(), held, ca, cmny,
     (0..t.others.len()).map(|j| t.cover_from(st, d, d.pos, j)).collect())
}

/// choose over a loaded state.  `pool` rows: (kind, rule_order, opponent_id, eligible, target or None).  Returns
/// None, or (index, utility, the pool after choose as rows with `made` flags).
#[pyfunction]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn dp_choose(mut w: PyRefMut<WState>, player: usize, owner: Option<usize>, view: Option<Vec<OptRow>>, committed: Vec<(i64, Option<V2>)>,
             engaged: Vec<i64>, pool: Vec<PoolRow>, own_goal_x: f64, wait: bool, state_id: u64, last: Option<(u64, i64, V2)>,
             centres: Vec<(i64, V2)>, marks: Vec<(i64, i64)>) -> Option<(usize, f64, Vec<(PoolRow, bool)>, Option<(u64, i64, V2)>)> {
    let tid = w.st.players[player].team_id;
    let m = crate::mind::of(&mut w.st, tid, Some(player), None, false);
    let st = &w.st;
    let team = st.team(tid);
    let mut pool: Vec<PoolOption> = pool
        .into_iter()
        .map(|(kind, rule_order, opponent_id, eligible, target)| PoolOption { kind, rule_order, opponent_id, eligible, target, made: false })
        .collect();
    let view = view.map(view_of);
    let mut last_map: Last = HashMap::new();
    if let Some(l) = last {
        last_map.insert(st.players[player].player_id, l);
    }
    let cm: HashMap<i64, V2> = centres.into_iter().collect();
    let r = choose(st, state_id, &st.players[player], team, owner.map(|i| &st.players[i]), view.as_ref(), &committed, &engaged, &mut pool,
                   own_goal_x, wait, &m, &mut last_map, &mut |d: &Player| cm[&d.player_id], &mut |_c, _a| marks.clone())?;
    let rows = pool
        .iter()
        .map(|o| ((o.kind.clone(), o.rule_order, o.opponent_id, o.eligible, o.target), o.made))
        .collect();
    Some((r.0, r.1, rows, last_map.get(&st.players[player].player_id).copied()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dp_threat, m)?)?;
    m.add_function(wrap_pyfunction!(dp_threat_rows, m)?)?;
    m.add_function(wrap_pyfunction!(dp_block_many, m)?)?;
    m.add_function(wrap_pyfunction!(dp_block, m)?)?;
    m.add_function(wrap_pyfunction!(dp_paths, m)?)?;
    m.add_function(wrap_pyfunction!(dp_tables, m)?)?;
    m.add_function(wrap_pyfunction!(dp_choose, m)?)?;
    Ok(())
}
