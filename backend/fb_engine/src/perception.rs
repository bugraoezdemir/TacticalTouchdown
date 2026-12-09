//! perception.py: reaction time and anticipation (2026-12-02 evening, Workplan 1.15). Behind GameState.reaction.
//!
//! Every player decides on the other players as they were REACT_PLAYER_TICKS ago and the ball as it was
//! REACT_BALL_TICKS ago, carried forward by his anticipation (p + v * (anticipation * k); the ball's height also falls
//! under gravity); his own body as it is, and a ball he had at his feet within the ball's delay as it is; a ball
//! another player has is seen at that player's seen place plus its offset from him now. Each decider gets fresh tick
//! caches. The same arithmetic as Python, in the same order.

use crate::consts::constants::BALL_GRAVITY;
use crate::models::GameState;
use crate::num::V2;
use pyo3::prelude::*;
use pyo3::types::PyList;

pub const REACT_PLAYER_TICKS: usize = 15;     // the longest delay the history holds (the defaults: GameState)
pub const REACT_BALL_TICKS: usize = 8;
pub const KEEP: usize = if REACT_PLAYER_TICKS > REACT_BALL_TICKS { REACT_PLAYER_TICKS } else { REACT_BALL_TICKS } + 1;
pub const JUMP_M: f64 = 1.5;

/// One tick seen: (x, y, vx, vy) per player in st.players order; the ball's (x, y, vx, vy, height, vz); its owner.
#[derive(Clone, Debug, PartialEq)]
pub struct Seen {
    pub tick: i64,
    pub players: Vec<[f64; 4]>,
    pub ball: [f64; 6],
    pub owner: Option<i64>,
}

/// forget(): a whistle has held the match.
pub fn forget(st: &mut GameState) {
    if st.reaction {
        st.seen.clear();
    }
}

/// record(): this tick's positions, once a tick before anyone decides.
pub fn record(st: &mut GameState) {
    if !st.reaction {
        return;
    }
    let b = &st.ball;
    let row = Seen {
        tick: st.tick,
        players: st.players.iter().map(|p| [p.pos[0], p.pos[1], p.velocity[0], p.velocity[1]]).collect(),
        ball: [b.pos[0], b.pos[1], b.velocity[0], b.velocity[1], b.height, b.vz],
        owner: b.owner_id,
    };
    if st.seen.last().map(|e| e.tick) == Some(row.tick) {
        *st.seen.last_mut().unwrap() = row;
    } else {
        if let Some(last) = st.seen.last() {
            if last.tick != row.tick - 1 || jumped(&last.players, &row.players) {
                st.seen.clear(); // players set down (a keeper's gather, a restart): a fresh look
            }
        }
        st.seen.push(row);
    }
    if st.seen.len() > KEEP {
        let n = st.seen.len() - KEEP;
        st.seen.drain(..n);
    }
}

/// _jumped: has anyone moved further in one tick than running or a push can take him?
fn jumped(before: &[[f64; 4]], now: &[[f64; 4]]) -> bool {
    for (a, b) in before.iter().zip(now.iter()) {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        if dx * dx + dy * dy > JUMP_M * JUMP_M {
            return true;
        }
    }
    false
}

/// The match's delays (GameState.react_player_ticks / react_ball_ticks), at most the history's length.
fn delays(st: &GameState) -> (usize, usize) {
    (st.react_player_ticks.min(KEEP - 1), st.react_ball_ticks.min(KEEP - 1))
}

fn entry(seen: &[Seen], delay: usize) -> &Seen {
    &seen[(seen.len() - 1).saturating_sub(delay)]
}

struct Perceived {
    a: u64,
    players: Vec<(V2, V2)>,
    ball: (V2, V2, f64, f64),
    touched: Vec<i64>,
}

/// One tick's views: enter(st, i) before player i decides, leave(st) after.
pub struct View {
    now: i64,
    true_p: Vec<(V2, V2)>,
    true_b: (V2, V2, f64, f64),
    by_a: Vec<Perceived>,
    active: bool,
}

impl View {
    pub fn new(st: &GameState) -> Self {
        let b = &st.ball;
        View {
            now: st.seen.last().map(|e| e.tick).unwrap_or(st.tick),
            true_p: st.players.iter().map(|p| (p.pos, p.velocity)).collect(),
            true_b: (b.pos, b.velocity, b.height, b.vz),
            by_a: Vec::new(),
            active: false,
        }
    }

    fn seen_for(&mut self, st: &GameState, a: f64) -> usize {
        if let Some(k) = self.by_a.iter().position(|e| e.a == a.to_bits()) {
            return k;
        }
        let seen = &st.seen;
        let (dp, db) = delays(st);
        let ep = entry(seen, dp);
        let tp = a * ((self.now - ep.tick) as f64);
        let players = ep.players.iter().map(|r| ([r[0] + r[2] * tp, r[1] + r[3] * tp], [r[2], r[3]])).collect();
        let eb = entry(seen, db);
        let tb = a * ((self.now - eb.tick) as f64);
        let [x, y, vx, vy, h, vz] = eb.ball;
        let mut h2 = h + vz * tb - 0.5 * BALL_GRAVITY * tb * tb;
        let mut vz2 = vz - BALL_GRAVITY * tb;
        if h2 <= 0.0 {
            h2 = 0.0;
            vz2 = 0.0;
        }
        let ball = ([x + vx * tb, y + vy * tb], [vx, vy], h2, vz2);
        let from = (seen.len() - 1).saturating_sub(db);
        let touched: Vec<i64> = seen[from..].iter().filter_map(|e| e.owner).collect();
        self.by_a.push(Perceived { a: a.to_bits(), players, ball, touched });
        self.by_a.len() - 1
    }

    pub fn enter(&mut self, st: &mut GameState, me: usize) {
        if st.seen.is_empty() {
            return;
        }
        let a = st.players[me].anticipation;
        let k = self.seen_for(st, a);
        let pc = &self.by_a[k];
        let my_id = st.players[me].player_id;
        let my_team = st.players[me].team_id;
        let owner = st.ball.owner_id;
        // a call links two players: the man on the ball reads a team-mate who has called (or whom he signalled) at
        // once; the caller reads his team-mate on the ball, and a pass played to him, at once
        let mut linked: Vec<i64> = Vec::new();
        let mut ball_now = false;
        let mut expect = false;
        if owner == Some(my_id) {
            for (j, p) in st.players.iter().enumerate() {
                if j != me && p.team_id == my_team && called(p) {
                    linked.push(p.player_id);
                }
            }
        } else if called(&st.players[me]) {
            let k = owner.and_then(|o| st.idx(o));
            if let Some(k) = k.filter(|&k| st.players[k].team_id == my_team) {
                linked.push(st.players[k].player_id);
                ball_now = true;
            } else if owner.is_none() && st.ball.intended_receiver_id == Some(my_id) {
                expect = true;
            }
        }
        for (j, p) in st.players.iter_mut().enumerate() {
            if j == me || linked.contains(&p.player_id) {
                continue;
            }
            p.pos = pc.players[j].0;
            p.velocity = pc.players[j].1;
        }
        if ball_now || pc.touched.contains(&my_id) || owner == Some(my_id) {
            // his own ball, or his team-mate's he called to: where it is
        } else if expect {
            // the pass he called for: as it was meant until he has seen it leave the foot, then as it is
            let k = self.now - st.ball.struck_tick;
            if let Some(e) = st.ball.struck_error {
                if k >= 0 && (k as usize) < delays(st).1 {
                    let kf = k as f64;
                    let (tp, tv) = (self.true_b.0, self.true_b.1);
                    st.ball.pos = [tp[0] - e[0] * kf, tp[1] - e[1] * kf];
                    st.ball.velocity = [tv[0] - e[0], tv[1] - e[1]];
                }
            }
        } else if let Some(o) = owner.and_then(|o| st.idx(o)) {
            let tp = self.true_p[o].0;
            let tb = self.true_b.0;
            let sp = pc.players[o].0;
            st.ball.pos = [sp[0] + (tb[0] - tp[0]), sp[1] + (tb[1] - tp[1])];
        } else {
            st.ball.pos = pc.ball.0;
            st.ball.velocity = pc.ball.1;
            st.ball.height = pc.ball.2;
            st.ball.vz = pc.ball.3;
        }
        self.active = true;
        fresh_caches();
    }

    pub fn leave(&mut self, st: &mut GameState) {
        if !self.active {
            return;
        }
        for (p, (pos, vel)) in st.players.iter_mut().zip(self.true_p.iter()) {
            p.pos = *pos;
            p.velocity = *vel;
        }
        st.ball.pos = self.true_b.0;
        st.ball.velocity = self.true_b.1;
        st.ball.height = self.true_b.2;
        st.ball.vz = self.true_b.3;
        self.active = false;
    }
}

/// _called: has he called for the ball on a run (an attack call with its spot), or been signalled a run?
fn called(p: &crate::models::Player) -> bool {
    p.attack_call.as_ref().is_some_and(|c| c.spot.is_some()) || p.runway_signal.is_some()
}

/// The answers shared within a tick, cleared for the next decider (Python: tick_cache and the module caches).
fn fresh_caches() {
    crate::off_ball_def::open_epoch();
    crate::off_ball::forget_tick_caches();
    crate::pursuit::forget_tick_caches();
}

// ---- the canonical form (state_io "seen": [[tick, [[x, y, vx, vy], ...], [x, y, vx, vy, h, vz], owner], ...]) ----

pub fn load_seen(x: &Bound<'_, PyAny>) -> PyResult<Vec<Seen>> {
    let mut out = Vec::new();
    for row in x.try_iter()? {
        let row = row?;
        let tick: i64 = row.get_item(0)?.extract()?;
        let players: Vec<Vec<f64>> = row.get_item(1)?.extract()?;
        let ball: Vec<f64> = row.get_item(2)?.extract()?;
        let owner: Option<i64> = row.get_item(3)?.extract()?;
        out.push(Seen {
            tick,
            players: players.into_iter().map(|r| [r[0], r[1], r[2], r[3]]).collect(),
            ball: [ball[0], ball[1], ball[2], ball[3], ball[4], ball[5]],
            owner,
        });
    }
    Ok(out)
}

pub fn dump_seen<'py>(py: Python<'py>, seen: &[Seen]) -> PyResult<Bound<'py, PyList>> {
    let l = PyList::empty(py);
    for e in seen {
        let ps = PyList::empty(py);
        for r in &e.players {
            ps.append(PyList::new(py, r.iter())?)?;
        }
        l.append(PyList::new(py, [e.tick.into_pyobject(py)?.into_any(), ps.into_any(),
                                  PyList::new(py, e.ball.iter())?.into_any(),
                                  e.owner.into_pyobject(py)?.into_any()])?)?;
    }
    Ok(l)
}
