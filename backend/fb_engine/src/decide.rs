//! The decision layer of game_loop.tick (COMPUTE) in Rust: the decision order, every player's decision from the
//! frozen snapshot (off-ball players see what team-mates ahead of them committed to), the side's run calls, pushes on
//! purpose; and the decision-like steps APPLY and the restart set-ups call (shape calls, the throw-in defence).
//! Behind the cargo feature "decisions" until on_ball/off_ball/runs are merged (WP11 phase 3).

use crate::actions::{Action, OffBallAction};
use crate::config::Ctx;
use crate::game_loop::{decision_order, Decide, Decisions};
use crate::models::GameState;
use crate::num::*;

/// The engine's own decisions, with what they keep between ticks: the carrier's view of his options for the
/// defenders (carrier_view._VIEWS, read up to MAX_AGE_TICKS later) and the match's id (Python's id(state)).
pub struct RustDecide {
    pub views: crate::carrier_view::CarrierViews,
    pub state_id: u64,
}

thread_local! {
    /// CPU spent per part of the tick, nanoseconds: runs, decision order, on-ball, off-ball, pushes, apply+rest.
    pub static PROF: std::cell::RefCell<[u128; 8]> = const { std::cell::RefCell::new([0; 8]) };
}

fn prof_add(k: usize, t: std::time::Instant) {
    PROF.with(|p| p.borrow_mut()[k] += t.elapsed().as_nanos());
}

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl RustDecide {
    pub fn new() -> Self {
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        RustDecide { views: crate::carrier_view::CarrierViews::new(), state_id: id }
    }
    /// The defending half reads these thread-locally (off_ball_def.rs): set them before anyone decides.
    fn publish(&self) {
        crate::off_ball_def::set_state_id(self.state_id);
        crate::off_ball_def::set_views(&self.views);
    }
}

impl Decide for RustDecide {
    fn decide(&mut self, st: &mut GameState, ctx: &mut Ctx) -> Decisions {
        let t0 = std::time::Instant::now();
        let runs = if crate::consts::decisions_runs::RUNNER_CALLS { crate::runs::decide_runs(st) } else { None };
        prof_add(0, t0);
        let mut actions: Vec<Option<Action>> = vec![None; st.players.len()];
        let mut committed: Vec<(i64, Vec<(i64, V2)>)> = vec![(st.home.team_id, Vec::new()), (st.away.team_id, Vec::new())];
        self.publish();
        crate::off_ball_def::open_epoch();
        let t1 = std::time::Instant::now();
        let order = decision_order(st, ctx);
        prof_add(1, t1);
        // reaction time (perception.rs): each decides on what he saw a moment ago, his own body as it is
        let mut view = if st.reaction { Some(crate::perception::View::new(st)) } else { None };
        for i in order {
            if let Some(v) = view.as_mut() {
                v.enter(st, i);
            }
            if st.players[i].has_ball {
                let sid = self.state_id;
                let t2 = std::time::Instant::now();
                actions[i] = Some(Action::On(crate::on_ball::on_ball_decision(st, i, &mut self.views, sid)));
                self.publish();
                prof_add(2, t2);
            } else {
                let tid = st.players[i].team_id;
                let k = if committed[0].0 == tid { 0 } else { 1 };
                let t3 = std::time::Instant::now();
                let a = crate::off_ball::off_ball_decision(st, ctx, i, &committed[k].1);
                prof_add(if st.players[i].team_id == crate::runs::team_in_possession(st).0.unwrap_or(-1) { 3 } else { 4 }, t3);
                committed[k].1.push((st.players[i].player_id, a.target_pos));
                actions[i] = Some(Action::Off(a));
            }
            if let Some(v) = view.as_mut() {
                v.leave(st);
            }
        }
        crate::off_ball_def::close_epoch();
        let mut actions: Vec<Action> = actions.into_iter().map(|a| a.expect("every player decides")).collect();
        let t5 = std::time::Instant::now();
        let push = if crate::consts::decisions_push_intent::INTENT {
            crate::push_intent::decide(st, &mut actions)
        } else {
            Vec::new()
        };
        prof_add(5, t5);
        Decisions { actions, push, runs }
    }

    fn shape_calls(&mut self, st: &mut GameState, ctx: &mut Ctx) {
        crate::shape_call::update_shape_calls(st, ctx);
    }

    fn shape_anchor(&mut self, st: &mut GameState, ctx: &mut Ctx, p: usize, team_id: i64) -> V2 {
        let _ = (ctx, team_id);
        let ball = st.ball.pos;
        crate::off_ball::shape_anchor(st, p, ball, true)
    }

    /// _throw_in_defence: the defending side's own off-ball decisions, read as if the thrower already had the ball on
    /// the spot; nobody within THROW_DISTANCE_M of the thrower.
    fn throw_in_defence(&mut self, st: &mut GameState, ctx: &mut Ctx) -> Vec<(i64, OffBallAction)> {
        let setup = st.restart_setup.clone().expect("a throw-in set-up");
        let t = st.idx(setup.taker_id).expect("the taker");
        let saved = (st.players[t].pos, st.players[t].has_ball, st.ball.owner_id, st.ball.last_toucher_team_id);
        let saved_v = st.players[t].velocity;
        st.players[t].pos = setup.spot;
        st.players[t].has_ball = true;
        st.ball.owner_id = Some(setup.taker_id);
        st.ball.last_toucher_team_id = Some(st.players[t].team_id);
        let rules = st.rules_restart;
        if rules {
            // read as standing on the spot (2026-12-02): his run to the ball is not a carrier's run
            st.players[t].velocity = [0.0, 0.0];
        }
        let mut out: Vec<(i64, OffBallAction)> = Vec::new();
        let mut committed: Vec<(i64, V2)> = Vec::new();
        self.publish();
        crate::off_ball_def::open_epoch();
        for i in decision_order(st, ctx) {
            if st.players[i].team_id == setup.team_id {
                continue;
            }
            let a = crate::off_ball::off_ball_decision(st, ctx, i, &committed);
            committed.push((st.players[i].player_id, a.target_pos));
            out.push((st.players[i].player_id, a));
        }
        crate::off_ball_def::close_epoch();
        st.players[t].pos = saved.0;
        st.players[t].has_ball = saved.1;
        st.ball.owner_id = saved.2;
        st.ball.last_toucher_team_id = saved.3;
        st.players[t].velocity = saved_v;
        // rules_restart: the distance by kind, half a metre to spare; else the law's 2 m as before
        let dist = crate::restart_runs::keep_m(st, &setup.kind) + if rules { 0.5 } else { 0.0 };
        for (pid, a) in out.iter_mut() {
            if rules {
                // a man inside the distance leaves it straight away from the ball, 2 m beyond it
                let me = st.idx(*pid).expect("defender");
                let gap = sub(st.players[me].pos, setup.spot);
                let d = crt::c_hypot(gap[0], gap[1]);
                if d < dist {
                    let way = if d > 1e-9 {
                        div(gap, d)
                    } else {
                        [0.0, if setup.spot[1] < crate::consts::constants::PITCH_WIDTH / 2.0 { 1.0 } else { -1.0 }]
                    };
                    a.target_pos = add(setup.spot, mul(way, dist + 2.0));
                    continue;
                }
            }
            let gap = sub(a.target_pos, setup.spot);
            let d = crt::c_hypot(gap[0], gap[1]);
            if d < dist {
                let way = if d > 1e-9 {
                    div(gap, d)
                } else {
                    [0.0, if setup.spot[1] < crate::consts::constants::PITCH_WIDTH / 2.0 { 1.0 } else { -1.0 }]
                };
                a.target_pos = add(setup.spot, mul(way, dist));
            }
        }
        out
    }
}

// ---- a match played by the Rust engine, for Python (parity/check_match.py, and later the arena) -----------------

use pyo3::prelude::*;
use pyo3::types::PyDict;

/// A match in Rust: made from a Python state (state_io.export), played tick by tick by the Rust engine.
#[pyclass(name = "Match", unsendable)]
pub struct PyMatch {
    st: GameState,
    ctx: Ctx,
    d: RustDecide,
    /// log the recorder's hooks while playing (reclog)
    recording: bool,
}

#[pymethods]
impl PyMatch {
    #[new]
    fn new(config: &str, state: &Bound<'_, PyDict>) -> PyResult<Self> {
        let cfg = crate::config::Config::by_name(config).ok_or_else(|| pyo3::exceptions::PyValueError::new_err("config"))?;
        Ok(PyMatch { st: crate::bridge::load(state)?, ctx: Ctx::new(cfg), d: RustDecide::new(), recording: false })
    }
    /// Play up to `n` ticks (stops at full time); returns the tick reached.
    fn play(&mut self, n: usize) -> i64 {
        crate::reclog::set_on(self.recording);
        let _off = Off;
        for _ in 0..n {
            if self.st.finished {
                break;
            }
            let t = std::time::Instant::now();
            crate::game_loop::tick(&mut self.st, &mut self.ctx, &mut self.d, &mut |_| {});
            prof_add(6, t);
        }
        self.st.tick
    }
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::bridge::dump(py, &self.st)
    }
    /// The state changed from outside mid-match (2026-12-06, the ladder's live match on Rust: the user's tactics, the
    /// manager's changes): the new canonical state in place of this one, the match's own memory kept (the carrier's
    /// views, the luck, mind.BALL), as Python keeps its module-level memory when the state is edited in place.
    /// The lenses (on the state, not in the canonical form) are carried over.
    fn reload(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        let lenses = self.st.lenses.clone();
        self.st = crate::bridge::load(state)?;
        self.st.lenses = lenses;
        Ok(())
    }
    /// The arena's lens for one player (arena.py JM[pid] and judge_params.JUDGE[pid]; see judgement::Lens): `taste` =
    /// the first 18 numbers of his taste (p:<kind>, v:<kind>), `jm` = (a, b, c, d), 9 each, as the arena stores them.
    #[pyo3(signature = (player_id, taste=None, jm=None))]
    fn set_lens(&mut self, player_id: i64, taste: Option<Vec<f64>>, jm: Option<[Vec<f64>; 4]>) -> PyResult<()> {
        let bad = |m: &str| pyo3::exceptions::PyValueError::new_err(m.to_string());
        if self.st.idx(player_id).is_none() {
            return Err(bad("set_lens: no such player"));
        }
        let taste = match taste {
            None => None,
            Some(t) if t.len() >= 18 => Some(std::array::from_fn(|i| t[i])),
            Some(_) => return Err(bad("set_lens: taste needs 18 numbers at least")),
        };
        let jm = match jm {
            None => None,
            Some(j) if j.iter().all(|r| r.len() == 9) => Some(std::array::from_fn(|r| std::array::from_fn(|i| j[r][i]))),
            Some(_) => return Err(bad("set_lens: jm needs 4 rows of 9")),
        };
        let mut lenses = (*self.st.lenses).clone();
        if taste.is_none() && jm.is_none() {
            lenses.remove(&player_id);
        } else {
            lenses.insert(player_id, crate::judgement::Lens { taste, jm });
        }
        self.st.lenses = std::sync::Arc::new(lenses);
        Ok(())
    }
    /// Recording on or off (the league's recorder, reclog.rs): while on, every carrier decision and defender's choice
    /// of the ticks played is logged for `take_records`.
    fn record(&mut self, on: bool) {
        self.recording = on;
    }
    /// The decisions and defenders' choices logged since the last call (reclog::DecRec, reclog::DefRec).
    fn take_records(&self) -> (Vec<crate::reclog::DecRec>, Vec<crate::reclog::DefRec>) {
        crate::reclog::take()
    }
    /// What the league's recorder reads of the state after a tick (personal/rust_league.py keeps a Python state in
    /// step with it): ((tick, half, finished, home score, away score, restart pause, kickoff pending, pending places,
    /// home direction, away direction), ball, players, (home stats, away stats)).
    /// ball = (pos, velocity, (height, vz, curl), state, owner, struck tick, intended receiver, pass target, last
    /// shooter); a player = (id, pos, velocity, facing, has ball, (first touch speed, first touch height, hold ticks),
    /// assigned pos, speed).
    #[allow(clippy::type_complexity)]
    fn frame(&self) -> (
        (i64, i64, bool, i64, i64, i64, bool, bool, i64, i64),
        (V2, V2, (f64, f64, f64), &'static str, Option<i64>, i64, Option<i64>, Option<V2>, Option<i64>),
        Vec<(i64, V2, V2, Option<V2>, bool, (f64, f64, i64), V2, f64)>,
        (std::collections::BTreeMap<String, i64>, std::collections::BTreeMap<String, i64>),
    ) {
        let s = &self.st;
        let b = &s.ball;
        (
            (s.tick, s.half, s.finished, s.home_score, s.away_score, s.restart_pause, s.kickoff_pending,
             s.pending_places.is_some(), s.home.direction, s.away.direction),
            (b.pos, b.velocity, (b.height, b.vz, b.curl), b.state.name(), b.owner_id, b.struck_tick, b.intended_receiver_id,
             b.pass_target, b.last_shooter_id),
            s.players
                .iter()
                .map(|p| (p.player_id, p.pos, p.velocity, p.facing, p.has_ball, (p.first_touch_speed, p.first_touch_height, p.hold_ticks),
                          p.assigned_pos, p.speed))
                .collect(),
            (s.stats.home.v.clone(), s.stats.away.v.clone()),
        )
    }
    /// What the arena reads after every tick: (tick, finished, ball owner id, ball x, ball y, home shots, away shots,
    /// home direction, away direction).
    #[allow(clippy::type_complexity)]
    fn glance(&self) -> (i64, bool, Option<i64>, f64, f64, i64, i64, i64, i64) {
        let shots = |t: &crate::models::TeamStats| t.v.get("shots").copied().unwrap_or(0);
        (self.st.tick, self.st.finished, self.st.ball.owner_id, self.st.ball.pos[0], self.st.ball.pos[1],
         shots(&self.st.stats.home), shots(&self.st.stats.away), self.st.home.direction, self.st.away.direction)
    }
    #[getter]
    fn finished(&self) -> bool {
        self.st.finished
    }
    #[getter]
    fn score(&self) -> (i64, i64) {
        (self.st.home_score, self.st.away_score)
    }
}

/// Turns the recording log off when `play` ends (also after a panic).
struct Off;
impl Drop for Off {
    fn drop(&mut self) {
        crate::reclog::set_on(false);
    }
}

/// prof(reset): the CPU per part of the tick in seconds: runs, order, on-ball, off-ball attacking side,
/// off-ball defending side, pushes, whole tick.
#[pyfunction]
fn prof(reset: bool) -> Vec<f64> {
    PROF.with(|p| {
        let v = p.borrow().iter().map(|&x| x as f64 * 1e-9).collect();
        if reset {
            *p.borrow_mut() = [0; 8];
        }
        v
    })
}

/// set_gene_range(lo, hi): mind.GENE_MIN / GENE_MAX for every mind made afterwards in this process (the arena
/// widens them to 1/8 .. 8, as it does in Python); gene_range() reads them.
#[pyfunction]
fn set_gene_range(lo: f64, hi: f64) {
    crate::mind::set_gene_range(lo, hi)
}
#[pyfunction]
fn gene_range() -> (f64, f64) {
    crate::mind::gene_range()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(set_gene_range, m)?)?;
    m.add_function(wrap_pyfunction!(gene_range, m)?)?;
    m.add_class::<PyMatch>()?;
    m.add_function(wrap_pyfunction!(prof, m)?)?;
    Ok(())
}
