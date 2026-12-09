//! decisions/carrier_view.py: the carrier's view of his options, kept for the defenders (workplan 8.12).
//!
//! Python keeps the views in a module-level dict `_VIEWS` (by the carrier's team id); here `CarrierViews` is that dict,
//! owned by whoever runs the match. `state_id` is Python's `id(state)`: any number that is the same for one match and
//! different between matches. `candidates` are the carrier's scored options (`ViewCand`).

use crate::consts::decisions_carrier_view::{KEEP, MAX_AGE_TICKS};
use crate::models::Player;
use crate::num::V2;
use pyo3::prelude::*;

/// One scored option the carrier left (carrier_view.Option).
#[derive(Clone, Debug, PartialEq)]
pub struct ViewOption {
    pub kind: String,
    pub start: V2,
    pub target: V2,
    pub p: f64,
    pub v: f64,
    pub w: f64,
    pub recipient_id: Option<i64>,
    pub in_air: bool,
    pub speed: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct View {
    pub tick: i64,
    pub state_id: u64,
    pub carrier_id: i64,
    pub team_id: i64,
    pub options: Vec<ViewOption>,
}

/// What `keep` reads of a candidate: kind, target, p, v (None if not scored), recipient_id, vz, speed.
#[derive(Clone, Debug)]
pub struct ViewCand {
    pub kind: String,
    pub target: V2,
    pub p: Option<f64>,
    pub v: Option<f64>,
    pub recipient_id: Option<i64>,
    pub vz: f64,
    pub speed: f64,
}

/// `_VIEWS`: by the carrier's team id, in insertion order (a dict: re-setting a key keeps its place).
#[derive(Clone, Debug, Default)]
pub struct CarrierViews {
    pub views: Vec<(i64, View)>,
}

impl CarrierViews {
    pub fn new() -> Self {
        CarrierViews { views: Vec::new() }
    }

    /// keep(player, state, candidates): after the carrier's decision: his scored options, best first.
    pub fn keep(&mut self, player: &Player, tick: i64, state_id: u64, candidates: &[ViewCand]) {
        let mut rows: Vec<ViewOption> = Vec::new();
        for c in candidates {
            let (p, v) = match (c.p, c.v) {
                (Some(p), Some(v)) if c.kind != "hold" => (p, v),
                _ => continue,
            };
            if !(p > 0.0 && v > 0.0) {
                continue;
            }
            rows.push(ViewOption {
                kind: c.kind.clone(), start: player.pos, target: c.target, p, v, w: p * v, recipient_id: c.recipient_id,
                in_air: c.vz > 0.0, speed: c.speed,
            });
        }
        // sort(key=-w): stable
        rows.sort_by(|a, b| (-a.w).partial_cmp(&(-b.w)).unwrap_or(std::cmp::Ordering::Equal));
        rows.truncate(KEEP as usize);
        let view = View { tick, state_id, carrier_id: player.player_id, team_id: player.team_id, options: rows };
        match self.views.iter_mut().find(|(t, _)| *t == player.team_id) {
            Some((_, v)) => *v = view,
            None => self.views.push((player.team_id, view)),
        }
    }

    /// of_opponents(state, defending_team_id): the view of the carrier the defending side faces, if fresh.
    pub fn of_opponents(&self, tick: i64, state_id: u64, defending_team_id: i64) -> Option<&View> {
        for (tid, view) in &self.views {
            let age = tick - view.tick;
            if *tid != defending_team_id && view.state_id == state_id && 0 <= age && age <= MAX_AGE_TICKS {
                return Some(view);
            }
        }
        None
    }

    /// clear().
    pub fn clear(&mut self) {
        self.views.clear();
    }
}

// ── twin: a stateful object holding one dict ──────────────────────────────────

type OptRow = (String, V2, V2, f64, f64, f64, Option<i64>, bool, f64);
type ViewRow = (i64, u64, i64, i64, Vec<OptRow>);

fn row(v: &View) -> ViewRow {
    (v.tick, v.state_id, v.carrier_id, v.team_id,
     v.options.iter().map(|o| (o.kind.clone(), o.start, o.target, o.p, o.v, o.w, o.recipient_id, o.in_air, o.speed)).collect())
}

#[pyclass(name = "CarrierViews")]
struct PyCarrierViews {
    inner: CarrierViews,
}

#[pymethods]
impl PyCarrierViews {
    #[new]
    fn new() -> Self {
        PyCarrierViews { inner: CarrierViews::new() }
    }
    /// keep(player_pos, player_id, team_id, tick, state_id, candidates=[(kind, target, p, v, recipient_id, vz, speed)])
    #[allow(clippy::type_complexity)]
    fn keep(&mut self, player_pos: V2, player_id: i64, team_id: i64, tick: i64, state_id: u64,
            candidates: Vec<(String, V2, Option<f64>, Option<f64>, Option<i64>, f64, f64)>) {
        let player = stub_player(player_pos, player_id, team_id);
        let cs: Vec<ViewCand> = candidates
            .into_iter()
            .map(|(kind, target, p, v, recipient_id, vz, speed)| ViewCand { kind, target, p, v, recipient_id, vz, speed })
            .collect();
        self.inner.keep(&player, tick, state_id, &cs);
    }
    fn of_opponents(&self, tick: i64, state_id: u64, defending_team_id: i64) -> Option<ViewRow> {
        self.inner.of_opponents(tick, state_id, defending_team_id).map(row)
    }
    fn clear(&mut self) {
        self.inner.clear();
    }
    /// every view in dict order: (team id, view)
    fn all(&self) -> Vec<(i64, ViewRow)> {
        self.inner.views.iter().map(|(t, v)| (*t, row(v))).collect()
    }
}

/// A Player with only what `keep` reads (the twin has no state).
fn stub_player(pos: V2, player_id: i64, team_id: i64) -> Player {
    use crate::models::Position;
    Player {
        player_id, team_id, name: String::new(), position: Position::CM, tactical: String::new(), pos, velocity: [0.0, 0.0],
        speed: 0.0, strength: 0.0, intelligence: 0.0, passing: 0.0, goalkeeping: 0.0, assigned_pos: pos, marking_target_id: None,
        has_ball: false, runway_signal: None, attack_call: None, join_cooldown_until: 0, shooting: 0.0, dribbling: 0.0,
        last_off_ball_target: None, meet_target: None, coming_to_strike: 0, leapt_at: 0, leap_y: 0.0, marking_id: None,
        facing: None, hold_ticks: 0, turn_aim: None, dribble_heading: None, prev_move_target: None, first_touch_speed: 0.0,
        first_touch_velocity: None, first_touch_height: 0.0, push_load: 0.0, anticipation: 1.0, bias: [None; 20], mind: None, mind_at: 0,
        mind_key: None,
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCarrierViews>()?;
    Ok(())
}
