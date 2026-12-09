//! Python-callable twins of off_ball_def.rs (the parity checks, parity_wH/): one `DefScratch` object holds what the
//! match owns (the scratch, the carrier views, the state id); every method takes a loaded state (`fe.w_load(canon)`).
//! Players and teams are given by id, as in the canonical form.

use crate::actions::OffBallAction;
use crate::carrier_view::{CarrierViews, View, ViewOption};
use crate::models::Player;
use crate::num::V2;
use crate::off_ball_def::*;
use crate::wstate::WState;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::{BTreeSet, HashMap};

type ActionRow = (V2, bool, Option<f64>, bool, bool, Option<V2>, Option<i64>, Option<f64>);
type OptRow = (String, V2, V2, f64, f64, f64, Option<i64>, bool, f64);

fn row(a: &OffBallAction) -> ActionRow {
    (a.target_pos, a.sprint, a.pace, a.through, a.dive, a.press_velocity, a.marking_id, a.sprint_share)
}

fn ix(w: &WState, id: i64) -> usize {
    w.st.idx(id).unwrap_or_else(|| panic!("no player {id}"))
}

#[pyclass(unsendable, name = "DefScratch")]
pub struct PyDef {
    sc: Scratch,
    views: CarrierViews,
    state_id: u64,
}

#[pymethods]
impl PyDef {
    #[new]
    fn new(smooth_pace: bool, state_id: u64) -> Self {
        PyDef { sc: Scratch::new(smooth_pace), views: CarrierViews::new(), state_id }
    }

    fn open_epoch(&self) {
        self.sc.open_epoch();
    }

    fn close_epoch(&self) {
        self.sc.close_epoch();
    }

    /// mind.BALL = where the ball is (the state's own tick), once per loaded state.
    fn prep(&self, mut w: PyRefMut<WState>) {
        w.st.mind_ball = Some(w.st.ball.pos);
    }

    /// The carrier view the defenders of `team_id`'s opponents read: options as carrier_view.Option rows.
    fn set_view(&mut self, tick: i64, carrier_id: i64, team_id: i64, options: Vec<OptRow>) {
        let options = options
            .into_iter()
            .map(|(kind, start, target, p, v, w, recipient_id, in_air, speed)| ViewOption { kind, start, target, p, v, w, recipient_id, in_air, speed })
            .collect();
        self.views.views = vec![(team_id, View { tick, state_id: self.state_id, carrier_id, team_id, options })];
    }

    /// The state after the decisions (bridge::dump).
    fn dump<'py>(&self, py: Python<'py>, w: PyRef<WState>) -> PyResult<Bound<'py, PyDict>> {
        crate::bridge::dump(py, &w.st)
    }

    /// off_ball._out_of_possession after mind.enter(team, player).
    fn out_of_possession(&self, mut w: PyRefMut<WState>, pid: i64, owner_id: Option<i64>, committed: Vec<(i64, V2)>) -> ActionRow {
        let i = ix(&w, pid);
        let tid = w.st.players[i].team_id;
        let m = crate::mind::of(&mut w.st, tid, Some(i), None, true);
        let owner = owner_id.map(|o| ix(&w, o));
        let a = out_of_possession_with(&mut w.st, &self.sc, &self.views, self.state_id, &m, i, owner, &committed);
        row(&a)
    }

    /// off_ball._gk_decision after mind.enter(team, player).
    fn gk_decision(&self, mut w: PyRefMut<WState>, pid: i64, own_goal_x: f64) -> ActionRow {
        let i = ix(&w, pid);
        let tid = w.st.players[i].team_id;
        let _ = crate::mind::of(&mut w.st, tid, Some(i), None, true);
        row(&gk_decision_with(&mut w.st, &self.sc, i, own_goal_x))
    }

    fn zone_centre(&self, w: PyRef<WState>, pid: i64, pressing: f64) -> (V2, bool) {
        let i = ix(&w, pid);
        zone_centre_with(&w.st, &self.sc, i, w.st.team(w.st.players[i].team_id), pressing)
    }

    fn called_centre(&self, w: PyRef<WState>, pid: i64) -> Option<(V2, bool)> {
        let i = ix(&w, pid);
        let team = w.st.team(w.st.players[i].team_id);
        let call = w.st.shape_calls.iter().find(|(t, _)| *t == team.team_id)?;
        Some(called_centre(&w.st, i, team, &call.1))
    }

    fn not_too_deep(&self, w: PyRef<WState>, anchor: V2, team_id: i64) -> V2 {
        not_too_deep(&w.st, &self.sc, anchor, w.st.team(team_id))
    }

    /// _zonal_assignment: ([(defender id, marked id)], [(defender id, centre)]).
    #[pyo3(signature = (w, team_id, carrier_id, exclude, centres=None))]
    fn zonal_assignment(&self, w: PyRef<WState>, team_id: i64, carrier_id: Option<i64>, exclude: Vec<i64>, centres: Option<Vec<(i64, V2)>>)
                        -> (Vec<(i64, i64)>, Vec<(i64, V2)>) {
        let st = &w.st;
        let cm: Option<HashMap<i64, V2>> = centres.map(|c| c.into_iter().collect());
        let carrier = carrier_id.map(|c| &st.players[st.idx(c).unwrap()]);
        let z = zonal_assignment(st, &self.sc, st.team(team_id), carrier, &exclude, cm.as_ref());
        (z.marks.iter().map(|&(d, t)| (d, st.players[t].player_id)).collect(), z.centres)
    }

    fn zone_reach(&self, w: PyRef<WState>, pid: i64, danger: f64) -> f64 {
        let i = ix(&w, pid);
        zone_reach(&w.st, &self.sc, &w.st.players[i], w.st.team(w.st.players[i].team_id), danger)
    }

    fn zone_gap(&self, w: PyRef<WState>, pid: i64, centre: V2, threat_id: i64) -> f64 {
        zone_gap(&w.st.players[ix(&w, pid)], centre, &w.st.players[ix(&w, threat_id)])
    }

    fn zonal_mark(&self, w: PyRef<WState>, pid: i64, carrier_id: Option<i64>, own_goal_x: f64, exclude: Vec<i64>) -> (Option<V2>, f64) {
        let i = ix(&w, pid);
        let st = &w.st;
        let c = carrier_id.map(|c| st.idx(c).unwrap());
        zonal_mark(st, &self.sc, i, st.team(st.players[i].team_id), c.map(|c| &st.players[c]), own_goal_x, &exclude)
    }

    fn zonal_mark_detail(&self, w: PyRef<WState>, pid: i64, carrier_id: Option<i64>, own_goal_x: f64, exclude: Vec<i64>) -> (Option<V2>, f64, Option<i64>) {
        let i = ix(&w, pid);
        let st = &w.st;
        let c = carrier_id.map(|c| st.idx(c).unwrap());
        let (s, k, m) = zonal_mark_detail(st, &self.sc, i, st.team(st.players[i].team_id), c.map(|c| &st.players[c]), own_goal_x, &exclude);
        (s, k, m.map(|m| st.players[m].player_id))
    }

    fn mark_action(&self, w: PyRef<WState>, pid: i64, carrier_id: Option<i64>, own_goal_x: f64, exclude: Vec<i64>) -> Option<ActionRow> {
        let i = ix(&w, pid);
        let st = &w.st;
        let c = carrier_id.map(|c| st.idx(c).unwrap());
        let ex: BTreeSet<i64> = exclude.into_iter().collect();
        mark_action(st, &self.sc, i, st.team(st.players[i].team_id), c.map(|c| &st.players[c]), own_goal_x, &ex).map(|a| row(&a))
    }

    fn first_collect_tick(&self, w: PyRef<WState>, ids: Vec<i64>, horizon: usize) -> f64 {
        let ps: Vec<&Player> = ids.iter().map(|&id| &w.st.players[w.st.idx(id).unwrap()]).collect();
        first_collect_tick(&w.st, &ps, horizon)
    }

    #[allow(clippy::too_many_arguments)]
    fn may_leave_zone(&self, w: PyRef<WState>, pid: i64, carrier_id: Option<i64>, own_goal_x: f64, danger: f64, target: V2, t_arrive: f64,
                      engaged: Vec<i64>) -> bool {
        let i = ix(&w, pid);
        let st = &w.st;
        let c = carrier_id.map(|c| st.idx(c).unwrap());
        may_leave_zone(st, &self.sc, i, st.team(st.players[i].team_id), c.map(|c| &st.players[c]), own_goal_x, danger, target, t_arrive, &engaged)
    }

    fn is_outlet(&self, w: PyRef<WState>, pid: i64) -> bool {
        let i = ix(&w, pid);
        is_outlet(&w.st, i, w.st.team(w.st.players[i].team_id))
    }

    fn we_have_the_ball(&self, w: PyRef<WState>, team_id: i64) -> bool {
        we_have_the_ball(&w.st, w.st.team(team_id))
    }

    fn hold_onside(&self, point: V2, onside_x: f64, direction: i64) -> V2 {
        hold_onside(point, onside_x, direction)
    }

    fn onside_factor(&self, w: PyRef<WState>, point: V2, team_id: i64) -> f64 {
        onside_factor(&w.st, point, w.st.team(team_id))
    }

    fn gk_loose_ball(&self, w: PyRef<WState>, pid: i64, own_goal_x: f64) -> Option<ActionRow> {
        gk_loose_ball(&w.st, &self.sc, ix(&w, pid), own_goal_x).map(|a| row(&a))
    }

    fn ball_path(&self, w: PyRef<WState>, friction: f64, horizon: usize) -> Option<(Vec<V2>, Vec<f64>)> {
        ball_path(&w.st.ball, friction, horizon)
    }

    fn gk_spot(&self, w: PyRef<WState>, ball_pos: V2, own_goal_x: f64, team_id: i64) -> V2 {
        gk_spot(&w.st, &self.sc, ball_pos, own_goal_x, w.st.team(team_id))
    }

    fn predict_goal_crossing_y(&self, w: PyRef<WState>, goal_x: f64) -> Option<f64> {
        predict_goal_crossing_y(&w.st.ball, goal_x)
    }

    fn crossing_height(&self, w: PyRef<WState>, goal_x: f64) -> f64 {
        crossing_height(&w.st.ball, goal_x)
    }

    fn shot_threatens(&self, w: PyRef<WState>, own_goal_x: f64) -> bool {
        shot_threatens(&w.st.ball, own_goal_x)
    }

    fn intercept_action(&self, w: PyRef<WState>, pid: i64) -> Option<ActionRow> {
        intercept_action(&w.st.players[ix(&w, pid)], &w.st.ball).map(|a| row(&a))
    }

    fn ticks_to_reach(&self, w: PyRef<WState>, pid: i64, point: V2) -> f64 {
        ticks_to_reach(&w.st.players[ix(&w, pid)], point)
    }

    fn clamp_to_pitch(&self, point: V2) -> V2 {
        clamp_to_pitch(point)
    }

    fn spacing_radius(&self, w: PyRef<WState>, pid: i64) -> f64 {
        spacing_radius(&w.st, &w.st.players[ix(&w, pid)])
    }

    fn teammate_spacing(&self, w: PyRef<WState>, point: V2, pid: i64, committed: Option<Vec<(i64, V2)>>) -> f64 {
        teammate_spacing(&w.st, point, ix(&w, pid), committed.as_deref())
    }

    fn spread_from_teammates(&self, w: PyRef<WState>, target: V2, pid: i64, committed: Vec<(i64, V2)>) -> V2 {
        spread_from_teammates(&w.st, target, ix(&w, pid), &committed)
    }

    fn ball_is_contested(&self, w: PyRef<WState>, pid: i64) -> bool {
        ball_is_contested(&w.st, &w.st.players[ix(&w, pid)])
    }

    fn eta_to_ball(&self, w: PyRef<WState>, pid: i64) -> f64 {
        eta_to_ball(&w.st, &w.st.players[ix(&w, pid)])
    }

    fn eta(&self, w: PyRef<WState>, pid: i64, point: V2) -> f64 {
        eta(&w.st.players[ix(&w, pid)], point)
    }

    fn etas(&self, w: PyRef<WState>, pid: i64, points: Vec<V2>) -> Vec<f64> {
        etas(&w.st.players[ix(&w, pid)], &points)
    }

    fn just_passed_safely(&self, w: PyRef<WState>, pid: i64) -> bool {
        just_passed_safely(&w.st, &w.st.players[ix(&w, pid)])
    }

    fn ball_progression(&self, w: PyRef<WState>, team_id: i64) -> f64 {
        ball_progression(&w.st.ball, w.st.team(team_id))
    }

    fn breaking_forward(&self, w: PyRef<WState>, team_id: i64) -> f64 {
        breaking_forward(&w.st.ball, w.st.team(team_id))
    }

    fn our_ball_in_flight(&self, w: PyRef<WState>, pid: i64) -> bool {
        our_ball_in_flight(&w.st, &w.st.players[ix(&w, pid)])
    }

    #[pyo3(signature = (w, pid, at=None))]
    fn is_our_best_collector(&self, w: PyRef<WState>, pid: i64, at: Option<V2>) -> bool {
        is_our_best_collector(&w.st, &w.st.players[ix(&w, pid)], at)
    }

    fn can_win_the_ball(&self, w: PyRef<WState>, pid: i64) -> bool {
        can_win_the_ball(&w.st, &w.st.players[ix(&w, pid)])
    }

    fn teammate_is_favourite(&self, w: PyRef<WState>, pid: i64) -> bool {
        teammate_is_favourite(&w.st, &w.st.players[ix(&w, pid)])
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDef>()?;
    Ok(())
}
