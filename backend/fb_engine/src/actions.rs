//! The players' actions: decisions/on_ball.py OnBallAction and decisions/off_ball.py OffBallAction, field for
//! field, and their canonical form (parity/record.py action_desc).

use crate::num::V2;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnKind {
    Shot,
    Pass,
    Dribble,
    Hold,
    Control,
}

impl OnKind {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "shot" => OnKind::Shot,
            "pass" => OnKind::Pass,
            "dribble" => OnKind::Dribble,
            "hold" => OnKind::Hold,
            "control" => OnKind::Control,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            OnKind::Shot => "shot",
            OnKind::Pass => "pass",
            OnKind::Dribble => "dribble",
            OnKind::Hold => "hold",
            OnKind::Control => "control",
        }
    }
}

/// OnBallAction.aim: (kind, recipient, target, lofted, cross).
#[derive(Clone, Debug, PartialEq)]
pub struct Aim {
    pub kind: String,
    pub recipient: Option<i64>,
    pub target: Option<V2>,
    pub lofted: bool,
    pub cross: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OnBallAction {
    pub action_type: OnKind,
    pub velocity: V2,
    pub runway_signal_target: Option<V2>,
    pub signal_recipient_id: Option<i64>,
    pub signal_runners: Vec<i64>,
    pub r#move: Option<V2>,
    pub receiver_id: Option<i64>,
    pub touch: Option<f64>,
    pub touch_p: Option<f64>,
    pub vz: f64,
    pub curl: f64,
    pub pass_point: Option<V2>,
    pub is_cross: bool,
    pub face: Option<V2>,
    pub aim: Option<Aim>,
    pub commit: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OffBallAction {
    pub target_pos: V2,
    pub sprint: bool,
    pub pace: Option<f64>,
    pub through: bool,
    pub dive: bool,
    pub press_velocity: Option<V2>,
    pub marking_id: Option<i64>,
    pub sprint_share: Option<f64>,
}

impl OffBallAction {
    pub fn to(target_pos: V2, sprint: bool) -> Self {
        OffBallAction { target_pos, sprint, pace: None, through: false, dive: false, press_velocity: None, marking_id: None,
                        sprint_share: None }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    On(OnBallAction),
    Off(OffBallAction),
}

fn item<'py>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(k)?.ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("action: missing {k}")))
}
fn ov2(d: &Bound<'_, PyDict>, k: &str) -> PyResult<Option<V2>> {
    let v: Option<Vec<f64>> = item(d, k)?.extract()?;
    Ok(v.map(|v| [v[0], v[1]]))
}
fn v2(d: &Bound<'_, PyDict>, k: &str) -> PyResult<V2> {
    Ok(ov2(d, k)?.expect("vector"))
}

/// One action from its canonical form.
pub fn load(d: &Bound<'_, PyDict>) -> PyResult<Action> {
    let on: bool = item(d, "on")?.extract()?;
    if on {
        let t: String = item(d, "action_type")?.extract()?;
        let aim = match item(d, "aim")? {
            x if x.is_none() => None,
            x => {
                let a = x.cast_into::<PyDict>()?;
                Some(Aim { kind: item(&a, "kind")?.extract()?, recipient: item(&a, "recipient")?.extract()?,
                           target: ov2(&a, "target")?, lofted: item(&a, "lofted")?.extract()?,
                           cross: item(&a, "cross")?.extract()? })
            }
        };
        return Ok(Action::On(OnBallAction {
            action_type: OnKind::parse(&t).ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("kind {t}")))?,
            velocity: v2(d, "velocity")?, runway_signal_target: ov2(d, "runway_signal_target")?,
            signal_recipient_id: item(d, "signal_recipient_id")?.extract()?,
            signal_runners: item(d, "signal_runners")?.extract()?, r#move: ov2(d, "move")?,
            receiver_id: item(d, "receiver_id")?.extract()?, touch: item(d, "touch")?.extract()?,
            touch_p: item(d, "touch_p")?.extract()?, vz: item(d, "vz")?.extract()?, curl: item(d, "curl")?.extract()?,
            pass_point: ov2(d, "pass_point")?, is_cross: item(d, "is_cross")?.extract()?, face: ov2(d, "face")?, aim,
            commit: item(d, "commit")?.extract()?,
        }));
    }
    Ok(Action::Off(OffBallAction {
        target_pos: v2(d, "target_pos")?, sprint: item(d, "sprint")?.extract()?, pace: item(d, "pace")?.extract()?,
        through: item(d, "through")?.extract()?, dive: item(d, "dive")?.extract()?,
        press_velocity: ov2(d, "press_velocity")?, marking_id: item(d, "marking_id")?.extract()?,
        sprint_share: item(d, "sprint_share")?.extract()?,
    }))
}

/// The canonical form of an action (parity/record.py action_desc).
pub fn dump<'py>(py: Python<'py>, a: &Action) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let v2 = |v: &Option<V2>| v.map(|v| v.to_vec());
    match a {
        Action::On(a) => {
            d.set_item("on", true)?;
            d.set_item("action_type", a.action_type.name())?;
            d.set_item("velocity", a.velocity.to_vec())?;
            d.set_item("runway_signal_target", v2(&a.runway_signal_target))?;
            d.set_item("signal_recipient_id", a.signal_recipient_id)?;
            d.set_item("signal_runners", a.signal_runners.clone())?;
            d.set_item("move", v2(&a.r#move))?;
            d.set_item("receiver_id", a.receiver_id)?;
            d.set_item("touch", a.touch)?;
            d.set_item("touch_p", a.touch_p)?;
            d.set_item("vz", a.vz)?;
            d.set_item("curl", a.curl)?;
            d.set_item("pass_point", v2(&a.pass_point))?;
            d.set_item("is_cross", a.is_cross)?;
            d.set_item("face", v2(&a.face))?;
            match &a.aim {
                None => d.set_item("aim", py.None())?,
                Some(x) => {
                    let ad = PyDict::new(py);
                    ad.set_item("kind", &x.kind)?;
                    ad.set_item("recipient", x.recipient)?;
                    ad.set_item("target", v2(&x.target))?;
                    ad.set_item("lofted", x.lofted)?;
                    ad.set_item("cross", x.cross)?;
                    d.set_item("aim", ad)?
                }
            }
            d.set_item("commit", a.commit)?;
        }
        Action::Off(a) => {
            d.set_item("on", false)?;
            d.set_item("target_pos", a.target_pos.to_vec())?;
            d.set_item("sprint", a.sprint)?;
            d.set_item("pace", a.pace)?;
            d.set_item("through", a.through)?;
            d.set_item("dive", a.dive)?;
            d.set_item("press_velocity", v2(&a.press_velocity))?;
            d.set_item("marking_id", a.marking_id)?;
            d.set_item("sprint_share", a.sprint_share)?;
        }
    }
    Ok(d)
}
