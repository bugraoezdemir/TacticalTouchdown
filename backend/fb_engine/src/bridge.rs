//! The match state between Python and Rust (WP11 phase 0): `load` takes the canonical form made by
//! parity/state_io.py:export, `dump` gives the same form back.  A round trip must give back exactly what came in.

use crate::mind::{Mind, MindKind, MindSet};
use crate::mind_spec as S;
use crate::models::*;
use crate::num::V2;
use crate::rng::Generator;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::BTreeMap;
use std::sync::Arc;

type R<T> = PyResult<T>;

fn item<'py>(d: &Bound<'py, PyDict>, k: &str) -> R<Bound<'py, PyAny>> {
    d.get_item(k)?.ok_or_else(|| PyValueError::new_err(format!("state: missing field {k}")))
}
fn f(d: &Bound<'_, PyDict>, k: &str) -> R<f64> {
    item(d, k)?.extract()
}
fn i(d: &Bound<'_, PyDict>, k: &str) -> R<i64> {
    item(d, k)?.extract()
}
fn b(d: &Bound<'_, PyDict>, k: &str) -> R<bool> {
    item(d, k)?.extract()
}
fn s(d: &Bound<'_, PyDict>, k: &str) -> R<String> {
    item(d, k)?.extract()
}
fn oi(d: &Bound<'_, PyDict>, k: &str) -> R<Option<i64>> {
    item(d, k)?.extract()
}
fn of(d: &Bound<'_, PyDict>, k: &str) -> R<Option<f64>> {
    item(d, k)?.extract()
}
fn os(d: &Bound<'_, PyDict>, k: &str) -> R<Option<String>> {
    item(d, k)?.extract()
}
fn v2(d: &Bound<'_, PyDict>, k: &str) -> R<V2> {
    let v: Vec<f64> = item(d, k)?.extract()?;
    Ok([v[0], v[1]])
}
fn ov2(d: &Bound<'_, PyDict>, k: &str) -> R<Option<V2>> {
    let v: Option<Vec<f64>> = item(d, k)?.extract()?;
    Ok(v.map(|v| [v[0], v[1]]))
}
fn sub<'py>(d: &Bound<'py, PyDict>, k: &str) -> R<Option<Bound<'py, PyDict>>> {
    let x = item(d, k)?;
    if x.is_none() {
        Ok(None)
    } else {
        Ok(Some(x.cast_into::<PyDict>()?))
    }
}


/// A list of small lists (the canonical form's tuples), each read by `f` from its items.
fn rows<'py, T>(x: Bound<'py, PyAny>, f: impl Fn(&[Bound<'py, PyAny>]) -> R<T>) -> R<Vec<T>> {
    let outer: Vec<Bound<'py, PyAny>> = x.extract()?;
    outer.iter().map(|e| { let inner: Vec<Bound<'py, PyAny>> = e.extract()?; f(&inner) }).collect()
}
fn pair_ii(x: Bound<'_, PyAny>) -> R<Vec<(i64, i64)>> {
    rows(x, |r| Ok((r[0].extract()?, r[1].extract()?)))
}
fn trip_iff(x: Bound<'_, PyAny>) -> R<Vec<(i64, f64, f64)>> {
    rows(x, |r| Ok((r[0].extract()?, r[1].extract()?, r[2].extract()?)))
}

fn load_mind(x: Option<Bound<'_, PyDict>>) -> R<Option<Arc<MindKind>>> {
    let Some(d) = x else { return Ok(None) };
    if let Some(g) = d.get_item("genes")? {
        let v: Vec<f64> = g.extract()?;
        if v.len() != S::N_GENES {
            return Err(PyValueError::new_err("mind: wrong number of genes"));
        }
        let mut a = [1.0; S::N_GENES];
        a.copy_from_slice(&v);
        return Ok(Some(Arc::new(MindKind::Plain(Arc::new(Mind::new(&a))))));
    }
    let p: Vec<(String, f64)> = rows(item(&d, "params")?, |r| Ok((r[0].extract()?, r[1].extract()?)))?;
    Ok(Some(Arc::new(MindKind::Set(MindSet::new(&p).map_err(PyValueError::new_err)?))))
}

fn dump_mind<'py>(py: Python<'py>, m: &Option<Arc<MindKind>>) -> R<Bound<'py, PyAny>> {
    let Some(m) = m else { return Ok(py.None().into_bound(py)) };
    let d = PyDict::new(py);
    match &**m {
        MindKind::Plain(mind) => d.set_item("genes", mind.genes.to_vec())?,
        MindKind::Set(set) => {
            // the canonical form holds [name, value] lists
            let l2 = PyList::empty(py);
            for (k, v) in &set.params {
                l2.append(PyList::new(py, [k.clone().into_pyobject(py)?.into_any(), v.into_pyobject(py)?.into_any()])?)?;
            }
            d.set_item("params", l2)?
        }
    }
    Ok(d.into_any())
}

fn load_call(x: Option<Bound<'_, PyDict>>) -> R<Option<AttackCall>> {
    let Some(d) = x else { return Ok(None) };
    Ok(Some(AttackCall {
        sender_id: i(&d, "sender_id")?, team_id: i(&d, "team_id")?, emitted_tick: i(&d, "emitted_tick")?,
        spot: ov2(&d, "spot")?, ahead: of(&d, "ahead")?, arrived_tick: oi(&d, "arrived_tick")?,
        best_gap: f(&d, "best_gap")?, best_tick: i(&d, "best_tick")?, via: ov2(&d, "via")?, behind: ov2(&d, "behind")?,
    }))
}

fn load_shape(x: Option<Bound<'_, PyDict>>) -> R<Option<ShapeCall>> {
    let Some(d) = x else { return Ok(None) };
    Ok(Some(ShapeCall {
        caller_id: i(&d, "caller_id")?, made_tick: i(&d, "made_tick")?, heard_tick: i(&d, "heard_tick")?,
        ball: v2(&d, "ball")?, line: f(&d, "line")?, back: f(&d, "back")?, length: f(&d, "length")?,
        across: f(&d, "across")?, width: f(&d, "width")?, centre_y: f(&d, "centre_y")?,
        outlet_id: oi(&d, "outlet_id")?, previous: load_shape(sub(&d, "previous")?)?.map(Box::new),
        narrow: f(&d, "narrow")?,
    }))
}

fn load_player(d: &Bound<'_, PyDict>) -> R<Player> {
    let ta = match sub(d, "turn_aim")? {
        None => None,
        Some(t) => Some(TurnAim { kind: s(&t, "kind")?, recipient: oi(&t, "recipient")?, target: ov2(&t, "target")?,
                                  lofted: b(&t, "lofted")?, cross: b(&t, "cross")?, tick: i(&t, "tick")? }),
    };
    let dh = match sub(d, "dribble_heading")? {
        None => None,
        Some(t) => Some((v2(&t, "unit")?, i(&t, "tick")?)),
    };
    let rs = match sub(d, "runway_signal")? {
        None => None,
        Some(t) => Some(RunwaySignal { sender_id: i(&t, "sender_id")?, target_pos: v2(&t, "target_pos")?,
                                       emitted_tick: i(&t, "emitted_tick")? }),
    };
    let bias_v: Vec<Option<f64>> = item(d, "bias")?.extract()?;
    let mut bias = [None; 20];
    bias.copy_from_slice(&bias_v);
    let pos = s(d, "position")?;
    Ok(Player {
        player_id: i(d, "player_id")?, team_id: i(d, "team_id")?, name: s(d, "name")?,
        position: Position::parse(&pos).ok_or_else(|| PyValueError::new_err(format!("position {pos}")))?,
        tactical: s(d, "tactical")?, pos: v2(d, "pos")?, velocity: v2(d, "velocity")?, speed: f(d, "speed")?,
        strength: f(d, "strength")?, intelligence: f(d, "intelligence")?, passing: f(d, "passing")?,
        goalkeeping: f(d, "goalkeeping")?, assigned_pos: v2(d, "assigned_pos")?,
        marking_target_id: oi(d, "marking_target_id")?, has_ball: b(d, "has_ball")?, runway_signal: rs,
        attack_call: load_call(sub(d, "attack_call")?)?, join_cooldown_until: i(d, "join_cooldown_until")?,
        shooting: f(d, "shooting")?, dribbling: f(d, "dribbling")?,
        last_off_ball_target: ov2(d, "last_off_ball_target")?, meet_target: ov2(d, "meet_target")?,
        coming_to_strike: i(d, "coming_to_strike")?, leapt_at: i(d, "leapt_at")?, leap_y: f(d, "leap_y")?,
        marking_id: oi(d, "marking_id")?, facing: ov2(d, "facing")?, hold_ticks: i(d, "hold_ticks")?, turn_aim: ta,
        dribble_heading: dh, prev_move_target: ov2(d, "prev_move_target")?,
        first_touch_speed: f(d, "first_touch_speed")?, first_touch_velocity: ov2(d, "first_touch_velocity")?,
        first_touch_height: f(d, "first_touch_height")?, push_load: f(d, "push_load")?,
        anticipation: match d.get_item("anticipation")? { Some(x) => x.extract()?, None => 1.0 }, bias,
        mind: load_mind(sub(d, "mind")?)?, mind_at: i(d, "mind_at")?, mind_key: mind_key(d)?,
    })
}

fn mind_key(d: &Bound<'_, PyDict>) -> R<Option<(i64, i64)>> {
    let v: Option<Vec<i64>> = item(d, "mind_key")?.extract()?;
    Ok(v.map(|v| (v[0], v[1])))
}

fn load_team(d: &Bound<'_, PyDict>, ids: &[i64]) -> R<Team> {
    let t = sub(d, "tactics")?.unwrap();
    let v: Vec<f64> = item(&t, "v")?.extract()?;
    let mut va = [0.0; 22];
    va.copy_from_slice(&v);
    let pids: Vec<i64> = item(d, "players")?.extract()?;
    let players = pids
        .iter()
        .map(|p| ids.iter().position(|q| q == p).ok_or_else(|| PyValueError::new_err("team: unknown player")))
        .collect::<R<Vec<usize>>>()?;
    Ok(Team {
        team_id: i(d, "team_id")?, name: s(d, "name")?, players, direction: i(d, "direction")?,
        tactics: TeamTactics { v: va, formation: s(&t, "formation")?, custom_slots: trip_iff(item(&t, "custom_slots")?)?,
                               custom_runs: trip_iff(item(&t, "custom_runs")?)? },
        commit_ticks: i(d, "commit_ticks")?, commit_from_x: f(d, "commit_from_x")?, commit_rest: i(d, "commit_rest")?,
        mind: load_mind(sub(d, "mind")?)?, mind_at: i(d, "mind_at")?, mind_key: mind_key(d)?,
        in_possession: b(d, "in_possession")?, won_tick: i(d, "won_tick")?,
        lost_tick: i(d, "lost_tick")?,
    })
}

fn stats_map(x: Bound<'_, PyAny>) -> R<BTreeMap<String, i64>> {
    x.extract()
}

pub fn load(d: &Bound<'_, PyDict>) -> R<GameState> {
    let bd = sub(d, "ball")?.unwrap();
    let st = s(&bd, "state")?;
    let ball = Ball {
        pos: v2(&bd, "pos")?, velocity: v2(&bd, "velocity")?,
        state: BallState::parse(&st).ok_or_else(|| PyValueError::new_err(format!("ball state {st}")))?,
        owner_id: oi(&bd, "owner_id")?, last_toucher_team_id: oi(&bd, "last_toucher_team_id")?,
        last_passer_id: oi(&bd, "last_passer_id")?, last_pass_tick: i(&bd, "last_pass_tick")?,
        last_dribbler_id: oi(&bd, "last_dribbler_id")?, last_shooter_id: oi(&bd, "last_shooter_id")?,
        offside_suspects: item(&bd, "offside_suspects")?.extract()?,
        intended_receiver_id: oi(&bd, "intended_receiver_id")?, dribble_meet: ov2(&bd, "dribble_meet")?,
        dribble_meet_tick: i(&bd, "dribble_meet_tick")?, no_capture_id: oi(&bd, "no_capture_id")?,
        no_capture_until: i(&bd, "no_capture_until")?, restart_taker_id: oi(&bd, "restart_taker_id")?,
        restart_kind: os(&bd, "restart_kind")?, struck_from: ov2(&bd, "struck_from")?,
        pass_target: ov2(&bd, "pass_target")?, struck_tick: i(&bd, "struck_tick")?,
        struck_error: match bd.get_item("struck_error")? { Some(x) if !x.is_none() => { let v: Vec<f64> = x.extract()?; Some([v[0], v[1]]) } _ => None }, height: f(&bd, "height")?,
        vz: f(&bd, "vz")?, curl: f(&bd, "curl")?, is_cross: b(&bd, "is_cross")?, cross_team_id: oi(&bd, "cross_team_id")?,
        cross_tick: i(&bd, "cross_tick")?, shot_from_cross: b(&bd, "shot_from_cross")?, to_runner: b(&bd, "to_runner")?,
    };
    let pl = item(d, "players")?.cast_into::<PyList>()?;
    let mut players = Vec::with_capacity(pl.len());
    for p in pl.iter() {
        players.push(load_player(&p.cast_into::<PyDict>()?)?);
    }
    let ids: Vec<i64> = players.iter().map(|p| p.player_id).collect();
    let rd = sub(d, "rng")?.unwrap();
    let rng = Generator::from_state(item(&rd, "state")?.extract()?, item(&rd, "inc")?.extract()?, b(&rd, "has_uint32")?,
                                    item(&rd, "uinteger")?.extract()?);
    let stats_d = sub(d, "stats")?.unwrap();
    let pstats = |k: &str| -> R<BTreeMap<i64, PlayerStats>> {
        let v: Vec<(i64, BTreeMap<String, i64>)> = rows(item(&stats_d, k)?, |r| Ok((r[0].extract()?, r[1].extract()?)))?;
        Ok(v.into_iter().map(|(a, m)| (a, PlayerStats { v: m })).collect())
    };
    let mut events = Vec::new();
    for e in item(d, "events")?.cast_into::<PyList>()?.iter() {
        let e = e.cast_into::<PyDict>()?;
        events.push(MatchEvent { kind: s(&e, "kind")?, tick: i(&e, "tick")?, team_id: oi(&e, "team_id")?,
                                 team_name: s(&e, "team_name")?, player_name: os(&e, "player_name")?,
                                 detail: s(&e, "detail")? });
    }
    let shapes = |k: &str| -> R<Vec<(i64, ShapeCall)>> {
        let mut out = Vec::new();
        for r in rows(item(d, k)?, |r| Ok((r[0].extract::<i64>()?, r[1].clone())))? {
            out.push((r.0, load_shape(Some(r.1.cast_into::<PyDict>()?))?.unwrap()));
        }
        Ok(out)
    };
    let pp = match sub(d, "pending_places")? {
        None => None,
        Some(x) => {
            let places: Vec<(i64, Vec<f64>)> = rows(item(&x, "places")?, |r| Ok((r[0].extract()?, r[1].extract()?)))?;
            Some(PendingPlaces { places: places.into_iter().map(|(k, v)| (k, [v[0], v[1]])).collect(), ball: v2(&x, "ball")? })
        }
    };
    let dbm = match sub(d, "dead_ball_motion")? {
        None => None,
        Some(x) => Some(DeadBallMotion { velocity: v2(&x, "velocity")?, height: f(&x, "height")?, vz: f(&x, "vz")? }),
    };
    let rsu = match sub(d, "restart_setup")? {
        None => None,
        Some(x) => Some(RestartSetup { kind: s(&x, "kind")?, team_id: i(&x, "team_id")?, taker_id: i(&x, "taker_id")?,
                                       spot: v2(&x, "spot")?, started_tick: i(&x, "started_tick")?,
                                       goal_x: of(&x, "goal_x")?, ready_tick: oi(&x, "ready_tick")?,
                                       arrived_tick: oi(&x, "arrived_tick")? }),
    };
    let sw = match sub(d, "shot_watch")? {
        None => None,
        Some(x) => {
            let scv: Vec<i64> = item(&x, "score")?.extract()?;
            let sc = (scv[0], scv[1]);
            Some(ShotWatch { shooter_id: i(&x, "shooter_id")?, team_id: i(&x, "team_id")?, tick: i(&x, "tick")?,
                             predicted_on: b(&x, "predicted_on")?, score: sc, deflected: b(&x, "deflected")? })
        }
    };
    let home = load_team(&sub(d, "home")?.unwrap(), &ids)?;
    let away = load_team(&sub(d, "away")?.unwrap(), &ids)?;
    Ok(GameState {
        tick: i(d, "tick")?, ball, players, home, away, match_id: s(d, "match_id")?, half: i(d, "half")?,
        first_kickoff_team_id: oi(d, "first_kickoff_team_id")?, finished: b(d, "finished")?, rng,
        rng_entropy: item(&rd, "entropy")?.extract()?, restart_pause: i(d, "restart_pause")?,
        kickoff_pending: b(d, "kickoff_pending")?, pending_places: pp, pending_places_at: i(d, "pending_places_at")?,
        dead_ball_motion: dbm, gk_hold_ticks: i(d, "gk_hold_ticks")?, restart_setup: rsu,
        possession_team_id: oi(d, "possession_team_id")?, restart_waits: rows(item(d, "restart_waits")?, |r| Ok((r[0].extract()?, r[1].extract()?, r[2].extract()?)))?,
        // absent in states exported before 2026-12-02: the old rules
        rules_restart: match d.get_item("rules_restart")? { Some(x) => x.extract()?, None => false },
        rules_end: match d.get_item("rules_end")? { Some(x) => x.extract()?, None => false },
        half_over: match d.get_item("half_over")? { Some(x) => x.extract()?, None => 0 },
        // absent before 2026-12-03 (evening): the old pass formula
        one_pass: match d.get_item("one_pass")? { Some(x) => x.extract()?, None => false },
        // absent before 2026-12-03 (night): headers and volleys as before
        aerial: match d.get_item("aerial")? { Some(x) => x.extract()?, None => false },
        pass_race: match d.get_item("pass_race")? { Some(x) => x.extract()?, None => false },
        pass_race_old_team: match d.get_item("pass_race_old_team")? { Some(x) => x.extract()?, None => 0 },
        woodwork: match d.get_item("woodwork")? { Some(x) => x.extract()?, None => false },
        // absent before 2026-12-02 (evening): no reaction time
        reaction: match d.get_item("reaction")? { Some(x) => x.extract()?, None => false },
        seen: match d.get_item("seen")? { Some(x) => crate::perception::load_seen(&x)?, None => Vec::new() },
        // absent before 2026-12-03: the first model's delays
        react_player_ticks: match d.get_item("react_player_ticks")? { Some(x) => x.extract()?, None => 15 },
        react_ball_ticks: match d.get_item("react_ball_ticks")? { Some(x) => x.extract()?, None => 8 },
        push_intents: pair_ii(item(d, "push_intents")?)?, training: b(d, "training")?,
        home_score: i(d, "home_score")?, away_score: i(d, "away_score")?,
        stats: MatchStats { home: TeamStats { v: stats_map(item(&stats_d, "home")?)? },
                            away: TeamStats { v: stats_map(item(&stats_d, "away")?)? },
                            home_players: pstats("home_players")?, away_players: pstats("away_players")? },
        events, shape_calls: shapes("shape_calls")?, shape_calls_waiting: shapes("shape_calls_waiting")?,
        shot_watch: sw, tiebreak_rank: { let x = item(d, "tiebreak_rank")?; if x.is_none() { None } else { Some(pair_ii(x)?) } }, ball_prev_pos: ov2(d, "ball_prev_pos")?,
        mind_ball: None,
        lenses: Default::default(),
    })
}

// ---- dump --------------------------------------------------------------------------------------------------------

fn pv2<'py>(py: Python<'py>, v: &Option<V2>) -> R<Bound<'py, PyAny>> {
    Ok(match v {
        None => py.None().into_bound(py),
        Some(v) => PyList::new(py, v.iter())?.into_any(),
    })
}

fn dump_call<'py>(py: Python<'py>, c: &Option<AttackCall>) -> R<Bound<'py, PyAny>> {
    let Some(c) = c else { return Ok(py.None().into_bound(py)) };
    let d = PyDict::new(py);
    d.set_item("sender_id", c.sender_id)?;
    d.set_item("team_id", c.team_id)?;
    d.set_item("emitted_tick", c.emitted_tick)?;
    d.set_item("spot", pv2(py, &c.spot)?)?;
    d.set_item("ahead", c.ahead)?;
    d.set_item("arrived_tick", c.arrived_tick)?;
    d.set_item("best_gap", c.best_gap)?;
    d.set_item("best_tick", c.best_tick)?;
    d.set_item("via", pv2(py, &c.via)?)?;
    d.set_item("behind", pv2(py, &c.behind)?)?;
    Ok(d.into_any())
}

fn dump_shape<'py>(py: Python<'py>, c: &ShapeCall) -> R<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("caller_id", c.caller_id)?;
    d.set_item("made_tick", c.made_tick)?;
    d.set_item("heard_tick", c.heard_tick)?;
    d.set_item("ball", c.ball.to_vec())?;
    d.set_item("line", c.line)?;
    d.set_item("back", c.back)?;
    d.set_item("length", c.length)?;
    d.set_item("across", c.across)?;
    d.set_item("width", c.width)?;
    d.set_item("centre_y", c.centre_y)?;
    d.set_item("outlet_id", c.outlet_id)?;
    match &c.previous {
        None => d.set_item("previous", py.None())?,
        Some(p) => d.set_item("previous", dump_shape(py, p)?)?,
    }
    d.set_item("narrow", c.narrow)?;
    Ok(d)
}

fn dump_player<'py>(py: Python<'py>, p: &Player) -> R<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("player_id", p.player_id)?;
    d.set_item("team_id", p.team_id)?;
    d.set_item("name", &p.name)?;
    d.set_item("position", p.position.name())?;
    d.set_item("tactical", &p.tactical)?;
    d.set_item("pos", p.pos.to_vec())?;
    d.set_item("velocity", p.velocity.to_vec())?;
    d.set_item("speed", p.speed)?;
    d.set_item("strength", p.strength)?;
    d.set_item("intelligence", p.intelligence)?;
    d.set_item("passing", p.passing)?;
    d.set_item("goalkeeping", p.goalkeeping)?;
    d.set_item("assigned_pos", p.assigned_pos.to_vec())?;
    d.set_item("marking_target_id", p.marking_target_id)?;
    d.set_item("has_ball", p.has_ball)?;
    match &p.runway_signal {
        None => d.set_item("runway_signal", py.None())?,
        Some(r) => {
            let x = PyDict::new(py);
            x.set_item("sender_id", r.sender_id)?;
            x.set_item("target_pos", r.target_pos.to_vec())?;
            x.set_item("emitted_tick", r.emitted_tick)?;
            d.set_item("runway_signal", x)?
        }
    }
    d.set_item("attack_call", dump_call(py, &p.attack_call)?)?;
    d.set_item("join_cooldown_until", p.join_cooldown_until)?;
    d.set_item("shooting", p.shooting)?;
    d.set_item("dribbling", p.dribbling)?;
    d.set_item("last_off_ball_target", pv2(py, &p.last_off_ball_target)?)?;
    d.set_item("meet_target", pv2(py, &p.meet_target)?)?;
    d.set_item("coming_to_strike", p.coming_to_strike)?;
    d.set_item("leapt_at", p.leapt_at)?;
    d.set_item("leap_y", p.leap_y)?;
    d.set_item("marking_id", p.marking_id)?;
    d.set_item("facing", pv2(py, &p.facing)?)?;
    d.set_item("hold_ticks", p.hold_ticks)?;
    match &p.turn_aim {
        None => d.set_item("turn_aim", py.None())?,
        Some(t) => {
            let x = PyDict::new(py);
            x.set_item("kind", &t.kind)?;
            x.set_item("recipient", t.recipient)?;
            x.set_item("target", pv2(py, &t.target)?)?;
            x.set_item("lofted", t.lofted)?;
            x.set_item("cross", t.cross)?;
            x.set_item("tick", t.tick)?;
            d.set_item("turn_aim", x)?
        }
    }
    match &p.dribble_heading {
        None => d.set_item("dribble_heading", py.None())?,
        Some((u, t)) => {
            let x = PyDict::new(py);
            x.set_item("unit", u.to_vec())?;
            x.set_item("tick", *t)?;
            d.set_item("dribble_heading", x)?
        }
    }
    d.set_item("prev_move_target", pv2(py, &p.prev_move_target)?)?;
    d.set_item("first_touch_speed", p.first_touch_speed)?;
    d.set_item("first_touch_velocity", pv2(py, &p.first_touch_velocity)?)?;
    d.set_item("first_touch_height", p.first_touch_height)?;
    d.set_item("push_load", p.push_load)?;
    d.set_item("anticipation", p.anticipation)?;
    d.set_item("bias", p.bias.to_vec())?;
    d.set_item("mind", dump_mind(py, &p.mind)?)?;
    d.set_item("mind_at", p.mind_at)?;
    d.set_item("mind_key", p.mind_key.map(|(a, b2)| vec![a, b2]))?;
    Ok(d)
}

fn dump_team<'py>(py: Python<'py>, t: &Team, players: &[Player]) -> R<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("team_id", t.team_id)?;
    d.set_item("name", &t.name)?;
    d.set_item("players", t.players.iter().map(|&k| players[k].player_id).collect::<Vec<_>>())?;
    d.set_item("direction", t.direction)?;
    let tc = PyDict::new(py);
    tc.set_item("v", t.tactics.v.to_vec())?;
    tc.set_item("formation", &t.tactics.formation)?;
    let lists = |v: &Vec<(i64, f64, f64)>| -> R<Bound<'py, PyList>> {
        let l = PyList::empty(py);
        for (a, b2, c) in v {
            l.append(PyList::new(py, [a.into_pyobject(py)?.into_any(), b2.into_pyobject(py)?.into_any(), c.into_pyobject(py)?.into_any()])?)?;
        }
        Ok(l)
    };
    tc.set_item("custom_slots", lists(&t.tactics.custom_slots)?)?;
    tc.set_item("custom_runs", lists(&t.tactics.custom_runs)?)?;
    d.set_item("tactics", tc)?;
    d.set_item("commit_ticks", t.commit_ticks)?;
    d.set_item("commit_from_x", t.commit_from_x)?;
    d.set_item("commit_rest", t.commit_rest)?;
    d.set_item("mind", dump_mind(py, &t.mind)?)?;
    d.set_item("mind_at", t.mind_at)?;
    d.set_item("mind_key", t.mind_key.map(|(a, b2)| vec![a, b2]))?;
    d.set_item("in_possession", t.in_possession)?;
    d.set_item("won_tick", t.won_tick)?;
    d.set_item("lost_tick", t.lost_tick)?;
    Ok(d)
}

fn pairs<'py>(py: Python<'py>, v: &[(i64, i64)]) -> R<Bound<'py, PyList>> {
    let l = PyList::empty(py);
    for (a, b2) in v {
        l.append(PyList::new(py, [*a, *b2])?)?;
    }
    Ok(l)
}

pub fn dump<'py>(py: Python<'py>, g: &GameState) -> R<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("tick", g.tick)?;
    let b2 = &g.ball;
    let bd = PyDict::new(py);
    bd.set_item("pos", b2.pos.to_vec())?;
    bd.set_item("velocity", b2.velocity.to_vec())?;
    bd.set_item("state", b2.state.name())?;
    bd.set_item("owner_id", b2.owner_id)?;
    bd.set_item("last_toucher_team_id", b2.last_toucher_team_id)?;
    bd.set_item("last_passer_id", b2.last_passer_id)?;
    bd.set_item("last_pass_tick", b2.last_pass_tick)?;
    bd.set_item("last_dribbler_id", b2.last_dribbler_id)?;
    bd.set_item("last_shooter_id", b2.last_shooter_id)?;
    bd.set_item("offside_suspects", b2.offside_suspects.clone())?;
    bd.set_item("intended_receiver_id", b2.intended_receiver_id)?;
    bd.set_item("dribble_meet", pv2(py, &b2.dribble_meet)?)?;
    bd.set_item("dribble_meet_tick", b2.dribble_meet_tick)?;
    bd.set_item("no_capture_id", b2.no_capture_id)?;
    bd.set_item("no_capture_until", b2.no_capture_until)?;
    bd.set_item("restart_taker_id", b2.restart_taker_id)?;
    bd.set_item("restart_kind", b2.restart_kind.clone())?;
    bd.set_item("struck_from", pv2(py, &b2.struck_from)?)?;
    bd.set_item("pass_target", pv2(py, &b2.pass_target)?)?;
    bd.set_item("struck_tick", b2.struck_tick)?;
    bd.set_item("struck_error", pv2(py, &b2.struck_error)?)?;
    bd.set_item("height", b2.height)?;
    bd.set_item("vz", b2.vz)?;
    bd.set_item("curl", b2.curl)?;
    bd.set_item("is_cross", b2.is_cross)?;
    bd.set_item("cross_team_id", b2.cross_team_id)?;
    bd.set_item("cross_tick", b2.cross_tick)?;
    bd.set_item("shot_from_cross", b2.shot_from_cross)?;
    bd.set_item("to_runner", b2.to_runner)?;
    d.set_item("ball", bd)?;
    let pl = PyList::empty(py);
    for p in &g.players {
        pl.append(dump_player(py, p)?)?;
    }
    d.set_item("players", pl)?;
    d.set_item("home", dump_team(py, &g.home, &g.players)?)?;
    d.set_item("away", dump_team(py, &g.away, &g.players)?)?;
    d.set_item("match_id", &g.match_id)?;
    d.set_item("half", g.half)?;
    d.set_item("first_kickoff_team_id", g.first_kickoff_team_id)?;
    d.set_item("finished", g.finished)?;
    let (st, inc, has, uint) = g.rng.get_state();
    let rd = PyDict::new(py);
    rd.set_item("state", st)?;
    rd.set_item("inc", inc)?;
    rd.set_item("has_uint32", has)?;
    rd.set_item("uinteger", uint)?;
    rd.set_item("entropy", g.rng_entropy.clone())?;
    d.set_item("rng", rd)?;
    d.set_item("restart_pause", g.restart_pause)?;
    d.set_item("kickoff_pending", g.kickoff_pending)?;
    match &g.pending_places {
        None => d.set_item("pending_places", py.None())?,
        Some(pp) => {
            let x = PyDict::new(py);
            let l = PyList::empty(py);
            for (k, v) in &pp.places {
                l.append(PyList::new(py, [k.into_pyobject(py)?.into_any(), PyList::new(py, v.iter())?.into_any()])?)?;
            }
            x.set_item("places", l)?;
            x.set_item("ball", pp.ball.to_vec())?;
            d.set_item("pending_places", x)?
        }
    }
    d.set_item("pending_places_at", g.pending_places_at)?;
    match &g.dead_ball_motion {
        None => d.set_item("dead_ball_motion", py.None())?,
        Some(m) => {
            let x = PyDict::new(py);
            x.set_item("velocity", m.velocity.to_vec())?;
            x.set_item("height", m.height)?;
            x.set_item("vz", m.vz)?;
            d.set_item("dead_ball_motion", x)?
        }
    }
    d.set_item("gk_hold_ticks", g.gk_hold_ticks)?;
    match &g.restart_setup {
        None => d.set_item("restart_setup", py.None())?,
        Some(r) => {
            let x = PyDict::new(py);
            x.set_item("kind", &r.kind)?;
            x.set_item("team_id", r.team_id)?;
            x.set_item("taker_id", r.taker_id)?;
            x.set_item("spot", r.spot.to_vec())?;
            x.set_item("started_tick", r.started_tick)?;
            x.set_item("goal_x", r.goal_x)?;
            x.set_item("ready_tick", r.ready_tick)?;
            x.set_item("arrived_tick", r.arrived_tick)?;
            d.set_item("restart_setup", x)?
        }
    }
    d.set_item("possession_team_id", g.possession_team_id)?;
    let rw = PyList::empty(py);
    for (k, t, fo) in &g.restart_waits {
        rw.append(PyList::new(py, [k.into_pyobject(py)?.into_any(), t.into_pyobject(py)?.into_any(),
                                   fo.into_pyobject(py)?.to_owned().into_any()])?)?;
    }
    d.set_item("restart_waits", rw)?;
    d.set_item("rules_restart", g.rules_restart)?;
    d.set_item("rules_end", g.rules_end)?;
    d.set_item("half_over", g.half_over)?;
    d.set_item("one_pass", g.one_pass)?;
    d.set_item("aerial", g.aerial)?;
    d.set_item("pass_race", g.pass_race)?;
    d.set_item("pass_race_old_team", g.pass_race_old_team)?;
    d.set_item("woodwork", g.woodwork)?;
    d.set_item("reaction", g.reaction)?;
    d.set_item("react_player_ticks", g.react_player_ticks)?;
    d.set_item("react_ball_ticks", g.react_ball_ticks)?;
    d.set_item("seen", crate::perception::dump_seen(py, &g.seen)?)?;
    d.set_item("push_intents", pairs(py, &g.push_intents)?)?;
    d.set_item("training", g.training)?;
    d.set_item("home_score", g.home_score)?;
    d.set_item("away_score", g.away_score)?;
    let sd = PyDict::new(py);
    sd.set_item("home", g.stats.home.v.clone())?;
    sd.set_item("away", g.stats.away.v.clone())?;
    let ps = |m: &BTreeMap<i64, PlayerStats>| -> R<Bound<'py, PyList>> {
        let l = PyList::empty(py);
        for (k, v) in m {
            l.append(PyList::new(py, [k.into_pyobject(py)?.into_any(), v.v.clone().into_pyobject(py)?.into_any()])?)?;
        }
        Ok(l)
    };
    sd.set_item("home_players", ps(&g.stats.home_players)?)?;
    sd.set_item("away_players", ps(&g.stats.away_players)?)?;
    d.set_item("stats", sd)?;
    let ev = PyList::empty(py);
    for e in &g.events {
        let x = PyDict::new(py);
        x.set_item("kind", &e.kind)?;
        x.set_item("tick", e.tick)?;
        x.set_item("team_id", e.team_id)?;
        x.set_item("team_name", &e.team_name)?;
        x.set_item("player_name", e.player_name.clone())?;
        x.set_item("detail", &e.detail)?;
        ev.append(x)?;
    }
    d.set_item("events", ev)?;
    let shapes = |v: &Vec<(i64, ShapeCall)>| -> R<Bound<'py, PyList>> {
        let l = PyList::empty(py);
        for (k, c) in v {
            l.append(PyList::new(py, [k.into_pyobject(py)?.into_any(), dump_shape(py, c)?.into_any()])?)?;
        }
        Ok(l)
    };
    d.set_item("shape_calls", shapes(&g.shape_calls)?)?;
    d.set_item("shape_calls_waiting", shapes(&g.shape_calls_waiting)?)?;
    match &g.shot_watch {
        None => d.set_item("shot_watch", py.None())?,
        Some(w) => {
            let x = PyDict::new(py);
            x.set_item("shooter_id", w.shooter_id)?;
            x.set_item("team_id", w.team_id)?;
            x.set_item("tick", w.tick)?;
            x.set_item("predicted_on", w.predicted_on)?;
            x.set_item("score", vec![w.score.0, w.score.1])?;
            x.set_item("deflected", w.deflected)?;
            d.set_item("shot_watch", x)?
        }
    }
    match &g.tiebreak_rank {
        None => d.set_item("tiebreak_rank", py.None())?,
        Some(v) => d.set_item("tiebreak_rank", pairs(py, v)?)?,
    }
    d.set_item("ball_prev_pos", pv2(py, &g.ball_prev_pos)?)?;
    Ok(d)
}
