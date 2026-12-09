//! decisions/judgement.py: how accurately a player judges his options (the intelligence dial).
//! `NOW["tick"]` (set by on_ball_decision) is the `now` argument of `seen`.

use crate::consts::constants::*;
use crate::num::{crt, py_max, V2};
use pyo3::prelude::*;

/// splitmix64: a well-spread 64-bit number from any integer.
pub fn mix(x: u64) -> u64 {
    let mut x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

/// The kind number of a candidate (`_KINDS.get(kind, 0)`).
pub fn kind_number(kind: &str) -> i64 {
    match kind {
        "pass" => 1,
        "dribble" => 2,
        "shot" => 3,
        "hold" => 4,
        _ => 0,
    }
}

/// _normals(key): two standard normal numbers from an integer key (each `int(k) & MASK`, two's complement for negatives).
pub fn normals(key: &[i64]) -> (f64, f64) {
    let mut h: u64 = 0;
    for &k in key {
        h = mix(h ^ (k as u64));
    }
    let a = mix(h);
    let b = mix(a);
    let two53 = (1u64 << 53) as f64;
    let u1 = ((a >> 11) as f64 + 0.5) / two53;
    let u2 = ((b >> 11) as f64 + 0.5) / two53;
    let r = (-2.0 * crt::log(u1)).sqrt();
    (r * crt::cos(2.0 * std::f64::consts::PI * u2), r * crt::sin(2.0 * std::f64::consts::PI * u2))
}

/// sigmas(intelligence): (sigma_P, sigma_V); (0, 0) at or above INTEL_REFERENCE.
pub fn sigmas(intelligence: f64) -> (f64, f64) {
    let gap = py_max(0.0, INTEL_REFERENCE - intelligence) / INTEL_REFERENCE;
    (INTEL_SIGMA_P_AT_0 * gap, INTEL_SIGMA_V_AT_0 * gap)
}

/// What `seen` reads of a candidate besides p and v (candidates.Candidate's fields).
#[derive(Clone, Debug)]
pub struct Judged<'a> {
    pub p: f64,
    pub v: f64,
    pub kind: &'a str,
    pub recipient_id: Option<i64>,
    pub target: V2,
    pub vz: f64,
    pub is_cross: bool,
}

/// seen(cand, player): (P, V) of `cand` as the player (id `player_id`, `intelligence`) judges them at tick `now`.
pub fn seen(cand: &Judged, player_id: i64, intelligence: f64, now: i64) -> (f64, f64) {
    let (sp, sv) = sigmas(intelligence);
    let (mut p, mut v) = (cand.p, cand.v);
    if sp <= 0.0 && sv <= 0.0 {
        return (p, v);
    }
    let key = [
        player_id,
        kind_number(cand.kind),
        cand.recipient_id.unwrap_or(-1),
        (cand.target[0] / INTEL_CELL_M).floor() as i64,
        (cand.target[1] / INTEL_CELL_M).floor() as i64,
        if cand.vz > 0.0 { 1 } else { 0 },
        if cand.is_cross { 1 } else { 0 },
        now.div_euclid(INTEL_WINDOW_TICKS),
    ];
    let (z1, z2) = normals(&key);
    if 0.0 < p && p < 1.0 {
        let z = crt::log(p / (1.0 - p)) + sp * z1;
        p = if z > -700.0 { 1.0 / (1.0 + crt::exp(-z)) } else { 0.0 };
    }
    v *= crt::exp(sv * z2 - 0.5 * sv * sv);
    (p, v)
}

// ---- the arena's lenses (scratch/personal/night/arena.py and drill/judge_params.py) ------------------------------
//
// The arena wraps `judgement.seen` twice: judge_params' taste wrapper around the dial, and the judgement mind's
// wrapper around that. A player's lens holds what those wrappers read for him (JUDGE[pid], JM[pid]); the league has
// none, so `seen_lens` is then `seen` exactly.

/// judge_params.KINDS, in order.
pub const LENS_KINDS: [&str; 9] =
    ["pass_short", "pass_long", "pass_air", "pass_space", "cross", "dribble_walk", "dribble_run", "dribble_sprint", "shot"];
/// judge_params.SHORT_M
const SHORT_M: f64 = 15.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Lens {
    /// JUDGE[pid][0:18]: the shift of the chance (log-odds) and the worth's scale (log2) per kind
    pub taste: Option<[f64; 18]>,
    /// JM[pid]: (a, b, c, d) per kind, b and c as the arena stores them (1 + the deviation)
    pub jm: Option<[[f64; 9]; 4]>,
}

/// What `kind_of` reads of a candidate besides `Judged`.
#[derive(Clone, Copy, Debug)]
pub struct KindFacts {
    pub pace: Option<&'static str>,
    pub is_clearance: bool,
    pub speed: f64,
    pub is_runway: bool,
}

/// judge_params.kind_of(c, player): the index into LENS_KINDS, or None.
pub fn lens_kind(c: &Judged, f: &KindFacts, player_pos: V2) -> Option<usize> {
    let ix = |k: &str| LENS_KINDS.iter().position(|&x| x == k);
    match c.kind {
        "shot" => ix("shot"),
        "dribble" => match f.pace {
            Some("walk") => ix("dribble_walk"),
            Some("sprint") => ix("dribble_sprint"),
            _ => ix("dribble_run"),
        },
        "pass" => {
            if f.is_clearance || f.speed <= 0.0 {
                return None;
            }
            if c.is_cross {
                return ix("cross");
            }
            if f.is_runway {
                return ix("pass_space");
            }
            if c.vz > 0.0 {
                return ix("pass_air");
            }
            let d = crate::num::py_hypot(c.target[0] - player_pos[0], c.target[1] - player_pos[1]);
            ix(if d < SHORT_M { "pass_short" } else { "pass_long" })
        }
        _ => None,
    }
}

/// `judgement.seen` as the arena wraps it: the dial, then the taste, then the judgement mind (each only for a player
/// who has it).
#[allow(clippy::too_many_arguments)]
pub fn seen_lens(cand: &Judged, f: &KindFacts, player_id: i64, player_pos: V2, intelligence: f64, now: i64,
                 lens: Option<&Lens>) -> (f64, f64) {
    let (p, v) = seen(cand, player_id, intelligence, now);
    LENS_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (p0, v0) = (p, v);
    let out = seen_lens_inner(cand, f, player_pos, lens, p, v);
    if log_open() {
        LENS_LOG.with(|l| {
            if let Some(l) = l.borrow_mut().as_mut() {
                l.push((cand.kind.to_string(), cand.target, p0, v0, out.0, out.1, lens.is_some()));
            }
        });
    }
    out
}

thread_local! {
    /// seen_lens calls while a log is open (lens_log): (kind, target, p in, v in, p out, v out, has a lens)
    static LENS_LOG: std::cell::RefCell<Option<Vec<(String, V2, f64, f64, f64, f64, bool)>>> = const { std::cell::RefCell::new(None) };
}

/// Is a log open (lens_log)? A cheap test before building a record.
#[inline]
pub fn log_open() -> bool {
    LENS_LOG.with(|l| l.borrow().is_some())
}

/// One more record in the open log (on_ball::set_utility: "U:<kind>", target, utility, plain, p seen, v seen).
pub fn log_push(tag: String, target: V2, a: f64, b: f64, c: f64, d: f64) {
    LENS_LOG.with(|l| {
        if let Some(l) = l.borrow_mut().as_mut() {
            l.push((tag, target, a, b, c, d, true));
        }
    });
}

/// lens_log(open): open (True) or close (False) the log of seen_lens calls; returns what was logged since it opened.
#[pyfunction]
fn lens_log(open: bool) -> Vec<(String, V2, f64, f64, f64, f64, bool)> {
    LENS_LOG.with(|l| {
        let mut l = l.borrow_mut();
        let out = l.take().unwrap_or_default();
        if open {
            *l = Some(Vec::new());
        }
        out
    })
}

fn seen_lens_inner(cand: &Judged, f: &KindFacts, player_pos: V2, lens: Option<&Lens>, p: f64, v: f64) -> (f64, f64) {
    let (mut p, mut v) = (p, v);
    let Some(lens) = lens else { return (p, v) };
    LENS_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let k = lens_kind(cand, f, player_pos);
    if let Some(th) = &lens.taste {
        if let Some(i) = k {
            let (a, b) = (th[i], th[9 + i]);
            if a != 0.0 && 0.0 < p && p < 1.0 {
                let z = crt::log(p / (1.0 - p)) + a;
                p = if z > -700.0 { 1.0 / (1.0 + crt::exp(-z)) } else { 0.0 };
            }
            if b != 0.0 {
                v *= crate::num::py_pow(2.0, b);
            }
        }
    }
    if let Some(jm) = &lens.jm {
        if let Some(i) = k {
            let (a, b, c, d) = (jm[0][i], jm[1][i], jm[2][i], jm[3][i]);
            if 0.0 < p && p < 1.0 && (a != 0.0 || b != 1.0) {
                let z = a + b * crt::log(p / (1.0 - p));
                p = if z > -700.0 { 1.0 / (1.0 + crt::exp(-z)) } else { 0.0 };
            }
            if v > 0.0 && (c != 1.0 || d != 0.0) {
                v = crate::num::py_pow(v, c) * crate::num::py_pow(2.0, d);
            }
        }
    }
    (p, v)
}

#[pyfunction]
fn j_mix(x: u64) -> u64 {
    mix(x)
}
#[pyfunction]
fn j_normals(key: Vec<i64>) -> (f64, f64) {
    normals(&key)
}
#[pyfunction]
fn j_sigmas(intelligence: f64) -> (f64, f64) {
    sigmas(intelligence)
}
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn j_seen(p: f64, v: f64, kind: &str, recipient_id: Option<i64>, target: V2, vz: f64, is_cross: bool, player_id: i64,
          intelligence: f64, now: i64) -> (f64, f64) {
    seen(&Judged { p, v, kind, recipient_id, target, vz, is_cross }, player_id, intelligence, now)
}

static LENS_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LENS_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// lens_counts(): (calls of seen_lens, calls with a lens) in this process (a check that the lenses are reached).
#[pyfunction]
fn lens_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (LENS_CALLS.load(Relaxed), LENS_HITS.load(Relaxed))
}

/// Twin of `seen_lens` (parity/debug_arena_tick.py): returns (p, v, kind index or -1).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (p, v, kind, recipient_id, target, vz, is_cross, pace, is_clearance, speed, is_runway, player_id, player_pos,
                    intelligence, now, taste=None, jm=None))]
fn j_seen_lens(p: f64, v: f64, kind: &str, recipient_id: Option<i64>, target: V2, vz: f64, is_cross: bool, pace: Option<String>,
               is_clearance: bool, speed: f64, is_runway: bool, player_id: i64, player_pos: V2, intelligence: f64, now: i64,
               taste: Option<Vec<f64>>, jm: Option<[Vec<f64>; 4]>) -> (f64, f64, i64) {
    let pace: Option<&'static str> = match pace.as_deref() {
        Some("walk") => Some("walk"),
        Some("run") => Some("run"),
        Some("sprint") => Some("sprint"),
        Some(_) => Some("other"),
        None => None,
    };
    let lens = Lens {
        taste: taste.map(|t| std::array::from_fn(|i| t[i])),
        jm: jm.map(|j| std::array::from_fn(|r| std::array::from_fn(|i| j[r][i]))),
    };
    let c = Judged { p, v, kind, recipient_id, target, vz, is_cross };
    let f = KindFacts { pace, is_clearance, speed, is_runway };
    let k = lens_kind(&c, &f, player_pos).map_or(-1, |k| k as i64);
    let (p, v) = seen_lens(&c, &f, player_id, player_pos, intelligence, now, Some(&lens));
    (p, v, k)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(j_seen_lens, m)?)?;
    m.add_function(wrap_pyfunction!(lens_counts, m)?)?;
    m.add_function(wrap_pyfunction!(lens_log, m)?)?;
    m.add_function(wrap_pyfunction!(j_mix, m)?)?;
    m.add_function(wrap_pyfunction!(j_normals, m)?)?;
    m.add_function(wrap_pyfunction!(j_sigmas, m)?)?;
    m.add_function(wrap_pyfunction!(j_seen, m)?)?;
    Ok(())
}
