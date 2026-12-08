//! decisions/mind.py: a side's or a player's mind -- genes that scale the engine's constants, plain or split by
//! place and moment.  Bit for bit as Python (math.log2, 2.0 ** x, Python's sum and round).

use crate::mind_spec::{self as S, Kind};
use crate::num::{crt, py_max, py_min, py_pow, py_round, py_sum, V2};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub const LONG_AGO: i64 = -1_000_000;

/// The effective values of one mind (one per constant, mind_spec::CONSTANTS order) and its genes.
#[derive(Clone, Debug, PartialEq)]
pub struct Mind {
    pub genes: [f64; S::N_GENES],
    pub vals: [f64; S::N_CONSTANTS],
}

/// mind.GENE_MIN / GENE_MAX: module values in Python that the arena widens for the whole process (1/8 .. 8 for its
/// wide minds); the same here, set with `set_gene_range` (decide.rs: fb_engine.set_gene_range) before any mind is
/// made. Default S::GENE_MIN .. S::GENE_MAX (0.5 .. 2).
static GENE_LO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x3FE0_0000_0000_0000); // 0.5
static GENE_HI: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x4000_0000_0000_0000); // 2.0

pub fn gene_range() -> (f64, f64) {
    use std::sync::atomic::Ordering::Relaxed;
    (f64::from_bits(GENE_LO.load(Relaxed)), f64::from_bits(GENE_HI.load(Relaxed)))
}

pub fn set_gene_range(lo: f64, hi: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    GENE_LO.store(lo.to_bits(), Relaxed);
    GENE_HI.store(hi.to_bits(), Relaxed);
}

#[inline]
fn clip(v: f64) -> f64 {
    let (lo, hi) = gene_range();
    debug_assert!(S::GENE_MIN == 0.5 && S::GENE_MAX == 2.0);
    py_min(hi, py_max(lo, v))
}

fn value(constant: usize, kind: Kind, low: Option<f64>, high: Option<f64>, gene: f64, span: f64) -> f64 {
    let b = S::BASE[constant];
    if gene == 1.0 {
        return b;
    }
    let mut v = match kind {
        Kind::Shift => b + crt::log2(gene) * span,
        Kind::Excess => 1.0 + (b - 1.0) * gene,
        _ => b * gene,
    };
    if let Some(lo) = low {
        v = py_max(lo, v);
    }
    if let Some(hi) = high {
        v = py_min(hi, v);
    }
    if kind == Kind::Int {
        py_round(v)
    } else {
        v
    }
}

impl Mind {
    /// Mind(genes): every gene clipped to GENE_MIN..GENE_MAX, 1.0 where not given or held at the truth.
    pub fn new(genes: &[f64; S::N_GENES]) -> Self {
        let mut g = [1.0; S::N_GENES];
        for i in 0..S::N_GENES {
            // mind.TRUTH: the genes held at the engine's value (beliefs about physics and dice, the reaction)
            g[i] = if S::TRUTH[i] { 1.0 } else { clip(genes[i]) };
        }
        let mut vals = S::BASE;
        for (i, &gene) in g.iter().enumerate() {
            for &(c, kind, low, high, span) in S::parts(i) {
                vals[c] = value(c, kind, low, high, gene, span);
            }
        }
        Mind { genes: g, vals }
    }
    pub fn engine() -> Self {
        Mind::new(&[1.0; S::N_GENES])
    }
    #[inline]
    pub fn get(&self, constant: usize) -> f64 {
        self.vals[constant]
    }
}

/// A mind whose genes differ by place and moment (mind.MindSet).
#[derive(Debug)]
pub struct MindSet {
    /// (parameter name, multiplier) as given, already clipped and without the neutral ones, in dict order
    pub params: Vec<(String, f64)>,
    base: [f64; S::N_GENES],
    slot: [[f64; 6]; S::N_GENES],
    moment: [(u8, f64); S::N_GENES],
    made: Mutex<HashMap<(i64, i64), Arc<Mind>>>,
}

impl Clone for MindSet {
    fn clone(&self) -> Self {
        MindSet { params: self.params.clone(), base: self.base, slot: self.slot, moment: self.moment,
                  made: Mutex::new(self.made.lock().unwrap().clone()) }
    }
}

impl MindSet {
    pub fn new(params: &[(String, f64)]) -> Result<Self, String> {
        let mut kept: Vec<(String, f64)> = Vec::new();
        for (p, v) in params {
            if (v - 1.0).abs() > 1e-12 {
                kept.push((p.clone(), clip(*v)));
            }
        }
        let get = |name: &str| kept.iter().find(|(p, _)| p == name).map(|(_, v)| *v).unwrap_or(1.0);
        for (p, _) in &kept {
            let (g, rest) = p.split_once(':').map(|(a, b)| (a, Some(b))).unwrap_or((p.as_str(), None));
            let gi = S::GENE_NAMES.iter().position(|n| *n == g).ok_or_else(|| format!("unknown mind parameter {p}"))?;
            if let Some(r) = rest {
                let ok = S::SLOTS.contains(&r) || (r == "won" && S::MOMENT_OF[gi] == 1) || (r == "lost" && S::MOMENT_OF[gi] == 2);
                if !ok {
                    return Err(format!("unknown mind parameter {p}"));
                }
            }
        }
        let mut base = [0.0; S::N_GENES];
        let mut slot = [[0.0; 6]; S::N_GENES];
        let mut moment = [(0u8, 0.0); S::N_GENES];
        for (k, g) in S::GENE_NAMES.iter().enumerate() {
            base[k] = crt::log2(get(g));
            for (si, s) in S::SLOTS.iter().enumerate() {
                slot[k][si] = crt::log2(get(&format!("{g}:{s}")));
            }
            let mk = S::MOMENT_OF[k];
            if mk != 0 {
                let name = if mk == 1 { "won" } else { "lost" };
                moment[k] = (mk, crt::log2(get(&format!("{g}:{name}"))));
            }
        }
        Ok(MindSet { params: kept, base, slot, moment, made: Mutex::new(HashMap::new()) })
    }

    /// variant(place, moment): place = place_class(); moment +1..STEPS just won, -1..-STEPS just lost, 0 settled.
    pub fn variant(&self, place: i64, moment: i64) -> Arc<Mind> {
        let key = (place, moment);
        if let Some(m) = self.made.lock().unwrap().get(&key) {
            return m.clone();
        }
        let steps = S::STEPS;
        let (ix, iy) = (place.div_euclid(steps + 1), place.rem_euclid(steps + 1));
        let a = ix.min(steps) as f64 / steps as f64;
        let b = (ix - steps).max(0) as f64 / steps as f64;
        let wx = [1.0 - a, a - b, b];
        let wy = [1.0 - iy as f64 / steps as f64, iy as f64 / steps as f64];
        let mut w = [0.0; 6];
        for t in 0..3 {
            for l in 0..2 {
                w[t * 2 + l] = wx[t] * wy[l];
            }
        }
        let (kind, share) = if moment > 0 { (1u8, moment as f64 / steps as f64) } else { (2u8, (-moment) as f64 / steps as f64) };
        let mut genes = [1.0; S::N_GENES];
        let mut terms = [0.0; 6];
        for k in 0..S::N_GENES {
            for i in 0..6 {
                terms[i] = w[i] * self.slot[k][i];
            }
            let mut x = self.base[k] + py_sum(&terms);
            let (mk, mv) = self.moment[k];
            if mk == kind {
                x += share * mv;
            }
            genes[k] = py_pow(2.0, x);
        }
        let m = Arc::new(Mind::new(&genes));
        self.made.lock().unwrap().insert(key, m.clone());
        m
    }
}

#[derive(Debug, Clone)]
pub enum MindKind {
    Plain(Arc<Mind>),
    Set(MindSet),
}

/// _ramp: 0 well before a border, STEPS well past it.
fn ramp(d: f64) -> i64 {
    let t = (d + S::SLOT_BLEND) / (2.0 * S::SLOT_BLEND);
    if t <= 0.0 {
        0
    } else if t >= 1.0 {
        S::STEPS
    } else {
        (t * S::STEPS as f64 + 0.5).trunc() as i64
    }
}

/// place_class(pos, direction).
pub fn place_class(pos: V2, direction: i64, pitch_length: f64, pitch_width: f64) -> i64 {
    let x = if direction == 1 { pos[0] } else { pitch_length - pos[0] };
    let y = py_min(pos[1], pitch_width - pos[1]);
    (ramp(x - S::THIRD) + ramp(x - 2.0 * S::THIRD)) * (S::STEPS + 1) + ramp(y - S::FLANK)
}

/// moment_of(team) at tick `now`.
pub fn moment_of(in_possession: bool, won_tick: i64, lost_tick: i64, now: i64) -> i64 {
    let (since, sign) = if in_possession { (now - won_tick, 1) } else { (now - lost_tick, -1) };
    if since >= S::MOMENT_TICKS || since < 0 {
        return 0;
    }
    if since <= S::MOMENT_TICKS - S::MOMENT_FADE {
        return sign * S::STEPS;
    }
    sign * 1i64.max((((S::MOMENT_TICKS - since) * S::STEPS) as f64 / S::MOMENT_FADE as f64 + 0.5).trunc() as i64)
}

/// mind.of(team, player) / mind.enter(...): the Mind a player (or, with `player` None, his side) decides with.
/// A split mind's variant is cached per tick on the holder (the player when given, else the team), as mind._here:
/// a later call in the same tick gets the cached variant even if he has moved; `fresh` (enter()) works it out again.
/// `ball` is where the ball was at the start of the tick (mind.BALL), used for the side's own decisions.
pub fn of(st: &mut crate::models::GameState, team_id: i64, player: Option<usize>, ball: Option<V2>, fresh: bool) -> Arc<Mind> {
    use crate::consts::constants::{PITCH_LENGTH, PITCH_WIDTH};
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
    let (direction, in_pos, won, lost) = {
        let t = if home { &st.home } else { &st.away };
        (t.direction, t.in_possession, t.won_tick, t.lost_tick)
    };
    let (at, key) = match player {
        Some(i) => (st.players[i].mind_at, st.players[i].mind_key),
        None => {
            let t = if home { &st.home } else { &st.away };
            (t.mind_at, t.mind_key)
        }
    };
    if !fresh && at == now {
        if let Some(k) = key {
            return set.variant(k.0, k.1);
        }
    }
    let pos = match player {
        Some(i) => st.players[i].pos,
        None => ball.or(st.mind_ball).unwrap_or([PITCH_LENGTH / 2.0, PITCH_WIDTH / 2.0]),
    };
    let k = (place_class(pos, direction, PITCH_LENGTH, PITCH_WIDTH), moment_of(in_pos, won, lost, now));
    match player {
        Some(i) => {
            st.players[i].mind_at = now;
            st.players[i].mind_key = Some(k);
        }
        None => {
            let t = if home { &mut st.home } else { &mut st.away };
            t.mind_at = now;
            t.mind_key = Some(k);
        }
    }
    set.variant(k.0, k.1)
}

/// The engine's own mind (every gene 1.0).
pub static ENGINE: std::sync::LazyLock<Arc<Mind>> = std::sync::LazyLock::new(|| Arc::new(Mind::engine()));

/// The index of a mind constant by name (mind_spec::CONSTANTS), for readable call sites: `m.get(c("GK_HOLD_TICKS"))`.
pub fn c(name: &str) -> usize {
    S::CONSTANTS.iter().position(|n| *n == name).unwrap_or_else(|| panic!("not a mind constant: {name}"))
}
