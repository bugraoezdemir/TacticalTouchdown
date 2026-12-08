//! luck.py: where an event's dice come from -- the match's one shared stream (state.rng; league) or a generator
//! keyed by (match, purpose, tick, player, n) (FB_KEYED_RNG=1; arena) -- and FB_LUCK_SCALE's shrinking of them.
//!
//! Python's `_luck.rng(state, purpose, player)` returns a generator; here `Luck::draw` hands out a `Dice` that
//! either borrows the shared stream or owns a fresh keyed generator, with the same scaling rules as `_Scaled`.

use crate::models::GameState;
use crate::rng::Generator;
use std::collections::HashMap;

pub fn purpose_code(purpose: &str) -> u128 {
    match purpose {
        "touch_take" => 1, "shot_lift" => 2, "shot_curl" => 3, "kick_dir" => 4, "loft_range" => 5, "trap" => 6,
        "touch_jump" => 7, "touch_aim_dribble" => 8, "touch_aim" => 9, "miscontrol" => 10, "tiebreak_order" => 11,
        "contest_tie" => 12, "block_angle" => 13, "parry" => 14, "untracked_coin" => 15, "runner_call" => 16,
        "carrier_choice" => 17, "spot_choice" => 18, "def_choice" => 19, "depth_gate" => 20, "capture" => 21,
        _ => panic!("luck: unknown purpose {purpose}"),
    }
}

/// zlib.crc32 (IEEE 802.3, reflected, init and final xor 0xFFFFFFFF).
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// The run's luck settings and the per-tick counters of keyed luck.
#[derive(Clone, Debug)]
pub struct Luck {
    pub keyed: bool,
    pub scale: f64,
    tick: i64,
    count: HashMap<(u128, u128), u128>,
}

impl Luck {
    pub fn new(keyed: bool, scale: f64) -> Self {
        Luck { keyed, scale, tick: i64::MIN, count: HashMap::new() }
    }

    fn base(state: &GameState) -> Vec<u128> {
        let mut b = vec![crc32(state.match_id.as_bytes()) as u128];
        b.extend_from_slice(&state.rng_entropy);
        b
    }

    /// `_luck.rng(state, purpose, player)`: the dice for this event.  `pid` 0 = no player.
    pub fn draw<'a>(&mut self, state: &'a mut GameState, purpose: &str, pid: i64) -> Dice<'a> {
        if !self.keyed {
            return Dice { g: DiceGen::Shared(&mut state.rng), scale: self.scale };
        }
        let mut key = Self::base(state);
        let code = purpose_code(purpose);
        let t = state.tick;
        if self.tick != t {
            self.tick = t;
            self.count.clear();
        }
        let pid = pid as u128;
        let n = self.count.entry((code, pid)).or_insert(0);
        let this = *n;
        *n += 1;
        key.extend_from_slice(&[code, t as u128, pid, this]);
        Dice { g: DiceGen::Own(Generator::new(&key)), scale: self.scale }
    }

    /// `_luck.rng(state, purpose, per_match=True)`.
    pub fn per_match<'a>(&mut self, state: &'a mut GameState, purpose: &str) -> Dice<'a> {
        if !self.keyed {
            return Dice { g: DiceGen::Shared(&mut state.rng), scale: self.scale };
        }
        let mut key = Self::base(state);
        key.push(purpose_code(purpose));
        Dice { g: DiceGen::Own(Generator::new(&key)), scale: self.scale }
    }

    /// soft._gen: the keyed generator UNSCALED (soft choices are not shrunk by FB_LUCK_SCALE).
    pub fn draw_unscaled<'a>(&mut self, state: &'a mut GameState, purpose: &str, pid: i64) -> Dice<'a> {
        let mut d = self.draw(state, purpose, pid);
        d.scale = 1.0;
        d
    }
}

pub enum DiceGen<'a> {
    Shared(&'a mut Generator),
    Own(Generator),
}

/// One event's dice, scaled as luck._Scaled when the scale is not 1.
pub struct Dice<'a> {
    g: DiceGen<'a>,
    scale: f64,
}

impl<'a> Dice<'a> {
    fn gen(&mut self) -> &mut Generator {
        match &mut self.g {
            DiceGen::Shared(g) => g,
            DiceGen::Own(g) => g,
        }
    }
    pub fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        let s = self.scale;
        if s == 1.0 {
            self.gen().normal(loc, scale)
        } else {
            self.gen().normal(loc, scale * s)
        }
    }
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        let s = self.scale;
        if s == 1.0 {
            return self.gen().uniform(low, high);
        }
        let mid = 0.5 * (low + high);
        mid + s * (self.gen().uniform(low, high) - mid)
    }
    pub fn random(&mut self) -> f64 {
        let s = self.scale;
        if s == 1.0 {
            return self.gen().random();
        }
        0.5 + s * (self.gen().random() - 0.5)
    }
    /// integers / permutation / gumbel are not scaled (luck.py: tie-breaks stay as they are).
    pub fn integers(&mut self, low: i64, high: i64) -> i64 {
        self.gen().integers(low, high)
    }
    pub fn permutation(&mut self, n: usize) -> Vec<i64> {
        self.gen().permutation(n)
    }
    pub fn gumbel(&mut self, loc: f64, scale: f64) -> f64 {
        self.gen().gumbel(loc, scale)
    }
}

/// One draw per call, as the Python code does (`_luck.rng(state, purpose, player).normal(...)`): these take the
/// state only for the draw, so the caller keeps its own borrows short.
impl Luck {
    pub fn normal(&mut self, st: &mut GameState, purpose: &str, pid: i64, loc: f64, scale: f64) -> f64 {
        self.draw(st, purpose, pid).normal(loc, scale)
    }
    pub fn uniform(&mut self, st: &mut GameState, purpose: &str, pid: i64, low: f64, high: f64) -> f64 {
        self.draw(st, purpose, pid).uniform(low, high)
    }
    pub fn random(&mut self, st: &mut GameState, purpose: &str, pid: i64) -> f64 {
        self.draw(st, purpose, pid).random()
    }
    pub fn integers(&mut self, st: &mut GameState, purpose: &str, pid: i64, low: i64, high: i64) -> i64 {
        self.draw(st, purpose, pid).integers(low, high)
    }
    /// soft.chance: a yes with chance p from this event's key, unscaled; no draw when p is 0 or 1.
    pub fn chance_unscaled(&mut self, st: &mut GameState, purpose: &str, pid: i64, p: f64) -> bool {
        if p >= 1.0 {
            return true;
        }
        if p <= 0.0 {
            return false;
        }
        self.draw_unscaled(st, purpose, pid).random() < p
    }
}
