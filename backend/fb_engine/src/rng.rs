//! NumPy's random generator reproduced bit for bit (NumPy 2.5.4): `np.random.default_rng(seed)` is
//! SeedSequence -> PCG64 (XSL-RR 128/64) -> Generator.  Only the draws the engine uses are here:
//! random, uniform, normal, integers(n), permutation(n), gumbel.
//!
//! Every routine follows NumPy's own source (bit_generator.pyx, pcg64.h, distributions.c); the
//! checks against NumPy itself are in parity/check_rng.py.

use crate::ziggurat::{FI_DOUBLE, KI_DOUBLE, WI_DOUBLE, ZIGGURAT_NOR_INV_R, ZIGGURAT_NOR_R};

// ---- SeedSequence ------------------------------------------------------------------------------

const INIT_A: u32 = 0x43b0d7e5;
const MULT_A: u32 = 0x931e8875;
const INIT_B: u32 = 0x8b51f9dd;
const MULT_B: u32 = 0x58f38ded;
const MIX_MULT_L: u32 = 0xca01f9dd;
const MIX_MULT_R: u32 = 0x4973f715;
const XSHIFT: u32 = 16;
const POOL_SIZE: usize = 4;

#[inline]
fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut v = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hash_const);
    v ^ (v >> XSHIFT)
}

#[inline]
fn mix(x: u32, y: u32) -> u32 {
    let r = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^ (r >> XSHIFT)
}

/// One non-negative integer as NumPy's `_int_to_uint32_array`: 32-bit words, lowest first; 0 -> [0].
pub fn int_words(n: u128, out: &mut Vec<u32>) {
    if n == 0 {
        out.push(0);
        return;
    }
    let mut n = n;
    while n > 0 {
        out.push((n & 0xFFFF_FFFF) as u32);
        n >>= 32;
    }
}

/// The pool of `SeedSequence(entropy)` with no spawn key, for entropy given as a list of non-negative ints.
pub fn seed_pool(entropy: &[u128]) -> [u32; POOL_SIZE] {
    let mut ent: Vec<u32> = Vec::with_capacity(entropy.len() + 2);
    for &e in entropy {
        int_words(e, &mut ent);
    }
    let mut pool = [0u32; POOL_SIZE];
    let mut hc = INIT_A;
    for i in 0..POOL_SIZE {
        pool[i] = hashmix(if i < ent.len() { ent[i] } else { 0 }, &mut hc);
    }
    for i_src in 0..POOL_SIZE {
        for i_dst in 0..POOL_SIZE {
            if i_src != i_dst {
                let h = hashmix(pool[i_src], &mut hc);
                pool[i_dst] = mix(pool[i_dst], h);
            }
        }
    }
    for &e in ent.iter().skip(POOL_SIZE) {
        for i_dst in 0..POOL_SIZE {
            let h = hashmix(e, &mut hc);
            pool[i_dst] = mix(pool[i_dst], h);
        }
    }
    pool
}

/// `SeedSequence.generate_state(n_words, np.uint64)`.
fn generate_state_u64(pool: &[u32; POOL_SIZE], n_words: usize) -> Vec<u64> {
    let mut hc = INIT_B;
    let mut words = Vec::with_capacity(2 * n_words);
    for i in 0..2 * n_words {
        let mut v = pool[i % POOL_SIZE] ^ hc;
        hc = hc.wrapping_mul(MULT_B);
        v = v.wrapping_mul(hc);
        v ^= v >> XSHIFT;
        words.push(v);
    }
    (0..n_words).map(|i| (words[2 * i] as u64) | ((words[2 * i + 1] as u64) << 32)).collect()
}

// ---- PCG64 -------------------------------------------------------------------------------------

const PCG_MULT: u128 = (2549297995355413924u128 << 64) | 4865540595714422341u128;

#[derive(Clone, Debug)]
pub struct Generator {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl Generator {
    /// `np.random.default_rng(entropy)` for a non-negative int or a list of them.
    pub fn new(entropy: &[u128]) -> Self {
        let pool = seed_pool(entropy);
        let val = generate_state_u64(&pool, 4);
        let initstate = ((val[0] as u128) << 64) | val[1] as u128;
        let initseq = ((val[2] as u128) << 64) | val[3] as u128;
        let mut g = Generator { state: 0, inc: (initseq << 1) | 1, has_uint32: false, uinteger: 0 };
        g.step();
        g.state = g.state.wrapping_add(initstate);
        g.step();
        g
    }

    /// A generator at a given bit_generator.state (state, inc, has_uint32, uinteger).
    pub fn from_state(state: u128, inc: u128, has_uint32: bool, uinteger: u32) -> Self {
        Generator { state, inc, has_uint32, uinteger }
    }
    /// (state, inc, has_uint32, uinteger), as NumPy's bit_generator.state reports it.
    pub fn get_state(&self) -> (u128, u128, bool, u32) {
        (self.state, self.inc, self.has_uint32, self.uinteger)
    }

    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        let x = ((s >> 64) as u64) ^ (s as u64);
        x.rotate_right((s >> 122) as u32)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let n = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (n >> 32) as u32;
        (n & 0xFFFF_FFFF) as u32
    }

    #[inline]
    pub fn next_double(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    /// `Generator.random()`.
    #[inline]
    pub fn random(&mut self) -> f64 {
        self.next_double()
    }

    /// `Generator.uniform(low, high)`: low + (high - low) * U.
    #[inline]
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        let range = high - low;
        low + range * self.next_double()
    }

    /// `random_standard_normal`: NumPy's 256-level ziggurat.
    pub fn standard_normal(&mut self) -> f64 {
        loop {
            let mut r = self.next_u64();
            let idx = (r & 0xff) as usize;
            r >>= 8;
            let sign = r & 0x1;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let mut x = rabs as f64 * WI_DOUBLE[idx];
            if sign & 0x1 == 1 {
                x = -x;
            }
            if rabs < KI_DOUBLE[idx] {
                return x;
            }
            if idx == 0 {
                loop {
                    let xx = -ZIGGURAT_NOR_INV_R * crate::num::crt::log1p(-self.next_double());
                    let yy = -crate::num::crt::log1p(-self.next_double());
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 0x1 == 1 { -(ZIGGURAT_NOR_R + xx) } else { ZIGGURAT_NOR_R + xx };
                    }
                }
            } else if (FI_DOUBLE[idx - 1] - FI_DOUBLE[idx]) * self.next_double() + FI_DOUBLE[idx] < crate::num::crt::exp(-0.5 * x * x) {
                return x;
            }
        }
    }

    /// `Generator.normal(loc, scale)`.
    #[inline]
    pub fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        loc + scale * self.standard_normal()
    }

    /// `Generator.gumbel(loc, scale)`.
    pub fn gumbel(&mut self, loc: f64, scale: f64) -> f64 {
        loop {
            let u = 1.0 - self.next_double();
            if u < 1.0 {
                return loc - scale * crate::num::crt::log(-crate::num::crt::log(u));
            }
        }
    }

    /// `random_bounded_uint64_fill` for one value, not masked: off + a value in [0, rng].
    fn bounded_u64(&mut self, off: u64, rng: u64) -> u64 {
        if rng == 0 {
            return off;
        }
        if rng <= 0xFFFF_FFFF {
            if rng == 0xFFFF_FFFF {
                return off.wrapping_add(self.next_u32() as u64);
            }
            let rng32 = rng as u32;
            let rng_excl = rng32.wrapping_add(1);
            let mut m = (self.next_u32() as u64) * rng_excl as u64;
            let mut leftover = (m & 0xFFFF_FFFF) as u32;
            if leftover < rng_excl {
                let threshold = (u32::MAX - rng32) % rng_excl;
                while leftover < threshold {
                    m = (self.next_u32() as u64) * rng_excl as u64;
                    leftover = (m & 0xFFFF_FFFF) as u32;
                }
            }
            return off.wrapping_add(m >> 32);
        }
        if rng == u64::MAX {
            return off.wrapping_add(self.next_u64());
        }
        // 64-bit Lemire
        let rng_excl = rng + 1;
        let mut m = (self.next_u64() as u128) * rng_excl as u128;
        let mut leftover = m as u64;
        if leftover < rng_excl {
            let threshold = (u64::MAX - rng) % rng_excl;
            while leftover < threshold {
                m = (self.next_u64() as u128) * rng_excl as u128;
                leftover = m as u64;
            }
        }
        off.wrapping_add((m >> 64) as u64)
    }

    /// `Generator.integers(low, high)` (int64, high exclusive), one value.
    pub fn integers(&mut self, low: i64, high: i64) -> i64 {
        assert!(high > low, "integers: high <= low");
        let rng = (high - 1 - low) as u64;
        self.bounded_u64(low as u64, rng) as i64
    }

    /// `random_interval(max)`: a value in [0, max] by masking and rejection.
    fn interval(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        mask |= mask >> 32;
        if max <= 0xFFFF_FFFF {
            loop {
                let v = (self.next_u32() as u64) & mask;
                if v <= max {
                    return v;
                }
            }
        }
        loop {
            let v = self.next_u64() & mask;
            if v <= max {
                return v;
            }
        }
    }

    /// `Generator.shuffle` of a 1-D sequence (Fisher-Yates from the end, as `_shuffle_raw`).
    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        let n = x.len();
        if n < 2 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.interval(i as u64) as usize;
            x.swap(i, j);
        }
    }

    /// `Generator.permutation(n)`.
    pub fn permutation(&mut self, n: usize) -> Vec<i64> {
        let mut a: Vec<i64> = (0..n as i64).collect();
        self.shuffle(&mut a);
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn words() {
        let mut v = vec![];
        int_words(0, &mut v);
        int_words(1 << 40, &mut v);
        assert_eq!(v, vec![0, 0, 256]);
    }
}
