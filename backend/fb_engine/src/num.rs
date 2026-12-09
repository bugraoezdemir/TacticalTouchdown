//! Python's and NumPy's arithmetic, bit for bit, for code ported from the Python engine (WP11).
//!
//! RULES for every ported line (checked in parity/check_num.py):
//! * `math.hypot(x, y)` -> `py_hypot` (NOT f64::hypot: the C library's differs in the last bit).
//! * `np.linalg.norm(v)` of a 2-vector -> `np_norm2` = sqrt(x*x + y*y) (measured: exactly that, no FMA).
//! * `np.dot(a, b)` of 2-vectors -> `dot2` = a0*b0 + a1*b1 (measured: exactly that).
//! * `np.sum` / `.sum()` of a float array -> `np_sum` (pairwise, NumPy's order); Python's `sum()` -> `py_sum` (left to
//!   right from 0... note: Python's sum of floats since 3.12 is COMPENSATED (Neumaier): `py_sum` reproduces it).
//! * `x ** e` on Python floats -> `py_pow` (C pow); `arr ** e` in NumPy -> `np_pow` (its fast paths).
//! * `max(a, b)` / `min(a, b)` in Python -> `py_max` / `py_min` (first argument wins ties and NaN, signed zeros kept).
//! * `np.maximum` / `np.minimum` / `np.clip` -> `np_maximum` / `np_minimum` / `np_clip`.
//! * transcendental functions (math.* and NumPy scalar ufuncs) -> `crt::*` (the C runtime both call).
//! * `math.radians` / `math.degrees` -> `radians` / `degrees` (CPython's constants).
//! * `round(x)` -> `py_round` (half to even); `int(x)` -> `x.trunc()`; `math.floor` -> `f64::floor`.
//! * `a % b` on floats -> `py_mod`; `a // b` -> `py_floordiv`.

pub type V2 = [f64; 2];

/// The C runtime's math (ucrt on Windows): what CPython's `math` module and NumPy's scalar loops call.
pub mod crt {
    mod ffi {
        extern "C" {
            pub fn exp(x: f64) -> f64;
            pub fn expm1(x: f64) -> f64;
            pub fn log(x: f64) -> f64;
            pub fn log1p(x: f64) -> f64;
            pub fn log10(x: f64) -> f64;
            pub fn log2(x: f64) -> f64;
            pub fn sin(x: f64) -> f64;
            pub fn cos(x: f64) -> f64;
            pub fn tan(x: f64) -> f64;
            pub fn asin(x: f64) -> f64;
            pub fn acos(x: f64) -> f64;
            pub fn atan(x: f64) -> f64;
            pub fn atan2(y: f64, x: f64) -> f64;
            pub fn pow(x: f64, y: f64) -> f64;
            pub fn tanh(x: f64) -> f64;
            pub fn fmod(x: f64, y: f64) -> f64;
            pub fn erf(x: f64) -> f64;
            pub fn hypot(x: f64, y: f64) -> f64;
        }
    }
    // black_box keeps LLVM from rewriting the call (it turns pow(2.0, x) into exp2(x), which rounds differently):
    // the C runtime function itself is called, as CPython and NumPy call it.
    use std::hint::black_box as bb;
    macro_rules! wrap1 {
        ($($n:ident),*) => { $( #[inline] pub fn $n(x: f64) -> f64 { unsafe { ffi::$n(bb(x)) } } )* };
    }
    wrap1!(exp, expm1, log, log1p, log10, log2, sin, cos, tan, asin, acos, atan, tanh, erf);
    #[inline]
    pub fn atan2(y: f64, x: f64) -> f64 {
        unsafe { ffi::atan2(bb(y), bb(x)) }
    }
    #[inline]
    pub fn pow(x: f64, y: f64) -> f64 {
        unsafe { ffi::pow(bb(x), bb(y)) }
    }
    /// The C library's hypot = np.hypot (NOT math.hypot: that is py_hypot).
    #[inline]
    pub fn c_hypot(x: f64, y: f64) -> f64 {
        unsafe { ffi::hypot(bb(x), bb(y)) }
    }
    #[inline]
    pub fn fmod(x: f64, y: f64) -> f64 {
        unsafe { ffi::fmod(bb(x), bb(y)) }
    }
}

/// Python's math.hypot, bit for bit (CPython 3.10+ vector_norm for two coordinates).  Copied from fb_core.
#[inline]
pub fn py_hypot(x: f64, y: f64) -> f64 {
    let (ax, ay) = (x.abs(), y.abs());
    let found_nan = ax.is_nan() || ay.is_nan();
    let mut max = 0.0f64;
    if ax > max {
        max = ax;
    }
    if ay > max {
        max = ay;
    }
    if max.is_infinite() {
        return max;
    }
    if found_nan {
        return f64::NAN;
    }
    if max == 0.0 {
        return max;
    }
    let bits = max.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    if exp_bits == 0 {
        const DBL_MIN: f64 = f64::MIN_POSITIVE;
        return DBL_MIN * py_hypot(ax / DBL_MIN, ay / DBL_MIN);
    }
    let max_e = exp_bits - 1022;
    let scale = 2f64.powi(-max_e);
    let (mut csum, mut frac1, mut frac2) = (1.0f64, 0.0f64, 0.0f64);
    for v in [ax, ay] {
        let x = v * scale;
        let hi = x * x;
        let lo = x.mul_add(x, -hi);
        let s = csum + hi;
        let slo = (csum - s) + hi;
        csum = s;
        frac1 += lo;
        frac2 += slo;
    }
    let mut h = (csum - 1.0 + (frac1 + frac2)).sqrt();
    let hi = -h * h;
    let lo = (-h).mul_add(h, -hi);
    let s = csum + hi;
    let slo = (csum - s) + hi;
    csum = s;
    frac1 += lo;
    frac2 += slo;
    let x = csum - 1.0 + (frac1 + frac2);
    h += x / (2.0 * h);
    h / scale
}

#[inline]
pub fn hypot2(v: V2) -> f64 {
    py_hypot(v[0], v[1])
}

/// np.linalg.norm of a 2-vector.
#[inline]
pub fn np_norm2(v: V2) -> f64 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}

/// np.dot of two 2-vectors.
#[inline]
pub fn dot2(a: V2, b: V2) -> f64 {
    // BLAS starts the sum at +0.0: (0 + a0*b0) + a1*b1 -- the same as the plain sum except that a zero is +0.0
    (0.0 + a[0] * b[0]) + a[1] * b[1]
}

#[inline]
pub fn add(a: V2, b: V2) -> V2 {
    [a[0] + b[0], a[1] + b[1]]
}
#[inline]
pub fn sub(a: V2, b: V2) -> V2 {
    [a[0] - b[0], a[1] - b[1]]
}
#[inline]
pub fn mul(a: V2, k: f64) -> V2 {
    [a[0] * k, a[1] * k]
}
#[inline]
pub fn div(a: V2, k: f64) -> V2 {
    [a[0] / k, a[1] / k]
}
#[inline]
pub fn neg(a: V2) -> V2 {
    [-a[0], -a[1]]
}

/// geometry.normalize: v / math.hypot(v), or zeros below 1e-9.
#[inline]
pub fn normalize(v: V2) -> V2 {
    let n = py_hypot(v[0], v[1]);
    if n > 1e-9 {
        div(v, n)
    } else {
        [0.0, 0.0]
    }
}

/// geometry.distance (math.hypot of the differences).
#[inline]
pub fn distance(a: V2, b: V2) -> f64 {
    py_hypot(a[0] - b[0], a[1] - b[1])
}

/// NumPy's pairwise sum (np.sum of a 1-D float64 array).  Copied from fb_core.
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &x in a {
            res += x;
        }
        return res;
    }
    if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    np_sum(&a[..n2]) + np_sum(&a[n2..])
}

/// Python's built-in sum() of floats (start 0): CPython 3.12+ adds with Neumaier compensation.
/// Mirrors Python/bltinmodule.c builtin_sum_impl's float path for an all-float iterable.
pub fn py_sum(a: &[f64]) -> f64 {
    // CPython: f_result = start (0 as int -> the int path first; an int 0 start then a float item switches to
    // the float path with f_result = (double)0 and c = 0.0).
    let mut f_result = 0.0f64;
    let mut c = 0.0f64;
    for &x in a {
        // cs_add(f_result, x) with compensation
        let t = f_result + x;
        if f_result.abs() >= x.abs() {
            c += (f_result - t) + x;
        } else {
            c += (x - t) + f_result;
        }
        f_result = t;
    }
    // "Avoid losing the sign on a negative result, and don't let adding the compensation convert an infinite or
    // overflowed sum to a NaN."
    if c != 0.0 && c.is_finite() {
        f_result += c;
    }
    f_result
}

/// NumPy's array ** scalar exponent: its fast paths, else C pow.
#[inline]
pub fn np_pow(x: f64, e: f64) -> f64 {
    if e == 2.0 {
        x * x
    } else if e == 0.5 {
        x.sqrt()
    } else if e == 1.0 {
        x
    } else if e == -1.0 {
        1.0 / x
    } else if e == 0.0 {
        1.0
    } else {
        crt::pow(x, e)
    }
}

/// Python float ** float (float_pow: C pow after its own special cases, which agree with C99 pow for finite x
/// except 0 ** negative (raises in Python; never happens in the engine) and negative ** non-integer (raises)).
#[inline]
pub fn py_pow(x: f64, e: f64) -> f64 {
    crt::pow(x, e)
}

/// Python's max(a, b): the first argument unless the second is greater.
#[inline]
pub fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// Python's min(a, b): the first argument unless the second is less.
#[inline]
pub fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// np.maximum (NaN propagates; a wins when a >= b).
#[inline]
pub fn np_maximum(a: f64, b: f64) -> f64 {
    if a >= b || a.is_nan() {
        a
    } else {
        b
    }
}

/// np.minimum (NaN propagates; a wins when a <= b).
#[inline]
pub fn np_minimum(a: f64, b: f64) -> f64 {
    if a <= b || a.is_nan() {
        a
    } else {
        b
    }
}

/// np.clip(x, lo, hi) = minimum(maximum(x, lo), hi).
#[inline]
pub fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    np_minimum(np_maximum(x, lo), hi)
}

const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;
const RAD_TO_DEG: f64 = 180.0 / std::f64::consts::PI;

/// math.radians: x * (pi / 180).
#[inline]
pub fn radians(x: f64) -> f64 {
    x * DEG_TO_RAD
}

/// math.degrees: x * (180 / pi).
#[inline]
pub fn degrees(x: f64) -> f64 {
    x * RAD_TO_DEG
}

/// Python round(x) to an integer-valued float: half to even.
#[inline]
pub fn py_round(x: f64) -> f64 {
    let r = x.round();
    if (x - r).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

/// Python float % float: the result takes the divisor's sign (float_rem).
#[inline]
pub fn py_mod(vx: f64, wx: f64) -> f64 {
    let mut m = crt::fmod(vx, wx);
    if m != 0.0 {
        if (wx < 0.0) != (m < 0.0) {
            m += wx;
        }
    } else {
        m = 0.0f64.copysign(wx);
    }
    m
}

/// Python float // float (CPython float_floor_div / _float_div_mod).
#[inline]
pub fn py_floordiv(vx: f64, wx: f64) -> f64 {
    let m = crt::fmod(vx, wx);
    let mut div = (vx - m) / wx;
    if m != 0.0 && ((wx < 0.0) != (m < 0.0)) {
        div -= 1.0;
    }
    if div != 0.0 {
        let mut floordiv = div.floor();
        if div - floordiv > 0.5 {
            floordiv += 1.0;
        }
        floordiv
    } else {
        0.0f64.copysign(vx / wx)
    }
}
