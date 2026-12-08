//! The WS-FB match engine in Rust (Workplan WP11).  Python only wraps it; the Python engine in
//! backend/app stays the reference until the switch (decision RS-1).

pub mod bridge;
pub mod config;
pub mod luck;
// The engine's constants, generated from the Python engine (parity/gen_consts.py). The feature h2 (2026-12-06, the
// user's H2 game) builds the same engine on constants generated under H2: momentum 0.6 (FB_MOMENTUM_SCALE), facing
// off (FB_FACING=0) and the blind strike off (FB_STRIKE_BLIND=0) -- `gen_consts.py --h2` writes src/consts_h2.
#[cfg(not(feature = "h2"))]
pub mod consts;
#[cfg(feature = "h2")]
#[path = "consts_h2/mod.rs"]
pub mod consts;
pub mod mind;
pub mod mind_spec;
pub mod models;
pub mod num;
pub mod rng;
pub mod ziggurat;
// ported engine modules (each registers its Python-callable twins for the parity checks)
pub mod geometry;
pub mod ball_physics;
pub mod ball_flight;
pub mod kinematics;
pub mod offside;
pub mod shot_stats;
pub mod dice2;
pub mod push;
#[cfg(feature = "physics")]
pub mod physics;
pub mod interception;
#[cfg(feature = "physics")]
pub mod restart_runs;
pub mod perception;
#[cfg(feature = "physics")]
pub mod game_loop;
pub mod actions;
pub mod prof;
pub mod on_ball;
pub mod shape_call;
pub mod off_ball;
pub mod off_ball_def;
pub mod off_ball_def_twins;
#[cfg(feature = "decisions")]
pub mod decide;
#[cfg(feature = "physics")]
pub mod push_intent;
pub mod pace;
pub mod playmaking;
pub mod candidates;
pub mod def_pool;
pub mod pursuit;
pub mod tick_cache;
pub mod carrier_view;
pub mod zones;
pub mod judgement;
pub mod scoring;
pub mod marginal;
pub mod value_map_tables;
pub mod value_map;
pub mod value;
pub mod wstate;
pub mod signals;
pub mod depth;
pub mod formations;
pub mod tunables;
pub mod control;
#[cfg(feature = "physics")]
pub mod runs;
pub mod commit;
pub mod reclog;

use pyo3::prelude::*;

/// NumPy's `default_rng(entropy)`, for the checks against NumPy (parity/check_rng.py).
#[pyclass(name = "Rng")]
struct PyRng {
    g: rng::Generator,
}

#[pymethods]
impl PyRng {
    #[new]
    fn new(entropy: Vec<u128>) -> Self {
        PyRng { g: rng::Generator::new(&entropy) }
    }
    fn next_u64(&mut self) -> u64 {
        self.g.next_u64()
    }
    fn next_u32(&mut self) -> u32 {
        self.g.next_u32()
    }
    fn random(&mut self) -> f64 {
        self.g.random()
    }
    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        self.g.uniform(low, high)
    }
    fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        self.g.normal(loc, scale)
    }
    fn gumbel(&mut self, loc: f64, scale: f64) -> f64 {
        self.g.gumbel(loc, scale)
    }
    fn integers(&mut self, low: i64, high: i64) -> i64 {
        self.g.integers(low, high)
    }
    fn permutation(&mut self, n: usize) -> Vec<i64> {
        self.g.permutation(n)
    }
    /// Many standard normals at once (for the bulk check).
    fn normals(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.g.standard_normal()).collect()
    }
}

#[pyfunction]
fn seed_pool(entropy: Vec<u128>) -> Vec<u32> {
    rng::seed_pool(&entropy).to_vec()
}

/// The numerics helpers by name, for parity/check_num.py.
#[pyfunction]
fn num1(name: &str, x: f64) -> PyResult<f64> {
    use num::crt;
    Ok(match name {
        "exp" => crt::exp(x), "expm1" => crt::expm1(x), "log" => crt::log(x), "log1p" => crt::log1p(x),
        "sin" => crt::sin(x), "cos" => crt::cos(x), "tan" => crt::tan(x), "atan" => crt::atan(x),
        "asin" => crt::asin(x), "acos" => crt::acos(x), "tanh" => crt::tanh(x), "erf" => crt::erf(x),
        "radians" => num::radians(x), "degrees" => num::degrees(x), "round" => num::py_round(x),
        "sqrt" => x.sqrt(), "floor" => x.floor(),
        _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown {name}"))),
    })
}

#[pyfunction]
fn num2(name: &str, x: f64, y: f64) -> PyResult<f64> {
    use num::crt;
    Ok(match name {
        "atan2" => crt::atan2(x, y), "pow" => num::py_pow(x, y), "np_pow" => num::np_pow(x, y),
        "hypot" => num::py_hypot(x, y), "np_hypot" => crt::c_hypot(x, y), "max" => num::py_max(x, y), "min" => num::py_min(x, y),
        "np_maximum" => num::np_maximum(x, y), "np_minimum" => num::np_minimum(x, y),
        "mod" => num::py_mod(x, y), "floordiv" => num::py_floordiv(x, y),
        _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown {name}"))),
    })
}

#[pyfunction]
fn num_sum(name: &str, a: Vec<f64>) -> f64 {
    if name == "np" { num::np_sum(&a) } else { num::py_sum(&a) }
}

/// A Python match state (parity/state_io.export) loaded into Rust and given back: the bridge's round trip.
#[pyfunction]
fn roundtrip<'py>(py: Python<'py>, d: &Bound<'py, pyo3::types::PyDict>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let g = bridge::load(d)?;
    bridge::dump(py, &g)
}

/// A mind's effective values (mind_spec::CONSTANTS order) for genes, or for a split mind's variant.
#[pyfunction]
#[pyo3(signature = (genes=None, params=None, place=0, moment=0))]
fn mind_values(genes: Option<Vec<f64>>, params: Option<Vec<(String, f64)>>, place: i64, moment: i64) -> PyResult<Vec<f64>> {
    if let Some(g) = genes {
        let mut a = [1.0; mind_spec::N_GENES];
        a.copy_from_slice(&g);
        return Ok(mind::Mind::new(&a).vals.to_vec());
    }
    let set = mind::MindSet::new(&params.unwrap_or_default()).map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(set.variant(place, moment).vals.to_vec())
}

#[pyfunction]
fn mind_variant_genes(params: Vec<(String, f64)>, place: i64, moment: i64) -> PyResult<Vec<f64>> {
    let set = mind::MindSet::new(&params).map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(set.variant(place, moment).genes.to_vec())
}

#[pymodule]
fn fb_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRng>()?;
    // how many genes this build knows (state_io.mind_desc sends an engine only those; 2026-12-06)
    m.add("N_GENES", mind_spec::N_GENES)?;
    // built on the H2 constants (feature h2): arena._rust_ready checks it against FB_H2
    m.add("H2", cfg!(feature = "h2"))?;
    geometry::register(m)?;
    ball_physics::register(m)?;
    ball_flight::register(m)?;
    kinematics::register(m)?;
    offside::register(m)?;
    shot_stats::register(m)?;
    dice2::register(m)?;
    push::register(m)?;
    control::register(m)?;
    tunables::register(m)?;
    formations::register(m)?;
    depth::register(m)?;
    signals::register(m)?;
    wstate::register(m)?;
    interception::register(m)?;
    value::register(m)?;
    value_map::register(m)?;
    marginal::register(m)?;
    scoring::register(m)?;
    judgement::register(m)?;
    zones::register(m)?;
    carrier_view::register(m)?;
    tick_cache::register(m)?;
    pursuit::register(m)?;
    def_pool::register(m)?;
    candidates::register(m)?;
    playmaking::register(m)?;
    pace::register(m)?;
    #[cfg(feature = "physics")]
    push_intent::register(m)?;
    #[cfg(feature = "decisions")]
    decide::register(m)?;
    off_ball::register(m)?;
    shape_call::register(m)?;
    #[cfg(feature = "physics")]
    runs::register(m)?;
    off_ball_def::register(m)?;
    on_ball::register(m)?;
    prof::register(m)?;
    #[cfg(feature = "physics")]
    physics::register(m)?;
    #[cfg(feature = "physics")]
    game_loop::register(m)?;
    game_loop::register_tick(m)?;

    m.add_function(wrap_pyfunction!(num1, m)?)?;
    m.add_function(wrap_pyfunction!(num2, m)?)?;
    m.add_function(wrap_pyfunction!(num_sum, m)?)?;
    m.add_function(wrap_pyfunction!(seed_pool, m)?)?;
    m.add_function(wrap_pyfunction!(roundtrip, m)?)?;
    m.add_function(wrap_pyfunction!(mind_values, m)?)?;
    m.add_function(wrap_pyfunction!(mind_variant_genes, m)?)?;
    Ok(())
}
