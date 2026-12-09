//! A loaded match state kept on the Python side (WD's check scripts): load the canonical dict once, call many twins.

use crate::models::GameState;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyclass(unsendable)]
pub struct WState {
    pub st: GameState,
}

#[pyfunction]
fn w_load(d: &Bound<'_, PyDict>) -> PyResult<WState> {
    Ok(WState { st: crate::bridge::load(d)? })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<WState>()?;
    m.add_function(wrap_pyfunction!(w_load, m)?)?;
    Ok(())
}
