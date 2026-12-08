//! A small named-scope CPU profiler for finding where the Rust tick spends its time (WP11 phase 4, speed).
//! `let _g = prof::scope("name");` adds the time until the guard drops to "name" (nested scopes overlap).

use std::cell::RefCell;
use std::collections::HashMap;
#[allow(unused_imports)]
use std::time::Instant;

thread_local! {
    static NAMED: RefCell<HashMap<&'static str, (u128, u64)>> = RefCell::new(HashMap::new());
}

#[cfg(feature = "prof")]
pub struct Guard {
    name: &'static str,
    t: Instant,
}

/// Without the cargo feature "prof" a scope costs nothing.
#[cfg(not(feature = "prof"))]
pub struct Guard;

#[cfg(feature = "prof")]
impl Drop for Guard {
    fn drop(&mut self) {
        let ns = self.t.elapsed().as_nanos();
        NAMED.with(|m| {
            let mut m = m.borrow_mut();
            let e = m.entry(self.name).or_insert((0, 0));
            e.0 += ns;
            e.1 += 1;
        });
    }
}

#[cfg(feature = "prof")]
#[inline]
pub fn scope(name: &'static str) -> Guard {
    Guard { name, t: Instant::now() }
}

#[cfg(not(feature = "prof"))]
#[inline(always)]
pub fn scope(_name: &'static str) -> Guard {
    Guard
}

/// (name, seconds, calls), largest first; `reset` clears.
pub fn take(reset: bool) -> Vec<(String, f64, u64)> {
    NAMED.with(|m| {
        let mut v: Vec<(String, f64, u64)> = m.borrow().iter().map(|(k, &(ns, n))| (k.to_string(), ns as f64 * 1e-9, n)).collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        if reset {
            m.borrow_mut().clear();
        }
        v
    })
}

use pyo3::prelude::*;

#[pyfunction]
fn prof_named(reset: bool) -> Vec<(String, f64, u64)> {
    take(reset)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(prof_named, m)?)?;
    Ok(())
}
