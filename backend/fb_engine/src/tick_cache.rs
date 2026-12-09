//! decisions/tick_cache.py: one tick's shared answers, worked out once.
//!
//! A cache only: it memoises pure functions of the frozen snapshot (a defender's zone centre, the marking
//! assignment, the ball's path), so a caller may skip it altogether and get identical results (outside an epoch the
//! Python callers compute directly anyway). Ported as a plain generic struct the match owns: `open_epoch()` before the
//! decision phase, `close_epoch()` after it, `get()` is None outside one. The Python callers key it with tuples; give
//! it whatever key and value types the caller needs.

use pyo3::prelude::*;
use std::collections::HashMap;
use std::hash::Hash;

pub struct TickCache<K: Hash + Eq, V> {
    counter: i64,
    epoch: Option<i64>,
    data: HashMap<K, V>,
}

impl<K: Hash + Eq, V> Default for TickCache<K, V> {
    fn default() -> Self {
        TickCache { counter: 0, epoch: None, data: HashMap::new() }
    }
}

impl<K: Hash + Eq, V> TickCache<K, V> {
    pub fn new() -> Self {
        Self::default()
    }

    /// open_epoch(): start a decision phase: a fresh, empty cache. Returns the epoch number.
    pub fn open_epoch(&mut self) -> i64 {
        let e = self.counter;
        self.counter += 1;
        self.epoch = Some(e);
        self.data.clear();
        e
    }

    /// close_epoch().
    pub fn close_epoch(&mut self) {
        self.epoch = None;
        self.data.clear();
    }

    /// get(): the current decision phase's cache, or None outside one.
    pub fn get(&mut self) -> Option<&mut HashMap<K, V>> {
        if self.epoch.is_some() { Some(&mut self.data) } else { None }
    }
}

#[pyclass(name = "TickCache")]
struct PyTickCache {
    inner: TickCache<String, f64>,
}

#[pymethods]
impl PyTickCache {
    #[new]
    fn new() -> Self {
        PyTickCache { inner: TickCache::new() }
    }
    fn open_epoch(&mut self) -> i64 {
        self.inner.open_epoch()
    }
    fn close_epoch(&mut self) {
        self.inner.close_epoch();
    }
    /// is there a cache now (get() is not None)?
    fn is_open(&mut self) -> bool {
        self.inner.get().is_some()
    }
    fn put(&mut self, key: String, value: f64) -> bool {
        match self.inner.get() {
            Some(d) => {
                d.insert(key, value);
                true
            }
            None => false,
        }
    }
    fn lookup(&mut self, key: &str) -> Option<f64> {
        self.inner.get().and_then(|d| d.get(key).copied())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTickCache>()?;
    Ok(())
}
