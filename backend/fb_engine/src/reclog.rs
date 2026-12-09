//! What the league's recorder (app/engine/personal/recorder.py) learns from the engine's hooks during a tick, logged
//! while a recording match plays (WP11 task 11.6): every carrier decision (`on_ball._decide`: the candidates as
//! they stand after it, and the one `_action_from` played) and every defender's choice (`def_pool.HOOK`). Off unless
//! a Match records; then the Python side hands the entries to the Recorder in order, before `after_tick`.

use std::cell::{Cell, RefCell};

/// One carrier decision: (tick, player id, candidates [(kind, tx, ty, speed, vz, curl, utility)], played index).
pub type DecRec = (i64, i64, Vec<(String, f64, f64, f64, f64, f64, f64)>, Option<usize>);
/// One defender's choice: (tick, player id, kind, opponent id).
pub type DefRec = (i64, i64, String, Option<i64>);

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static PICKED: Cell<Option<usize>> = const { Cell::new(None) };
    static DECISIONS: RefCell<Vec<DecRec>> = const { RefCell::new(Vec::new()) };
    static DEFS: RefCell<Vec<DefRec>> = const { RefCell::new(Vec::new()) };
}

#[inline]
pub fn on() -> bool {
    ON.with(|c| c.get())
}

pub fn set_on(v: bool) {
    ON.with(|c| c.set(v));
}

/// `_PICKED.pop(...)` at the start of a decision.
#[inline]
pub fn clear_picked() {
    PICKED.with(|c| c.set(None));
}

/// `_PICKED[...] = best` in `_action_from`: the index of the candidate played.
#[inline]
pub fn pick(i: usize) {
    if on() {
        PICKED.with(|c| c.set(Some(i)));
    }
}

pub fn picked() -> Option<usize> {
    PICKED.with(|c| c.get())
}

pub fn push_decision(d: DecRec) {
    DECISIONS.with(|v| v.borrow_mut().push(d));
}

pub fn push_def(d: DefRec) {
    if on() {
        DEFS.with(|v| v.borrow_mut().push(d));
    }
}

/// Everything logged since the last take.
pub fn take() -> (Vec<DecRec>, Vec<DefRec>) {
    (DECISIONS.with(|v| std::mem::take(&mut *v.borrow_mut())), DEFS.with(|v| std::mem::take(&mut *v.borrow_mut())))
}
