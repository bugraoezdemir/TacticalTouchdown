# Porting the WS-FB engine to Rust (Workplan WP11)

The Python engine in `backend/app/engine` is the reference. Every ported function must give **the same result to the
last bit** as its Python original, in both configurations (league, arena). A port is done only when a check against
Python on real match data shows zero differences.

## Layout

- `src/num.rs`: Python's and NumPy's arithmetic. **Read its header: the rules there are binding.**
- `src/consts/<module>.rs`: every UPPERCASE number of every engine module, generated (`parity/gen_consts.py`).
  Use `crate::consts::constants::BALL_GRAVITY`, `crate::consts::decisions_off_ball::COME_TO_BALL_MARGIN` and so on.
  Never retype a constant. Three values differ between the configurations and are not consts: `off_ball.SMOOTH_PACE`,
  `dice2.ON`, `luck.KEYED`; they come from the run's configuration (`crate::config::Config`).
- `src/models.rs`: the match state (field for field as `models.py`). `GameState.players` holds all 22 players, home
  squad first (`state.all_players()` order); a `Team` holds indices into it.
- `src/mind.rs`: minds. A value the Python code reads as `_mind.of(team, player).NAME` or `_mind.cur.NAME` is a mind
  value: it is looked up by constant index (`crate::mind_spec::CONSTANTS`).
- `src/rng.rs`: NumPy's generator; `src/luck.rs`: where an event's dice come from.
- `src/bridge.rs`: the state to and from Python (`app/engine/state_io.py` is the canonical form; moved there from
  `parity/` on 2026-11-30, where `parity/state_io.py` stays as a stand-in that is the app's module).
- `parity/`: the checks. `parity/record.py` records Python matches tick by tick (`parity/rec/*.pkl`).

## Python semantics that bite

- `math.hypot` is NOT the C library's hypot: use `num::py_hypot`. `np.hypot` IS the C library's: `num::crt::c_hypot`.
- `np.linalg.norm(v)` of a 2-vector = `num::np_norm2` = sqrt(x*x+y*y); `np.dot` = `num::dot2`.
- Python `sum()` of floats is compensated (Neumaier): `num::py_sum`. `np.sum` is pairwise: `num::np_sum`.
- `max(a, b)` / `min(a, b)`: `num::py_max` / `py_min` (first argument wins ties; matters for -0.0 and NaN).
  `max(seq)`, `min(seq)`, `max(seq, key=f)`: the FIRST extreme element wins.
- `sorted()` / `list.sort()` are stable: use `sort_by` (stable), never `sort_unstable*`.
  `np.argsort` without `kind="stable"` is NOT stable: check for ties and reproduce NumPy exactly, or ask.
- `np.argmin` / `np.argmax`: the first index of the extreme.
- Dict and set iteration: Python dicts keep insertion order; a `set` of ints iterates in hash order (small ints:
  by value modulo the table size) -- if code iterates a set, reproduce that order or prove it does not matter.
- Every transcendental function goes through `num::crt` (the C runtime CPython and NumPy call). Do not call
  `f64::sin`, `f64::exp`, `f64::powf`, `f64::ln`, `f64::hypot`, `f64::atan2`: LLVM may rewrite them.
  `f64::sqrt`, `abs`, `floor`, `ceil`, `trunc`, `round` (but Python `round()` is half-to-even: `num::py_round`) are exact.
- Python `x ** y` on floats: `num::py_pow`; NumPy `arr ** y`: `num::np_pow`.
- `math.radians` / `math.degrees`: `num::radians` / `num::degrees`.
- Integer vs float: Python `int / int` is a float division; `int(x)` truncates; `//` and `%` on floats: `num::py_floordiv`
  / `num::py_mod`.
- Python raises on division by zero where Rust gives inf/NaN: keep the same guards the Python code has.
- Evaluation order of float expressions matters: `a * b * c` is `(a * b) * c`; `a + b + c` is `(a + b) + c`. Keep
  the Python expression's shape exactly; never "simplify" algebra (`x / 2.0` is not `x * 0.5` in every case; keep it).
- NumPy broadcasting on 2-vectors is element-wise; `v * k` is `[v0*k, v1*k]`; `v / n` is `[v0/n, v1/n]`.
- `float("inf")` comparisons, `math.isfinite`, NaN propagation: keep them.
- Python short-circuits `and` / `or`: a function call on the right side of `and` is only made when needed -- this
  matters when it draws a random number or changes state.

## How to check a port

1. Every ported function gets a Python-callable twin (a `#[pyfunction]` in the module's `register`).
2. A check script in `parity/` calls the Python original and the Rust twin on the same inputs and compares the
   results bit for bit (`np.float64(x).tobytes()`): random inputs for pure functions, recorded match states
   (`parity/rec/*.pkl`, the `states` entries are pickled GameStates; `state_io.export` gives the canonical form that
   `bridge::load` takes) for functions of the state.
3. Zero differences, in both configurations, or it is not done.

## Notes from the porters (2026-11-30)

- Use `mind::of(st, team_id, Some(player idx) | None, None, false)` (or `tunables::mind_of`, the same) for every
  `_mind.of(team, player)`; `fresh = true` for `_mind.enter(...)`. It keeps Python's per-tick cache on the holder.
  `_mind.cur.NAME` is the decider's mind: pass `&Mind` down.  `GameState.mind_ball` is mind.BALL.
- `num::dot2` = NumPy's `np.dot` / `a @ b` of 2-vectors: (0 + a0*b0) + a1*b1 (a zero result is +0.0).
- The grip table must be set before any reach function: `kinematics::set_grip_table` (from Python
  `fe.k_set_grip_table(K._grip_np_flat)` after `K.grip_table()`).
- interception: the kernel path (lane_one) uses the C hypot and `f64::clamp`; the scalar opponent_risk uses
  py_hypot and py_min/py_max. Do not merge them.
- With FB_RUST=1 (both configurations) the engine's numbers are fb_core's: match those, not pure Python.
- `fe.w_load(canon)` gives a loaded-state handle for checks (src/wstate.rs).
- Recordings: fb_engine/parity/rec/{league_150000003_minds, league_150000003_minds_from3000, league_150000011,
  arena_150000003_minds}.pkl; each tick holds "mid" (the state after the decisions) and the actions APPLY used.
- NumPy `matrix @ vector` with 2 or more rows is NOT a plain dot per row: it is `fma(x, b0, y*b1)` =
  `d[0].mul_add(b[0], d[1] * b[1])` (one row: plain dot). Found in runs._segment_distance; check every `M @ v`.
- `state_io.export` cannot always tell which key of a split mind was cached (a pickled MindSet loses its cache): it
  reports the first key with the same genes. Any such key gives identical values.

## Exact speed-ups (2026-11-30)

- A speed-up must give the same result bit for bit. Allowed: skipping work whose result provably cannot change the
  answer (exact bounds with margins far above the rounding), reordering a max/min (but ties: keep the first index
  where Python keeps it; NaN: keep NumPy's/Python's rule), computing the same expression once instead of twice.
- `kinematics::reach_lower_bound` bounds every reach time from below; use `reach_within(…, limit)` for
  `reach_ticks(…) <= limit` and `reach_min` for `np.min` of reach times. The grip table has NEGATIVE extras: never
  assume a reach time >= the linear solver's.
- Keep the plain version as `*_ref` and a random self-check (parity/check_lane_selfcheck.py) next to every bound.
