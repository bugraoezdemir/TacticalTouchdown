# Port log (WP11), newest last

## 2026-11-30 night

- Plan: Workplan WP11, tasks 11.1-11.6 (claude.ai artifact MuuJNGFw3yJkyc9VcMA211, collection nodes).
- Phase 0 DONE and checked:
  - `rng.rs`: NumPy 2.5.4 default_rng (SeedSequence, PCG64, random/uniform/normal/integers/permutation/gumbel):
    `parity/check_rng.py` 6,007 keys x 12 mixed draws + 1,000,000 normals: 0 differences.
  - `num.rs`: Python/NumPy arithmetic; `parity/check_num.py`: ALL EQUAL. Found: LLVM rewrites pow(2.0, x) into
    exp2(x) (last-bit differences in split minds) -> every C-runtime call goes through black_box. NumPy's own tanh
    differs from the C runtime's (engine does not use it). np.dot / np.linalg.norm of 2-vectors = plain sums.
  - `consts/`: generated from the engine (`parity/gen_consts.py`), 838 constants; only 3 differ between the
    configurations (off_ball.SMOOTH_PACE, dice2.ON, luck.KEYED) -> `config.rs`.
  - `mind_spec.rs` generated (`parity/gen_mind.py`), `mind.rs` (Mind, MindSet, place_class, moment_of): values equal.
  - `models.rs` + `bridge.rs` + `parity/state_io.py`: round trip of 285 league + 600 arena states: 0 differences.
  - `luck.rs` (shared stream / keyed luck, crc32), `config.rs` (Config league/arena, Ctx).
  - `parity/record.py`: recordings `parity/rec/{league_150000003_minds, arena_150000003_minds, league_150000011}.pkl`
    (3,000 ticks each: canonical state before/after every tick, every decision, 300 pickled states).
- Phase 1 started: helpers on Sonnet in crate copies `fb_engine_wA` (geometry, ball_physics, ball_flight, offside,
  shot_stats, dice2) and `fb_engine_wB` (kinematics); I port the APPLY phase of game_loop and physics.py.
- 00:45-01:15: kinematics (helper wB) DONE: 0 differences over 376,699 cases; merged into the main crate.
  push.rs DONE (mine): 2,400 perturbed recorded states, 0 differences (parity/check_push.py).
  Written, waiting for the helpers' modules to compile (behind the cargo feature "physics"): physics.rs,
  restart_runs.rs, game_loop.rs (the APPLY phase), runs.rs (set_runner_runs), commit.rs, actions.rs.
  Signatures I assumed from the helpers (fix at merge): ball_flight::{airborne(h,vz), step(pos,vel,h,vz,friction,curl)},
  offside::{offside_line(&GameState, team_id) -> f64, is_offside_position(&GameState, idx, team_id, Option<ball_x>)},
  shot_stats::{keeper_stopped(&mut st, idx), start(&mut st, idx), resolve(&mut st)},
  dice2::{block_direction(&mut st,&mut ctx,idx,speed)->Option<V2>, parry_direction(&mut st,&mut ctx,idx,goal_x,speed)->V2,
  contest_winner_team(&st, &[(idx,d)], &[team], &rank)->i64}, control::{easy_speed(&Player), relative_speed(V2,V2),
  strike_error_factor(&Player,V2), trap_probability(&Player), physics_for(team_id), pending_jump(&Player),
  touch_jump_extra(&Player,touch,s,j), incoming_relative(&Player), redirect(u,v), aim_off(u,v,read), roll_distance(j),
  dribble_nudge(touch), dribble_top_speed(&Player)}, signals::{emit_attack_call(st,sender,recipient,Option<spot>),
  emit_signal(st,sender,recipient,target)}.
  Recordings now hold "mid" (the state after the decisions, before APPLY) per tick.
- ~01:10: helper wA DONE (geometry, ball_physics, ball_flight, offside, shot_stats, dice2; about 2 million cases,
  0 differences) and helper wC DONE (control, tunables, formations, depth, signals; 513,000 comparisons, 0) -- merged.
  num::dot2 now starts at +0.0 as NumPy's BLAS dot does (a zero result is +0.0). tunables::mind_of now calls
  mind::of; GameState.mind_ball = mind.BALL (the ball at the start of the tick).
  Recorder bug found and fixed: push_intent.decide replaces some actions after the decisions; the recorder now keeps
  the actions APPLY really uses.
- PHASE 1 APPLY VERIFIED: parity/check_apply.py on all 4 recordings: 11,541 open-play ticks (league 8,637, arena
  2,904), 0 differences. Not yet in it: the back callers' shape calls (shape_call.rs written, needs
  off_ball.danger_level), restart-pause ticks, restart set-up ticks, half and full time (phase 4).
- ~01:20: phase 2 helper wD DONE (interception, value, value_map, marginal, scoring, judgement, zones, carrier_view,
  tick_cache; 976,505 cases per run, 0 differences) -- merged; re-checked on the main build (107,915 cases, 0).
  Whole-tick check (parity/check_tick.py: steps before the decisions, restart pauses, goal-kick set-ups, recorded
  decisions, APPLY): 11,541 open + 240 pause + 218 goal-kick set-up ticks, 0 differences, both configurations.
  Throw-in set-ups still need off_ball._shape_anchor and the throw-in defence (phase 3).
- ~01:40: helper wE DONE (pursuit, def_pool; 0 differences on all four recordings) -- merged, re-checked.
  Running: wF (candidates, playmaking, pace), wG (off_ball attacking half + off_ball_decision + danger_level +
  shape_call), wH (off_ball defending half + keeper: off_ball_def.rs). Next: on_ball (after wF), runs.decide and
  push_intent (after wG/wH), then the decision layer in game_loop (decide() in Rust) and whole matches.
- ~01:55: helper wF DONE (candidates with the full Candidate list, playmaking, pace; 0 differences, 900 cases per
  recording) -- merged, re-checked. push_intent.rs DONE (mine): 5,632 recorded ticks with 406 pushes on purpose,
  0 differences (parity/check_push_intent.py on the *_pre recordings, which also hold the actions before the pushes).
  Started: wI (on_ball.py + commit.should_commit), wJ (runs.decide_runs and _judge). Running: wG, wH (off_ball).
  Written, waiting for on_ball/off_ball/runs (cargo feature "decisions"): decide.rs = the Rust decision layer
  (RustDecide: decision order, on/off-ball decisions with committed targets, run calls, pushes, shape calls,
  throw-in defence) and the Python class fb_engine.Match; parity/check_match.py plays Python and Rust side by side
  and stops at the first tick that differs.
- ~02:10: helper wG DONE (off_ball attacking half + off_ball_decision + danger_level; shape_call checked: 39,346
  off-ball decisions, 10,472 called stations, 0 differences; players whose path goes through the defending half
  skipped until it lands) -- merged with its stub off_ball_def.rs. Helper wJ DONE (runs.decide_runs and _judge;
  0 differences on all four recordings, with custom runs and run-gene minds) -- merged. Found: NumPy matrix @ vector
  (2+ rows) is fma per row (PORTING.md). Waiting: wH (off_ball defending half + keeper), wI (on_ball).
- ~02:15: helper wH DONE (off_ball defending half + keeper: about a million cases, 0 differences; COVER_PRESS
  left out, off in both) and helper wI DONE (on_ball + commit.should_commit: 0 differences, recorded carrier
  actions 100%) -- merged. decide.rs wired (RustDecide keeps the carrier views and the match id; the defending half
  reads them thread-locally: off_ball_def::set_views/set_state_id). Cargo default feature is now "decisions".
- FIRST WHOLE MATCH WITH RUST DECISIONS: parity/check_match.py league seed 150000003, 3,000 ticks identical to
  Python, tick by tick. CPU: Python 19.8 s, Rust 8.8 s (only 2.2x: not optimised at all yet; clones, linear id
  lookups, thread-local view copies, per-call allocations).
- 02:20: THREE FULL MATCHES IDENTICAL (parity/check_match.py, 10,000 ticks each, half and full time included):
  league seed 150000003 with split minds (1-0), league 150000011 (0-1), arena 150000003 with split minds (0-0).
  CPU per match: Python 69-73 s, Rust 29-31 s (2.3x). Batch of 24 more (12 seeds x 2 configs) running
  (parity/batch_match.sh -> parity/batch/*.out, summary parity/batch_match.out).
- Speed profile (parity/prof_match.py with the named scopes of src/prof.rs; measured while 12 matches ran, so
  noisy): 3.2-3.8 ms a tick. off_ball.support_spot (fb_core's spot search, 158 us a call, 15,000 calls per 2,000
  ticks) about a third; interception.route_survival_many (the lanes kernel) 25 %; pursuit.ball_intercept_point +
  best_meeting_point 20 %; on_ball 13 %; runs.judge 9 %. These kernels were already Rust (fb_core) in the Python
  engine, which is why the whole port gives only 2.3x so far. NEXT (speed): exact speed-ups inside those kernels
  (share work between players in a tick, no allocations in inner loops, idx() lookups, cheaper reach), then
  matches in parallel on all cores. The prof scopes cost little but should go behind a feature before release.
- 02:30: BATCH OF 24 FULL MATCHES IDENTICAL (seeds 150000101-112, league and arena, half with split minds; results in
  parity/batch_v1/, summary parity/batch_match_v1.out). With the first three: 27 full matches bit for bit.
- 02:30-02:45 speed, every step checked on full matches (identical):
  * support_spot skips the lane race of a spot whose exact upper bound (receivable = 1; all factors >= 0, rounding
    monotone) cannot beat the best so far: 158 -> 75 us a call.
  * Python's per-tick caches put back with Python's exact keys: off_ball._DANGER_LEVEL (shared by both halves; its
    key has no player positions, so a shape call in APPLY with the ball unmoved gets the value worked out before
    the players moved -- now reproduced; before it was recomputed, a latent divergence), pursuit._OUTLETS,
    off_ball._BEST_OUTLET (one function for both halves), the tick_cache entry of _first_collect_tick (only while the
    epoch is open); the defending half's epoch cache is opened around the decision phase as game_loop does.
  * prof scopes are free without the cargo feature "prof" (profiling build: --features prof into pyd_prof/).
  Now 2.03 ms a tick against Python's ~7.2 (3.1-3.5x; a full match 21 s of CPU against 67-73 s).
  Remaining hot spots: support_spot 75 us (cheap math x 146 spots), out_of_possession 61 us, on_ball_decision 4.7 ms a
  decision (score_candidate, reception_probability), ball_intercept_point/first_reach, runs.judge 1.7 ms.
- 02:47: second batch (seeds 150000201-212, both configs) running on the faster build.
- 02:55: second batch of 24 (seeds 150000201-212, both configs) ALL IDENTICAL (parity/batch_v2/, batch_match_v2.out),
  3.2-3.7x per match. Full matches identical so far: 55 (27 + 24 + 4 single checks).
- 03:00: support_spot got a cheap pre-bound (value x context x gauss x support x one-two x sticky, the factors that
  can exceed 1; space, spacing, offside and receivable are <= 1 while their exponents are >= 0, checked) used with a
  1e-9 margin: skips the distance loops and powers of spots that cannot win. Identical; 2.03 -> 1.89 ms a tick
  (about 19 s of CPU a full match against ~70 s in Python: 3.7x).
- 03:00: long batch started: 150 full matches (seeds 150000301-375, league and arena, half with split minds) ->
  parity/batch/, summary parity/batch_match.out. With the 55 above that makes 205 full matches.
- Next session: (1) exact speed-ups inside the lane kernel (lane_one / route_survival_many: used by score_candidate,
  the defending half, runs.judge), ball_intercept_point / first_reach, runs.judge; (2) the arena/ladder/learner
  switch to fb_engine.Match (needs the arena's judgement mind -- scratch/personal/drill/judge_params, 36 numbers -- in
  Rust's judgement.seen); (3) the league recorder (personal/recorder.py) on the Rust match; (4) clean the temporary
  copies ("replace at merge") and the crate copies fb_engine_w*; (5) the wasm build for the browser (num.rs crt
  calls need a Rust libm there).
- 03:32: LONG BATCH: 150 of 150 full matches IDENTICAL (seeds 150000301-375, league and arena, half with split minds;
  parity/batch/). In all: 205 full matches of 10,000 ticks, every tick equal to the Python engine. CPU under load
  (12 at a time): Python 100.9 s, Rust 30.3 s a match (3.3x); alone 3.7x.

## 2026-11-30 day session: kernel speed-ups (all exact; the same game bit for bit)

- Profile at the start (parity/prof_match.py league 150000003, 3,000 ticks, one match alone): 1.96 ms a tick. Lanes
  were 95 % of support_spot (about 11 lane races a call at 6.2 us).
- support_spot: spots tried highest cheap bound first; a spot of equal score and lower index still wins (the answer is
  the first spot of the highest score). Saved only 5 % of the lanes: the receivability decides between the top spots.
- THE REACH LOWER BOUND (kinematics::reach_lower_bound): with s = drift(n) in [0, n] (drift'(0) = 0.97 < 1),
  gap(n) >= |o| - reach - max(top, |v|) n, so solve_linear >= n* less one bisection cell; the grip extra is at least
  the table's minimum from that distance cell on (dmin_from: NOTE the grip table has NEGATIVE entries, down to -17
  ticks in the first distance cell, -1.4 beyond; a first version assumed >= 0 and the self-check caught it); the
  facing extra is >= 0. Margins: 1e-9 (1 + |o| + |reach|) metres, 1e-6 in the exponent of the risk sigmoid.
  Non-finite inputs give -inf (the race is always run, NaN behaviour unchanged).
- Uses of the bound, each the same answer as before:
  * lane_one (interception.rs): opponents raced highest risk bound first, stop when no bound can raise the worst (a
    maximum does not depend on order); pressers (within PRESSER_BLOCK_RANGE) always raced. lane_one_ref = the old one.
  * pursuit::first_reach / first_in_pitch (pass 2 for the least-late point when nobody is in time, ties to the lower
    index), closing_on_path, comfortably_ours; kinematics::reach_within (= reach_ticks <= limit) in
    on_ball::reception_probability and off_ball_def's first-collect scan; kinematics::reach_min (= np.min of the
    reach times, lowest bound first) in runs.judge and runs.beyond.
  * solve_linear skips the grid points below n* (their gap is > 0 for sure: same prev, same bisection);
    solve_faced works out |o|, |v| and the motion angle once for both extras (the same expressions).
- Checks: parity/check_lane_selfcheck.py (fe.lane_selfcheck): 2,000,000 random lanes identical to lane_one_ref;
  36 million solver cases (random + edge distances: just past reach, n* at a grid point) identical to the reference
  chain solve_linear_ref / solve_grip_ref / solve_faced_ref; 48 million bounds, none above the reach time.
  Full matches: 12 identical (seeds 150000401-406, league + arena, half with split minds) with the lane bound alone
  (5.0x Python per match); 12 more running with everything (seeds 150000411-416).
- Speed: 1.96 -> 0.78 ms a tick (one match alone; Python ~7.2 ms: about 9x per core). Remaining: support_spot 0.53 s
  of 2.33 (lanes 1.8 us), out_of_possession 0.66 s (def_pool::choose 0.30), on_ball 0.56 s (score_candidate 0.38),
  runs.judge 0.21 s, route_survival_many 0.22 s, build_candidates 0.14 s.
- build_prof.sh: the profiling build (cargo feature "prof") into pyd_prof/, stops when the build fails.
- Second batch (seeds 150000411-416, league + arena, half with split minds) with the bound everywhere above: 12 of 12
  IDENTICAL, 8.0-9.1x Python per match (six at a time).
- dribble_room / dribble_contest (on_ball): a man whose motion gap is surely >= the radius cannot change the room or
  add a challenger: skipped. Needs an UPPER bound of the time from rest: kinematics::still_reach_upper (with v = 0
  the solver's grid gap is exactly dist - top (L - S), so its first grid point <= 0 caps the result; the grip extra
  at speed 0 / angle 0 computed exactly). dribble_room 19.4 -> 3.9 us; on_ball_decision 2.5 -> 1.4 ms.
- lane_one_cut: lane_one with a monotone "give up" test after each race; support_spot gives up on a spot whose
  score already loses at the worst risk so far (only when every factor is >= 0). Races 884k -> 704k per 3,000 ticks.
- One match alone: 0.67 ms a tick (from 1.96 this morning; Python ~7.2: about 10.7x per core).
- Left (each exact, none big alone): the lane pre-pass (two hypots, ball travel, the bound and one exp per
  opponent: about a third of a lane); def_pool::choose (27 us: tables, core, held each 3-6 us); route_survival_many
  callers (best_pass_safety, Tables: allocation per call); build_candidates (0.7 ms a decision); the gk decision.
- 12:30: third batch (seeds 150000421-426, with the dribble skips): 12 of 12 IDENTICAL, 8.4-9.7x. Final batch with
  everything (lane give-up too; seeds 150000431-442, league + arena, half with split minds): 24 of 24 IDENTICAL,
  9.0-10.7x Python per match (six at a time). Today 60 full matches on the sped-up builds; 265 full matches identical
  in all since the port.

## 2026-11-30 afternoon: the arena, ladder and learner on the Rust engine

- Switch: FB_ARENA_RUST=1 in scratch/personal/night/arena.py (ladder.py and learn.py play through arena.play, so
  they inherit it; worker processes inherit the environment). arena.play builds and applies the sides in Python as
  before, then hands the state to fb_engine.Match("arena", ...) with every player's lens; the per-tick measures (xg,
  reach) are worked out by the same Python code from Match.glance() (tick, finished, ball owner and position, shots,
  directions). A Rust panic abandons the match like a Python exception did. Refused (fail loudly): ARENA_DET,
  ARENA_ENV, ARENA_KEEP (the Rust engine has the arena's game only).
- Rust side: judgement::Lens (the taste wrapper of drill/judge_params.py and the judgement mind's wrapper of arena.py,
  in that order after the dial) in GameState.lenses, applied in on_ball::set_utility (Python's only call of
  judgement.seen); Match.set_lens / glance; fb_engine.set_gene_range (mind.GENE_MIN / GENE_MAX are process-wide in
  Python and the arena widens them to 1/8 .. 8; the Rust mind now reads the same process-wide range).
- PORT BUG FOUND by the wide minds: on_ball's first touch under its physics multiplied the touches' context by
  FIRST_TIME_BIAS where Python uses FIRST_TOUCH_BIAS (on_ball.py 1658). Both are 1 for the engine's mind and for the
  split minds the earlier checks used, so 265 full matches could not see it; any mind moving either gene (league
  minds too) would have diverged. Fixed. Found with parity/debug_arena_lens.py (every seen / set_utility of one tick
  logged in both engines: fe.lens_log) after debug_arena_tick.py had cleared the scoring and the lens itself.
  Lesson: neutral genes hide wrong-constant slips; wide random minds (every gene off 1) are the test for them.
- Checks: parity/check_arena.py (tick by tick + arena.play both ways), parity/batch_arena.sh: 32 of 32 IDENTICAL
  (engine, taste, dial 25 and 0, judgement minds random / blind / inverted, wide random x 8 draws, wide extreme, the
  learned minds lineage1_full_gen24 and tb_scen1; home and away; default, 4-3-3 high press, 5-3-2 low block),
  8.2-11.3x Python per match. Before the fix: 6 of 26 differed (all wide minds).
- Regression after the fix: 12 more full matches (seeds 150000451-456, league + arena) IDENTICAL, 9.2-10.6x.
- End to end: ladder.py (process pool, 4 workers) with only=engine, dial 0, blind to both, taste per player; 4 matches
  each of 3,000 ticks, once without and once with FB_ARENA_RUST=1: 16 of 16 result rows identical; match CPU 417 s vs
  37.7 s (11x), wall 110 s vs 11 s. Usage: FB_ARENA_RUST=1 ./venv/Scripts/python.exe scratch/personal/night/learn.py ...
- Still open in 11.6: the league recorder; the user's decision RS-1.

## 2026-11-30 afternoon: the league recorder on the Rust engine

- Switch: FB_LEAGUE_RUST=1 in app/engine/personal/league.play_job -> app/engine/personal/rust_league.py. The match is
  built and the Recorder (personal/recorder.py, unchanged) attaches to the Python state as before; the Rust match
  plays; after every tick (1) what the Rust engine logged during it -- every carrier decision (`_decide`: the
  candidates as they stand after it, the one `_action_from` played) and every defender's choice (`def_pool.HOOK`) --
  goes to the Recorder in order (reclog.rs; Match.record / take_records), (2) the Python state is put in step from
  Match.frame() (clock, score, restart flags, the ball, every player's motion and touch, directions, team stats),
  (3) Recorder.after_tick. At full time the whole statistics come over. Trials snapshots (every 150 ticks) are a full
  Python state: state_io.load_into(the match's own state, rust.state()) -- the inverse of export.
  Refuses any FB_* switch other than the league's three, smooth pace / dice 2 / keyed luck, and PL_HALF_TICKS.
- Found while checking: Rust appends a first touch's clearing headers to the candidate list, Python keeps them apart
  (options += ...); the recorder sees Python's list, so a played clearing header is "not among the candidates" (-1).
  The record now keeps the candidates passed in (cs[..n0]) and a played index beyond them counts as none; the
  decision itself was already right.
- Checks: parity/check_league_rec.py + batch_league_rec.sh (a league made for the check in the scratchpad, never a
  real league; league.job_for jobs; half with random minds -- genes, place and moment parameters; each engine in a
  fresh process): 12 of 12 full matches IDENTICAL in every recorded array (frames, kicks, possessions, shots, goals,
  saves, blocks, decisions, spells, credits) and the summaries (score, statistics, credits by kind, xg), Python
  97-112 s against Rust 9-11 s of CPU a match. parity/check_load.py (load_into): 16 of 16 moments (ticks 150 to
  9,900, two matches, with and without minds) round trip identical, and Python playing 600 ticks on from the import
  identical to Python playing on from its own snapshot (each in its own process: module caches keyed by tick leak
  between two states played in one process).
- Before the league moves (RS-1): state_io.py is imported from fb_engine/parity by rust_league.py; it should move into
  the app (or the fb_engine package) with the league.
- Trials league (league.new_state(system="trials")): 4 of 4 full matches IDENTICAL, recordings, summaries and all 66
  snapshots of each (compared in canonical form; the pickles differ by a few kB of caches the form leaves out, which
  check_load.py shows do not change the play). Python 87-91 s, Rust 10-11 s of CPU a match.
- 11.6 now waits only for the user's decision RS-1 (when the league moves: FB_LEAGUE_RUST=1 in the league's process).

## 2026-11-30 late afternoon: the league switched to the Rust engine (the user: "switch the league to Rust")

- state_io.py moved into the app: app/engine/state_io.py. fb_engine/parity/state_io.py stays as a stand-in that IS
  the app's module (sys.modules), so every check's `import state_io` still works. rust_league.py and arena.py import
  it from the app.
- The league plays on Rust by default: rust_league.on() is true unless FB_LEAGUE_RUST=0 (play_job, run_headless.py,
  and the live server's other fixtures). Non-engine FB_* settings are allowed (FB_PERSONAL, FB_PERSONAL_DIR,
  FB_PERSONAL_WORKERS, FB_PERSONAL_PAGE, FB_TOURNEY_*, FB_MIND_STRICT, FB_ARENA_RUST); any engine switch is still refused.
  The user's own live match is ticked by the server in Python, as before.
- The league's evolution kept as in next37: next38's season-end variation drew from all 106 genes (the 23 through-ball
  and run genes of 11-28/29 too); a mind carrying one can no longer be loaded by next37 (mind.make refuses unknown
  genes). squads.league_genes() = the first 83 (LEAGUE_GENE_COUNT), used by squads.vary_contexts and
  league.season_end / trial_plan: 200 seeded variations hash the same in next37 and next38. Whether the new genes join
  the league's evolution is the user's decision.
- The league stays where it is (WS-FB_next37/backend/scratch/personal/league; 2.9 GB of records, C: too full to
  copy). Launchers in WS-FB_next38: league_headless.bat SEASONS [WORKERS] and league_live.bat (FB_PERSONAL_DIR and
  FB_PERSONAL_PAGE point at next37's league and built page; run_live.py takes FB_PERSONAL_PAGE).
- Check on a COPY of the real league (state.pkl of season 41, matchday 5, in the scratchpad): the matchday's 12
  fixtures with their own seeds and the real minds (361 of 528 players off the base), check_league_rec.py real=1:
  Rust against next38 Python 12 of 12 IDENTICAL, and against next37's own Python (run read-only with -P and
  PYTHONDONTWRITEBYTECODE) 12 of 12 IDENTICAL, every recorded array and summary. Python 68-89 s, Rust 8.3-10.1 s of
  CPU a match. run_headless.py on a copy (PL_MAX_MATCHDAYS=1, short matches): pool, records and saves work.
  arena check after the move: identical. Nothing in next37 was written.
- Later the same day, the user: "let the new genes join the league's evolution". squads.LEAGUE_GENE_COUNT = None:
  the league varies all 102 genes (106 minus the 4 inert), the 23 new ones included (about 21% of the moved values
  land on them). All of them act in the league's game (FB_THROUGH_CHANCE is on by default), and the Rust engine
  carries them (the random-mind checks drew from every parameter). From the first season end that varies one, the
  league can only be played from next38 (league_headless.bat / league_live.bat), not by next37's runners.
