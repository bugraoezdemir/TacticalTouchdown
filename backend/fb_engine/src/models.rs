//! The match state, field for field as app/engine/models.py (and the small classes of signals.py,
//! shot_stats.py, restart_runs.py, decisions/shape_call.py).  Names are kept as in Python so a ported
//! line reads like its original.  Loaded from and written back to Python by bridge.rs.

use crate::num::V2;
use crate::rng::Generator;
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BallState {
    Stationary,
    InPass,
    InShot,
    InDribble,
}

impl BallState {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "stationary" => BallState::Stationary,
            "in_pass" => BallState::InPass,
            "in_shot" => BallState::InShot,
            "in_dribble" => BallState::InDribble,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            BallState::Stationary => "stationary",
            BallState::InPass => "in_pass",
            BallState::InShot => "in_shot",
            BallState::InDribble => "in_dribble",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Ball {
    pub pos: V2,
    pub velocity: V2,
    pub state: BallState,
    pub owner_id: Option<i64>,
    pub last_toucher_team_id: Option<i64>,
    pub last_passer_id: Option<i64>,
    pub last_pass_tick: i64,
    pub last_dribbler_id: Option<i64>,
    pub last_shooter_id: Option<i64>,
    pub offside_suspects: Vec<i64>, // sorted (a frozenset in Python)
    pub intended_receiver_id: Option<i64>,
    pub dribble_meet: Option<V2>,
    pub dribble_meet_tick: i64,
    pub no_capture_id: Option<i64>,
    pub no_capture_until: i64,
    pub restart_taker_id: Option<i64>,
    pub restart_kind: Option<String>,
    pub struck_from: Option<V2>,
    pub pass_target: Option<V2>,
    pub struck_tick: i64,
    /// the struck velocity minus the meant one (models.py Ball.struck_error; perception.rs)
    pub struck_error: Option<V2>,
    pub height: f64,
    pub vz: f64,
    pub curl: f64,
    pub is_cross: bool,
    pub cross_team_id: Option<i64>,
    pub cross_tick: i64,
    pub shot_from_cross: bool,
    pub to_runner: bool,
}

impl Ball {
    pub fn ground(&mut self) {
        self.height = 0.0;
        self.vz = 0.0;
        self.curl = 0.0;
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RunwaySignal {
    pub sender_id: i64,
    pub target_pos: V2,
    pub emitted_tick: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AttackCall {
    pub sender_id: i64,
    pub team_id: i64,
    pub emitted_tick: i64,
    pub spot: Option<V2>,
    pub ahead: Option<f64>,
    pub arrived_tick: Option<i64>,
    pub best_gap: f64,
    pub best_tick: i64,
    pub via: Option<V2>,
    pub behind: Option<V2>,
}

/// Player.turn_aim: (kind, recipient, target, lofted, cross, tick).
#[derive(Clone, Debug, PartialEq)]
pub struct TurnAim {
    pub kind: String,
    pub recipient: Option<i64>,
    pub target: Option<V2>,
    pub lofted: bool,
    pub cross: bool,
    pub tick: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Position {
    GK,
    LD,
    CD,
    RD,
    LM,
    CM,
    RM,
    LF,
    CF,
    RF,
}

impl Position {
    pub fn parse(s: &str) -> Option<Self> {
        use Position::*;
        Some(match s {
            "GK" => GK, "LD" => LD, "CD" => CD, "RD" => RD, "LM" => LM, "CM" => CM, "RM" => RM, "LF" => LF,
            "CF" => CF, "RF" => RF,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        use Position::*;
        match self {
            GK => "GK", LD => "LD", CD => "CD", RD => "RD", LM => "LM", CM => "CM", RM => "RM", LF => "LF",
            CF => "CF", RF => "RF",
        }
    }
}

/// The per-player tactic biases (None = the team's setting), in models.Player's order.
pub const BIAS_NAMES: [&str; 20] = [
    "shoot", "pass", "dribble", "pressing", "roaming", "offensiveness", "direct", "one_two", "attack_call",
    "pass_range", "breadth", "compactness", "possession", "crossing", "lofted", "risk", "tempo", "press_aggression",
    "man_marking", "wing_attacks",
];

#[derive(Clone, Debug)]
pub struct Player {
    pub player_id: i64,
    pub team_id: i64,
    pub name: String,
    pub position: Position,
    pub tactical: String,
    pub pos: V2,
    pub velocity: V2,
    pub speed: f64,
    pub strength: f64,
    pub intelligence: f64,
    pub passing: f64,
    pub goalkeeping: f64,
    pub assigned_pos: V2,
    pub marking_target_id: Option<i64>,
    pub has_ball: bool,
    pub runway_signal: Option<RunwaySignal>,
    pub attack_call: Option<AttackCall>,
    pub join_cooldown_until: i64,
    pub shooting: f64,
    pub dribbling: f64,
    pub last_off_ball_target: Option<V2>,
    pub meet_target: Option<V2>,
    pub coming_to_strike: i64,
    pub leapt_at: i64,
    pub leap_y: f64,
    pub marking_id: Option<i64>,
    pub facing: Option<V2>,
    pub hold_ticks: i64,
    pub turn_aim: Option<TurnAim>,
    pub dribble_heading: Option<(V2, i64)>,
    pub prev_move_target: Option<V2>,
    pub first_touch_speed: f64,
    pub first_touch_velocity: Option<V2>,
    pub first_touch_height: f64,
    pub push_load: f64,
    /// how far he carries forward what he saw (perception.rs; models.py Player.anticipation)
    pub anticipation: f64,
    /// bias_<name> for BIAS_NAMES
    pub bias: [Option<f64>; 20],
    pub mind: Option<Arc<crate::mind::MindKind>>,
    /// mind._here's cache: the tick it was worked out for and the variant key (place, moment) of a split mind
    pub mind_at: i64,
    pub mind_key: Option<(i64, i64)>,
}

impl Player {
    pub fn bias(&self, name: &str) -> Option<f64> {
        BIAS_NAMES.iter().position(|n| *n == name).and_then(|i| self.bias[i])
    }
}

/// models.TeamTactics, in its order.
pub const TACTIC_NAMES: [&str; 22] = [
    "shoot", "pass_", "dribble", "pressing", "roaming", "offensiveness", "defensive_depth", "offensive_depth",
    "direct", "one_two", "attack_call", "pass_range", "breadth", "compactness", "possession", "crossing", "lofted",
    "risk", "tempo", "press_aggression", "man_marking", "wing_attacks",
];

#[derive(Clone, Debug)]
pub struct TeamTactics {
    /// the float sliders, TACTIC_NAMES order
    pub v: [f64; 22],
    pub formation: String,
    /// ((slot, x, y), ...)
    pub custom_slots: Vec<(i64, f64, f64)>,
    /// ((slot, dx, dy), ...)
    pub custom_runs: Vec<(i64, f64, f64)>,
}

impl TeamTactics {
    #[inline]
    pub fn get(&self, name: &str) -> f64 {
        self.v[TACTIC_NAMES.iter().position(|n| *n == name).expect("unknown tactic")]
    }
}

#[derive(Clone, Debug)]
pub struct Team {
    pub team_id: i64,
    pub name: String,
    /// indices into GameState.players, in the squad's order (slot = index here)
    pub players: Vec<usize>,
    pub direction: i64,
    pub tactics: TeamTactics,
    pub commit_ticks: i64,
    pub commit_from_x: f64,
    pub commit_rest: i64,
    pub mind: Option<Arc<crate::mind::MindKind>>,
    pub mind_at: i64,
    pub mind_key: Option<(i64, i64)>,
    pub in_possession: bool,
    pub won_tick: i64,
    pub lost_tick: i64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TeamStats {
    pub v: BTreeMap<String, i64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlayerStats {
    pub v: BTreeMap<String, i64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MatchStats {
    pub home: TeamStats,
    pub away: TeamStats,
    pub home_players: BTreeMap<i64, PlayerStats>,
    pub away_players: BTreeMap<i64, PlayerStats>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatchEvent {
    pub kind: String,
    pub tick: i64,
    pub team_id: Option<i64>,
    pub team_name: String,
    pub player_name: Option<String>,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShotWatch {
    pub shooter_id: i64,
    pub team_id: i64,
    pub tick: i64,
    pub predicted_on: bool,
    pub score: (i64, i64),
    pub deflected: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RestartSetup {
    pub kind: String,
    pub team_id: i64,
    pub taker_id: i64,
    pub spot: V2,
    pub started_tick: i64,
    pub goal_x: Option<f64>,
    pub ready_tick: Option<i64>,
    pub arrived_tick: Option<i64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShapeCall {
    pub caller_id: i64,
    pub made_tick: i64,
    pub heard_tick: i64,
    pub ball: V2,
    pub line: f64,
    pub back: f64,
    pub length: f64,
    pub across: f64,
    pub width: f64,
    pub centre_y: f64,
    pub outlet_id: Option<i64>,
    pub previous: Option<Box<ShapeCall>>,
    pub narrow: f64,
}

/// GameState.pending_places: ({player_id: pos}, ball pos).
#[derive(Clone, Debug, PartialEq)]
pub struct PendingPlaces {
    pub places: Vec<(i64, V2)>, // in the dict's order
    pub ball: V2,
}

/// GameState.dead_ball_motion: (velocity, height, vz).
#[derive(Clone, Debug, PartialEq)]
pub struct DeadBallMotion {
    pub velocity: V2,
    pub height: f64,
    pub vz: f64,
}

#[derive(Clone, Debug)]
pub struct GameState {
    pub tick: i64,
    pub ball: Ball,
    /// every player, home squad first then away, in their squads' order (= GameState.all_players())
    pub players: Vec<Player>,
    pub home: Team,
    pub away: Team,
    pub match_id: String,
    pub half: i64,
    pub first_kickoff_team_id: Option<i64>,
    pub finished: bool,
    pub rng: Generator,
    /// the entropy state.rng was seeded with (for keyed luck)
    pub rng_entropy: Vec<u128>,
    pub restart_pause: i64,
    pub kickoff_pending: bool,
    pub pending_places: Option<PendingPlaces>,
    pub pending_places_at: i64,
    pub dead_ball_motion: Option<DeadBallMotion>,
    pub gk_hold_ticks: i64,
    pub restart_setup: Option<RestartSetup>,
    pub possession_team_id: Option<i64>,
    pub restart_waits: Vec<(String, i64, bool)>,
    /// the rules of 2026-12-02 (models.py GameState.rules_restart / rules_end / half_over)
    pub rules_restart: bool,
    pub rules_end: bool,
    pub half_over: i64,
    /// one pass formula (models.py GameState.one_pass, 2026-12-03 evening; on_ball.rs score)
    pub one_pass: bool,
    /// headers, volleys and the keeper's high ball (models.py GameState.aerial, 2026-12-03 night)
    pub aerial: bool,
    /// the new pass decision (models.py GameState.pass_race, 2026-12-05/06, Workplan 10.30; on_ball.rs pass_race)
    pub pass_race: bool,
    /// the side that plays the old pass decision when pass_race is on (team id; 0 = none): the yardstick (2026-12-06)
    pub pass_race_old_team: i64,
    /// the posts and the bar stop the ball (models.py GameState.woodwork, 2026-12-08; physics.rs woodwork)
    pub woodwork: bool,
    /// reaction time (perception.rs; models.py GameState.reaction / seen)
    pub reaction: bool,
    pub seen: Vec<crate::perception::Seen>,
    /// the delays in ticks (models.py GameState.react_player_ticks / react_ball_ticks)
    pub react_player_ticks: usize,
    pub react_ball_ticks: usize,
    pub push_intents: Vec<(i64, i64)>,
    pub training: bool,
    pub home_score: i64,
    pub away_score: i64,
    pub stats: MatchStats,
    pub events: Vec<MatchEvent>,
    pub shape_calls: Vec<(i64, ShapeCall)>,
    pub shape_calls_waiting: Vec<(i64, ShapeCall)>,
    pub shot_watch: Option<ShotWatch>,
    pub tiebreak_rank: Option<Vec<(i64, i64)>>,
    pub ball_prev_pos: Option<V2>,
    /// mind.BALL: where the ball was at the start of this tick (mind.begin_tick); not part of the canonical form
    pub mind_ball: Option<V2>,
    /// the arena's lenses on judgement (judgement::Lens) by player id; none in the league; not part of the canonical form
    pub lenses: std::sync::Arc<std::collections::HashMap<i64, crate::judgement::Lens>>,
}

impl GameState {
    #[inline]
    pub fn idx(&self, player_id: i64) -> Option<usize> {
        // ids are 1..22 in the factory, but do not rely on it
        self.players.iter().position(|p| p.player_id == player_id)
    }
    #[inline]
    pub fn get_player(&self, player_id: i64) -> Option<&Player> {
        self.idx(player_id).map(|i| &self.players[i])
    }
    pub fn team(&self, team_id: i64) -> &Team {
        if self.home.team_id == team_id {
            &self.home
        } else {
            &self.away
        }
    }
    pub fn team_mut(&mut self, team_id: i64) -> &mut Team {
        if self.home.team_id == team_id {
            &mut self.home
        } else {
            &mut self.away
        }
    }
}

impl GameState {
    /// GameState.add_event: the rolling log keeps the last 40.
    pub fn add_event(&mut self, kind: &str, team_id: Option<i64>, player_name: Option<String>, detail: String) {
        let team_name = match team_id {
            Some(t) => self.team(t).name.clone(),
            None => String::new(),
        };
        self.events.push(MatchEvent { kind: kind.to_string(), tick: self.tick, team_id, team_name, player_name, detail });
        if self.events.len() > 40 {
            let cut = self.events.len() - 40;
            self.events.drain(..cut);
        }
    }
    /// state.stats.side(state, team_id).<field> += 1
    pub fn side_inc(&mut self, team_id: i64, field: &str) {
        let s = if team_id == self.home.team_id { &mut self.stats.home } else { &mut self.stats.away };
        *s.v.get_mut(field).unwrap_or_else(|| panic!("TeamStats has no {field}")) += 1;
    }
    /// state.stats.player(state, player).<field> += 1 (keyed by squad slot = his index in his team's list, -1 if none)
    pub fn player_inc(&mut self, idx: usize, field: &str) {
        let tid = self.players[idx].team_id;
        let home = tid == self.home.team_id;
        let team = if home { &self.home } else { &self.away };
        let slot = team.players.iter().position(|&k| k == idx).map(|s| s as i64).unwrap_or(-1);
        let bucket = if home { &mut self.stats.home_players } else { &mut self.stats.away_players };
        let ps = bucket.entry(slot).or_insert_with(PlayerStats::fresh);
        *ps.v.get_mut(field).unwrap_or_else(|| panic!("PlayerStats has no {field}")) += 1;
    }
    /// The players of a side, as indices into `players`, in squad order.
    pub fn squad(&self, team_id: i64) -> Vec<usize> {
        self.team(team_id).players.clone()
    }
    pub fn other_team_id_of(&self, team_id: i64) -> i64 {
        if team_id == self.home.team_id { self.away.team_id } else { self.home.team_id }
    }
}

impl PlayerStats {
    /// A fresh PlayerStats() (every counter of models.PlayerStats at 0).
    pub fn fresh() -> Self {
        let mut v = std::collections::BTreeMap::new();
        for k in ["passes", "passes_completed", "passes_intercepted", "dribbles", "dribbles_lost", "shots",
                  "shots_on_target", "goals", "touches", "offsides"] {
            v.insert(k.to_string(), 0);
        }
        PlayerStats { v }
    }
}

impl GameState {
    /// state.stats.player(state, player): his counters, created on first use (a side effect Python has too).
    pub fn player_stats_entry(&mut self, idx: usize) {
        let tid = self.players[idx].team_id;
        let home = tid == self.home.team_id;
        let team = if home { &self.home } else { &self.away };
        let slot = team.players.iter().position(|&k| k == idx).map(|s| s as i64).unwrap_or(-1);
        let bucket = if home { &mut self.stats.home_players } else { &mut self.stats.away_players };
        bucket.entry(slot).or_insert_with(PlayerStats::fresh);
    }
}
