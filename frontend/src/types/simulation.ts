export interface BallDTO {
  pos: [number, number];
  velocity: [number, number];
  state: "stationary" | "in_pass" | "in_shot" | "in_dribble";
  owner_id: number | null;
  last_toucher_team_id: number | null;
  height?: number; // m above the pitch
}

export interface PlayerDTO {
  player_id: number;
  team_id: number;
  name: string;
  position: string;
  tactical: string;
  pos: [number, number];
  velocity: [number, number];
  facing?: [number, number] | null; // unit vector: where his body faces
  speed: number;
  strength: number;
  intelligence: number;
  passing: number;
  goalkeeping: number;
  shooting: number;
  dribbling: number;
  bias_shoot: number | null;
  bias_pass: number | null;
  bias_dribble: number | null;
  bias_pressing: number | null;
  bias_roaming: number | null;
  bias_offensiveness: number | null;
  bias_direct: number | null;
  bias_one_two: number | null;
  bias_attack_call: number | null;
  bias_pass_range: number | null;
  bias_breadth: number | null;
  bias_compactness: number | null;
  bias_possession: number | null;
  bias_crossing?: number | null;
  bias_lofted?: number | null;
  bias_risk?: number | null;
  bias_tempo?: number | null;
  bias_press_aggression?: number | null;
  bias_man_marking?: number | null;
  bias_wing_attacks?: number | null;
  assigned_pos: [number, number];
  marking_target_id: number | null;
  has_ball: boolean;
  runway_signal_target: [number, number] | null;
  runway_signal_sender_id: number | null;
}

export interface TeamTacticsDTO {
  shoot: number;
  pass_: number;
  dribble: number;
  pressing: number;
  roaming: number;
  offensiveness: number;
  direct: number;
  one_two: number;
  attack_call: number;
  pass_range: number;
  breadth: number;
  compactness: number;
  possession: number;
  crossing: number;
  lofted: number;
  risk: number;
  tempo: number;
  press_aggression: number;
  man_marking: number;
  wing_attacks: number;
  defensive_depth: number;
  offensive_depth: number;
  formation: string;
  /** Slots the user has moved: [slot, x, y] in formation coordinates. */
  custom_slots?: number[][];
  custom_runs?: number[][];
}

/** What a side wears: "#rrggbb" colours; the trim shows as a ring ("plain"),
 *  a band down the middle ("stripe") or half the shirt ("halves"). */
export interface KitDTO {
  shirt: string;
  trim: string;
  pattern: "plain" | "stripe" | "halves" | string;
}

export interface TeamDTO {
  team_id: number;
  name: string;
  players: PlayerDTO[];
  direction: number;
  tactics: TeamTacticsDTO;
  kit?: KitDTO;
}

/** Sliders are a relative bias, not a probability: they need not sum to
 *  anything, and the engine clamps each to [0.5, 2.0]. */
export interface TacticsUpdate {
  team_id: number;
  shoot?: number;
  pass_?: number;
  dribble?: number;
  pressing?: number;
  roaming?: number;
  offensiveness?: number;
  direct?: number;
  one_two?: number;
  attack_call?: number;
  pass_range?: number;
  breadth?: number;
  compactness?: number;
  possession?: number;
  crossing?: number;
  lofted?: number;
  risk?: number;
  tempo?: number;
  press_aggression?: number;
  man_marking?: number;
  wing_attacks?: number;
  defensive_depth?: number;
  offensive_depth?: number;
  formation?: string;
  players?: {
    player_id: number;
    bias_shoot: number | null;
    bias_pass: number | null;
    bias_dribble: number | null;
    bias_pressing: number | null;
  bias_roaming: number | null;
  bias_offensiveness: number | null;
  bias_direct: number | null;
  bias_one_two: number | null;
  bias_attack_call: number | null;
  bias_pass_range: number | null;
  bias_breadth: number | null;
  bias_compactness: number | null;
  bias_possession: number | null;
  bias_crossing?: number | null;
  bias_lofted?: number | null;
  bias_risk?: number | null;
  bias_tempo?: number | null;
  bias_press_aggression?: number | null;
  bias_man_marking?: number | null;
  bias_wing_attacks?: number | null;
  }[];
}

export const FORMATIONS = [
  "4-4-2",
  "4-3-3",
  "4-2-3-1",
  "3-5-2",
  "5-3-2",
  "4-1-4-1",
  "4-4-1-1",
  "4-1-2-1-2",
  "4-3-2-1",
  "3-4-3",
  "3-4-1-2",
  "4-5-1",
  "4-2-2-2",
  "5-4-1",
] as const;

export interface TeamStatsDTO {
  possession_ticks: number;
  passes: number;
  passes_completed: number;
  shots: number;
  shots_on_target: number;
  goals: number;
  corners: number;
  throw_ins: number;
  goal_kicks: number;
  saves: number;
  crosses?: number;
  crosses_completed?: number;
  /** The possession ticks by where the ball was, from this side's view. */
  possession_own_half_ticks?: number;
  possession_opp_half_ticks?: number;
  possession_final_third_ticks?: number;
  /** The other side's passes this side cut out. */
  interceptions?: number;
  /** By what happened to the shot: on target + blocked + off target = shots. */
  shots_blocked?: number;
  shots_off_target?: number;
  offsides?: number;
}

export interface PlayerStatsDTO {
  slot: number;
  name: string;
  position: string;
  passes: number;
  passes_completed: number;
  passes_intercepted: number;
  dribbles: number;
  dribbles_lost: number;
  shots: number;
  shots_on_target: number;
  goals: number;
  touches: number;
}

export interface MatchStatsDTO {
  home: TeamStatsDTO;
  away: TeamStatsDTO;
  home_players: PlayerStatsDTO[];
  away_players: PlayerStatsDTO[];
}

export interface MatchEventDTO {
  kind: "goal" | "throw_in" | "corner" | "goal_kick" | "kickoff";
  tick: number;
  team_id: number | null;
  team_name: string;
  player_name: string | null;
  detail: string;
}

export interface GameStateDTO {
  tick: number;
  ball: BallDTO;
  home_team: TeamDTO;
  away_team: TeamDTO;
  match_id: string;
  half: number;
  finished: boolean;
  clock_minute: number;
  clock_second: number;
  home_score: number;
  away_score: number;
  restart_pause: number;
  restart_setup?: string | null;
  events: MatchEventDTO[];
  stats: MatchStatsDTO;
  /** Every tick of a batched /tick request: [ball x, y, height, owner id (-1
   *  for none), home score, away score, then x, y of each player in
   *  `frame_order`]. Empty for other responses. */
  frames?: number[][];
  frame_order?: number[];
}

// -- Tournament ---------------------------------------------------------------

/** One squad slot's stored overrides. Slot, not player_id: ids are rebuilt for
 *  every fixture, so only the formation slot is stable across matches. */
export interface TournamentPlayerBias {
  slot: number;
  bias_shoot: number | null;
  bias_pass: number | null;
  bias_dribble: number | null;
  bias_pressing: number | null;
  bias_roaming: number | null;
  bias_offensiveness: number | null;
  bias_direct: number | null;
  bias_one_two: number | null;
  bias_attack_call: number | null;
  bias_pass_range: number | null;
  bias_breadth: number | null;
  bias_compactness: number | null;
  bias_possession: number | null;
  bias_crossing?: number | null;
  bias_lofted?: number | null;
  bias_risk?: number | null;
  bias_tempo?: number | null;
  bias_press_aggression?: number | null;
  bias_man_marking?: number | null;
  bias_wing_attacks?: number | null;
}

/** One of a team's eleven as a match would field them. Attributes are 0-100;
 *  x, y is the kick-off station in metres, attacking to the right. */
export interface SquadPlayer {
  slot: number;
  position: string;
  speed: number;
  strength: number;
  intelligence: number;
  passing: number;
  shooting: number;
  dribbling: number;
  goalkeeping: number;
  x: number;
  y: number;
  /** Where the formation itself would put him, and whether he was moved. */
  default_x?: number;
  default_y?: number;
  moved?: boolean;
  /** His run arrow, metres from x, y (attacking right); absent = no arrow. */
  run_dx?: number | null;
  run_dy?: number | null;
  /** Stored per-player slider overrides, by slider key (e.g. "shoot"). */
  overrides: Record<string, number>;
  /** Personal minds: his name, role and current rating (this season so far, else the last). */
  name?: string;
  role?: string;
  rating?: number | null;
}

export interface TournamentTeam {
  team_id: number;
  name: string;
  is_user: boolean;
  preset_name: string;
  tactics: TeamTacticsDTO;
  player_biases: TournamentPlayerBias[];
  kit: KitDTO;
  /** 1 = League 1, the top. */
  division: number;
  /** The league of every season so far, current one last. */
  division_history: number[];
  /** Its frozen mind and its present tactics, in a few words and in full. */
  mind_label?: string;
  mind_how?: string;
  tactics_label?: string;
  tactics_how?: string;
  /** The eleven, in formation slot order. */
  squad?: SquadPlayer[];
}

export interface Fixture {
  matchday: number;
  home_id: number;
  away_id: number;
  home_name: string;
  away_name: string;
  played: boolean;
  home_goals: number;
  away_goals: number;
  involves_user: boolean;
  division: number;
  /** Present once played. Headless matches keep theirs here too — their
   *  GameState is gone, so this is the only surviving record. */
  stats: MatchStatsDTO | null;
  /** True while this fixture is simulating; its goals are the running score. */
  live: boolean;
}

export interface SimJob {
  running: boolean;
  matchday: number;
  done: number;
  total: number;
  error: string | null;
}

export interface TableRow {
  position: number;
  team_id: number;
  name: string;
  played: number;
  won: number;
  drawn: number;
  lost: number;
  goals_for: number;
  goals_against: number;
  goal_difference: number;
  points: number;
  is_user: boolean;
}

export interface Tournament {
  seed: number;
  user_team_id: number;
  matchdays: number;
  current_matchday: number;
  finished: boolean;
  teams: TournamentTeam[];
  fixtures: Fixture[];
  /** The user's league. */
  table: TableRow[];
  user_match_pending: boolean;
  /** The user's league match is loaded and not over (task 6.20): the Match page adopts it. */
  user_match_live?: boolean;
  sim_job: SimJob | null;
  /** Personal minds: on in this league; every player's current rating by name. */
  personal?: boolean;
  /** The training ladder (FB_LADDER=1): learning minds; the table against the engine at /tournament/ladder. */
  ladder?: boolean;
  /** The ladder's judgement against the engine runs in this game (development games only, v0.1.0). */
  yardstick?: boolean;
  window_open?: boolean;
  window_day?: number | null;
  window_days?: number | null;
  window_done?: boolean;
  player_ratings?: Record<string, number>;
  /** The ladder's strategy functions (2026-12-03): what each club is rewarded for besides the result. */
  strategy?: Strategy | null;
  season: number;
  divisions: Division[];
  /** Finished seasons, newest first. */
  history: SeasonRecord[];
}

export interface Division {
  division: number;
  name: string;
  table: TableRow[];
}

export interface SliderChange {
  team_id: number;
  name: string;
  slider: string;
  old: number;
  new: number;
  /** What was done to the side: "varied", "crossed with Rostock", ... */
  kind?: string;
}

export interface SeasonRecord {
  season: number;
  divisions: Division[];
  promoted: number[];
  relegated: number[];
  changes: SliderChange[];
}

/** The training ladder's strategy functions: weights per part, each club's own. */
export interface Strategy {
  /** False when this game learns from the result alone (the weights are kept but unused). */
  enabled: boolean;
  /** The strategy's weight beside the result's 1. */
  share: number;
  /** Part name -> what it measures. */
  parts: Record<string, string>;
  /** Preset name -> weights. */
  presets: Record<string, Record<string, number>>;
  max_weight: number;
  /** Team id -> weights ({} = the result alone). */
  clubs: Record<string, Record<string, number>>;
}
