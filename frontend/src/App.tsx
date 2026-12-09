import { useCallback, useEffect, useRef, useState } from "react";
import { Pitch } from "./components/Pitch";
import { StatsTable } from "./components/StatsTable";
import { TacticsPanel } from "./components/TacticsPanel";
import { TournamentPanel } from "./components/TournamentPanel";
import { MatchesTab } from "./components/MatchesTab";
import { ProfilesTab } from "./components/ProfilesTab";
import { TeamTab } from "./components/TeamTab";
import { EvolutionTab } from "./components/EvolutionTab";
import { LadderTab } from "./components/LadderTab";
import { PlayersTab } from "./components/PlayersTab";
import { TransfersTab } from "./components/TransfersTab";
import { WindowReport } from "./components/WindowReport";
import { MatchBar } from "./components/MatchBar";
import { PlayerPage } from "./components/PlayerPage";
import { ClubPage } from "./components/ClubPage";
import { Club, Player, RosterProvider } from "./links";
import { useSimulation } from "./hooks/useSimulation";
import { useTournament } from "./hooks/useTournament";
import { engineLoaded, engineNotice, IN_BROWSER } from "./api";
import "./App.css";
import type { KitDTO } from "./types/simulation";
import type { CSSProperties } from "react";

// Multiples of REAL time: 1x is 30 engine ticks a second, a match minute per
// minute. (These were delays between ticks, added on top of the engine and the
// redraw, so "2x" actually played at about 0.4x.) Max runs as fast as the
// engine can; a speed the engine cannot keep up with plays at that limit.
/** The two sides' colours as CSS variables, for the dots and bars that mark
 *  home and away outside the pitch (App.css falls back to blue and red). */
function kitVars(home?: KitDTO, away?: KitDTO): CSSProperties {
  const vars: Record<string, string> = {};
  if (home) { vars["--home-shirt"] = home.shirt; vars["--home-trim"] = home.trim; }
  if (away) { vars["--away-shirt"] = away.shirt; vars["--away-trim"] = away.trim; }
  return vars as CSSProperties;
}

const SPEEDS = [
  { label: "0.5×", factor: 0.5 },
  { label: "1×",   factor: 1 },
  { label: "1.5×", factor: 1.5 },
  { label: "2×",   factor: 2 },
  { label: "4×",   factor: 4 },
  { label: "Max",  factor: Infinity },
];

type Tab = "match" | "tournament" | "team" | "profiles" | "matches" | "evolution" | "ladder" | "players" | "transfers"
  | "player" | "club";

/** The menu (2026-12-08; the user: "tab based graphics feel like a website rather than game. A more modern
 *  navigation?"): a side rail as in a manager game, grouped by what the page is about, with the club's card on top. */
const TITLES: Record<Tab, string> = {
  match: "Match", tournament: "Season", team: "Team", players: "Players", transfers: "Transfers",
  matches: "Fixtures & results", profiles: "Clubs", evolution: "Evolution", ladder: "Against the engine",
  player: "Player", club: "Club",
};

const ICONS: Record<Tab, string> = {
  // 24 x 24 outline paths
  match: "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18zM12 7l4 3-1.5 4.5h-5L8 10z",
  tournament: "M7 4h10v4a5 5 0 0 1-10 0zM4 5h3v2a3 3 0 0 1-3-2zM20 5h-3v2a3 3 0 0 0 3-2zM12 13v4M8 20h8M9 17h6",
  team: "M8 4l-4 3 2 4 2-1v10h8V10l2 1 2-4-4-3h-2a2 2 0 0 1-4 0z",
  players: "M12 4a4 4 0 1 0 0 8a4 4 0 1 0 0-8zM4 21a8 8 0 0 1 16 0",
  transfers: "M4 8h13l-3-3M20 16H7l3 3",
  matches: "M4 6h16v14H4zM4 10h16M9 3v5M15 3v5",
  profiles: "M4 20V9l8-5 8 5v11zM9 20v-6h6v6",
  evolution: "M4 18l5-6 4 3 7-9M15 6h5v5",
  ladder: "M4 20h16M7 20V11M12 20V6M17 20v-6",
  player: "M12 4a4 4 0 1 0 0 8a4 4 0 1 0 0-8zM4 21a8 8 0 0 1 16 0",
  club: "M4 20V9l8-5 8 5v11zM9 20v-6h6v6",
};

/** The page named in the address (#transfers ...), else the season in the browser game and the match otherwise. */
function fromHash(): Tab {
  // a page of its own carries its address after the name: #player/<club>/<id>, #club/<club> (task 6.17)
  const h = window.location.hash.slice(1).split("/")[0] as Tab;
  return h in TITLES ? h : IN_BROWSER ? "tournament" : "match";
}

function Icon({ tab }: { tab: Tab }) {
  return (
    <svg className="rail-icon" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor"
      strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={ICONS[tab]} />
    </svg>
  );
}

export default function App() {
  // The page is in the address (#transfers ...): back and forward move between pages, a reload keeps the page.
  const [tab, setTabState] = useState<Tab>(fromHash);
  const [route, setRoute] = useState(window.location.hash);
  const setTab = (t: Tab) => {
    if (window.location.hash.slice(1) !== t) window.history.pushState(null, "", `#${t}`);
    setTabState(t);
    setRoute(`#${t}`);
  };
  useEffect(() => {
    const onHash = () => {
      setTabState(fromHash());
      setRoute(window.location.hash);
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", onHash);
    window.addEventListener("popstate", onHash);
    return () => {
      window.removeEventListener("hashchange", onHash);
      window.removeEventListener("popstate", onHash);
    };
  }, []);
  const [speedIdx, setSpeedIdx] = useState(1);
  const [engineLoading, setEngineLoading] = useState(IN_BROWSER);
  const [notice, setNotice] = useState("");
  useEffect(() => {
    void engineLoaded.finally(() => {
      setEngineLoading(false);
      setNotice(engineNotice());
    });
  }, []);
  const speed = SPEEDS[speedIdx].factor;

  const {
    state, playback, status, homeGoals, awayGoals, error, log, banner,
    start, pause, reset, updateTactics, loadServerMatch,
  } = useSimulation(speed);

  const {
    tournament, busy: tBusy, error: tError, checked: tChecked,
    create: createTournament, clear: clearTournament, newGame, startMatch, finishMatch, advance,
    nextSeason, nextDay, setTeamTactics, setTeamStrategy, refresh: refreshTournament,
  } = useTournament();

  // A Match-tab change to the user's side is stored by the engine at once, so
  // the pages that show the season re-read it when they open.
  useEffect(() => {
    if (tab === "team" || tab === "tournament") void refreshTournament();
  }, [tab, refreshTournament]);

  // A tournament match is over when the ENGINE says so, and the result is
  // recorded automatically rather than on a button: that is what stops a
  // losing position from being abandoned, and it is where the user's tactics
  // are written back to their team for the rest of the season.
  //
  // In an effect, not in render: calling finishMatch() during render would fire
  // on every re-render and post the same result repeatedly.
  const matchFinished = state?.finished === true;
  const awaitingResult = tournament?.user_match_pending === true;
  // Once per match. On the next matchday the last match is still the finished
  // one on show while a new one is pending, which read as "record this result"
  // again and again until the user could press nothing.
  const leagueMatchLive = useRef(false);
  useEffect(() => {
    if (matchFinished && awaitingResult && !tBusy && leagueMatchLive.current) {
      leagueMatchLive.current = false;
      void finishMatch();
    }
  }, [matchFinished, awaitingResult, tBusy, finishMatch]);

  // Task 6.20 (the user: "the game opens with a home vs away match. This is confusing to a gamer, who would expect
  // his first match instead"): with a season under way the Match page shows the user's own match. leagueShown: a
  // league match of his is on the page (live or over); until then the page loads it by itself.
  const [leagueShown, setLeagueShown] = useState(false);
  const loadingMatch = useRef(false);
  const playMyMatch = useCallback(async () => {
    const next = await startMatch();
    if (next) {
      await loadServerMatch();
      leagueMatchLive.current = true;
      setLeagueShown(true);
    }
    return next;
  }, [startMatch, loadServerMatch]);
  useEffect(() => {
    if (tab !== "match" || !tournament || tBusy || leagueShown || loadingMatch.current) return;
    if (tournament.window_open || tournament.finished) return;
    if (tournament.user_match_live) {               // loaded already (a reload of the page): adopt it
      loadingMatch.current = true;
      void loadServerMatch().then(() => {
        leagueMatchLive.current = true;
        setLeagueShown(true);
      }).finally(() => { loadingMatch.current = false; });
    } else if (tournament.user_match_pending
      // not while the last matchday is still training (its games run behind the user's match on this one's)
      && !(tournament.sim_job?.running && tournament.sim_job.matchday !== tournament.current_matchday)) {
      loadingMatch.current = true;
      void playMyMatch().finally(() => { loadingMatch.current = false; });
    }
  }, [tab, tournament, tBusy, leagueShown, loadServerMatch, playMyMatch]);
  // A game kept from before opens on its match; before the first game, the start screen (the Season page).
  const openedOnce = useRef(false);
  useEffect(() => {
    if (openedOnce.current || !tChecked) return;
    openedOnce.current = true;
    if (tournament && !window.location.hash) setTabState("match");
  }, [tChecked, tournament]);

  function handleTeamTactic(
    teamId: number,
    action:
      | "shoot"
      | "pass_"
      | "dribble"
      | "pressing"
      | "roaming"
      | "offensiveness"
      | "direct"
      | "one_two"
      | "attack_call"
      | "pass_range"
      | "breadth"
      | "compactness"
      | "possession"
      | "crossing"
      | "lofted"
      | "risk"
      | "tempo"
      | "press_aggression"
      | "man_marking"
      | "wing_attacks"
      | "defensive_depth"
      | "offensive_depth",
    value: number,
  ) {
    updateTactics({ team_id: teamId, [action]: value });
  }

  // Formation is a string, so it needs its own handler rather than widening the
  // numeric one -- a shared computed-key spread would lose type safety.
  function handleFormationChange(teamId: number, formation: string) {
    updateTactics({ team_id: teamId, formation });
  }

  function handlePlayerTactic(
    teamId: number,
    playerId: number,
    field:
      | "bias_shoot"
      | "bias_pass"
      | "bias_dribble"
      | "bias_pressing"
      | "bias_roaming"
      | "bias_offensiveness"
      | "bias_direct"
      | "bias_one_two"
      | "bias_attack_call"
      | "bias_pass_range"
      | "bias_breadth"
      | "bias_compactness"
      | "bias_possession"
      | "bias_crossing"
      | "bias_lofted"
      | "bias_risk"
      | "bias_tempo"
      | "bias_press_aggression"
      | "bias_man_marking"
      | "bias_wing_attacks",
    value: number | null,
  ) {
    const team = teamId === state?.home_team.team_id
      ? state?.home_team
      : state?.away_team;
    const player = team?.players.find((p) => p.player_id === playerId);
    if (!player) return;
    updateTactics({
      team_id: teamId,
      players: [{
        player_id: playerId,
        bias_shoot: field === "bias_shoot" ? value : player.bias_shoot,
        bias_pass: field === "bias_pass" ? value : player.bias_pass,
        bias_dribble: field === "bias_dribble" ? value : player.bias_dribble,
        bias_pressing:
          field === "bias_pressing" ? value : player.bias_pressing,
        bias_roaming:
          field === "bias_roaming" ? value : player.bias_roaming,
        bias_offensiveness:
          field === "bias_offensiveness" ? value : player.bias_offensiveness,
        bias_direct:
          field === "bias_direct" ? value : player.bias_direct,
        bias_one_two:
          field === "bias_one_two" ? value : player.bias_one_two,
        bias_attack_call:
          field === "bias_attack_call" ? value : player.bias_attack_call,
        // Every override must be sent: the backend sets each field from this
        // entry, so one left out is reset to the team value -- editing one
        // slider used to wipe a player's pass range, breadth and compactness.
        bias_pass_range:
          field === "bias_pass_range" ? value : player.bias_pass_range,
        bias_breadth:
          field === "bias_breadth" ? value : player.bias_breadth,
        bias_compactness:
          field === "bias_compactness" ? value : player.bias_compactness,
        bias_possession:
          field === "bias_possession" ? value : player.bias_possession,
        bias_crossing:
          field === "bias_crossing" ? value : player.bias_crossing,
        bias_lofted:
          field === "bias_lofted" ? value : player.bias_lofted,
        bias_risk:
          field === "bias_risk" ? value : player.bias_risk,
        bias_tempo:
          field === "bias_tempo" ? value : player.bias_tempo,
        bias_press_aggression:
          field === "bias_press_aggression" ? value : player.bias_press_aggression,
        bias_man_marking:
          field === "bias_man_marking" ? value : player.bias_man_marking,
        bias_wing_attacks:
          field === "bias_wing_attacks" ? value : player.bias_wing_attacks,
      }],
    });
  }

  const isRunning = status === "running";

  function handlePlayPause() {
    if (isRunning) pause();
    else start();
  }

  const ball = state?.ball;

  const ownerName = (() => {
    if (!state || ball?.owner_id == null) return "—";
    const all = [...state.home_team.players, ...state.away_team.players];
    const p = all.find((p) => p.player_id === ball.owner_id);
    if (!p) return "—";
    // Personal minds: his name, position and current rating, e.g. "Lukas Weber, CM (+0.80)".
    const rating = tournament?.player_ratings?.[p.name];
    const rated = rating === undefined ? "" : ` (${rating >= 0 ? "+" : ""}${rating.toFixed(2)})`;
    const where = tournament?.personal || tournament?.ladder ? `, ${p.position}${rated}` : "";
    return <>{p.team_id === state.home_team.team_id ? "🔵" : "🔴"} <Player name={p.name} />{where}</>;
  })();
  // the page of a player or a club (task 6.17): #player/<club>/<id>, #club/<club>
  const routeArgs = route.slice(1).split("/").slice(1).map((x) => Number(x));

  const userTeam = tournament?.teams.find((t) => t.team_id === tournament.user_team_id);
  const place = (() => {
    const div = tournament?.divisions.find((d) => d.division === userTeam?.division);
    const k = div?.table.findIndex((r) => r.is_user) ?? -1;
    return k >= 0 ? k + 1 : null;
  })();
  const groups: { label: string; items: { tab: Tab; badge?: string }[] }[] = [
    { label: "Play", items: [{ tab: "match", badge: tournament?.user_match_pending ? "next" : undefined },
      { tab: "tournament" }] },
    { label: "Club", items: [{ tab: "team" },
      ...(tournament?.ladder ? [{ tab: "players" as Tab },
        { tab: "transfers" as Tab, badge: tournament?.window_open ? "open" : undefined }] : [])] },
    { label: "League", items: [{ tab: "matches" }, { tab: "profiles" },
      ...(tournament?.personal ? [{ tab: "evolution" as Tab }] : []),
      ...(tournament?.ladder && tournament?.yardstick ? [{ tab: "ladder" as Tab }] : [])] },
  ];

  return (
    <RosterProvider enabled={tournament?.ladder === true}
      version={`${tournament?.season}-${tournament?.current_matchday}-${tournament?.window_open}-${tournament?.window_day}-${tournament?.user_team_id}`}>
    <div className="shell" style={kitVars(state?.home_team.kit, state?.away_team.kit)}>
    <nav className="rail" aria-label="Menu">
      <div className="rail-brand"><span className="rail-ball">⚽</span> Football
        {import.meta.env.VITE_GAME_VERSION && <span className="rail-version">{import.meta.env.VITE_GAME_VERSION}</span>}
      </div>
      {tournament && userTeam && (
        <div className="rail-club">
          <div className="rail-club-name"><Club name={userTeam.name} /></div>
          <div className="rail-club-meta">
            {tournament.divisions.length > 1 ? `League ${userTeam.division} · ` : ""}Season {tournament.season}
          </div>
          {place !== null && <div className="rail-club-place"><b>{place}.</b> in the table</div>}
        </div>
      )}
      {groups.map((g) => (
        <div className="rail-group" key={g.label}>
          <div className="rail-label">{g.label}</div>
          {g.items.map((it) => (
            <button key={it.tab} type="button" className={tab === it.tab ? "rail-item active" : "rail-item"}
              onClick={() => setTab(it.tab)} aria-current={tab === it.tab ? "page" : undefined}>
              <Icon tab={it.tab} />
              <span className="rail-text">{TITLES[it.tab]}</span>
              {it.badge && <span className={`rail-badge ${it.badge}`}>{it.badge}</span>}
            </button>
          ))}
        </div>
      ))}
    </nav>
    <main className="app">
      <div className="hud">
        <h1>{TITLES[tab]}</h1>
        <div className="hud-meta">
          {tournament && userTeam && <span><Club name={userTeam.name} />{tournament.divisions.length > 1
            ? ` · League ${userTeam.division}` : ""} · Season {tournament.season} · Matchday{" "}
            {Math.min(tournament.current_matchday, tournament.matchdays)}/{tournament.matchdays}</span>}
          {tournament?.window_open && <span className="hud-chip">Transfer window{tournament.window_day ? `: day ${tournament.window_day} of ${tournament.window_days ?? 7}` : " open"}</span>}
        </div>
      </div>

      {engineLoading && <div className="engine-loading">Loading the game engine…</div>}
      {notice && <div className="error">{notice}</div>}
      {error && <div className="error">{error}</div>}
      {tError && <div className="error">{tError}</div>}

      {tab === "evolution" ? (
        <EvolutionTab season={tournament?.season ?? 0} />
      ) : tab === "transfers" ? (
        <TransfersTab season={tournament?.season ?? 0} windowOpen={tournament?.window_open ?? false} day={tournament?.window_day}
          onChange={() => void refreshTournament()} />
      ) : tab === "players" ? (
        <PlayersTab season={tournament?.season ?? 0} matchday={tournament?.current_matchday ?? 0} />
      ) : tab === "ladder" ? (
        <LadderTab season={tournament?.season ?? 0} matchday={tournament?.current_matchday ?? 0} />
      ) : tab === "matches" ? (
        <MatchesTab tournament={tournament} />
      ) : tab === "team" ? (
        <TeamTab
          tournament={tournament}
          busy={tBusy}
          onTactics={(id, patch) => void setTeamTactics(id, patch)}
          onStrategy={(id, weights) => void setTeamStrategy(id, weights)}
        />
      ) : tab === "profiles" ? (
        <ProfilesTab tournament={tournament} />
      ) : tab === "player" && routeArgs.length === 2 && routeArgs.every(Number.isFinite) ? (
        <PlayerPage club={routeArgs[0]} id={routeArgs[1]} />
      ) : tab === "club" && routeArgs.length === 1 && Number.isFinite(routeArgs[0]) ? (
        <ClubPage club={routeArgs[0]} />
      ) : tab === "tournament" ? (
        <>
        {tournament?.personal && tournament.season > 1 && (
          <WindowReport season={tournament.season}
            open={tournament.fixtures.every((f) => !f.played)} />
        )}
        <TournamentPanel
          tournament={tournament}
          busy={tBusy}
          onCreate={(seed, idx) => void createTournament(seed, idx)}
          onStartMatch={async () => {
            // Load the fixture server-side FIRST, then adopt it, then switch
            // tabs -- otherwise the Match tab renders the previous match for a
            // frame and the user sees the wrong teams.
            if (tournament?.user_match_live && leagueShown) setTab("match");   // on already: loading it again restarts it
            else if (await playMyMatch()) setTab("match");
          }}
          onAdvance={() => void advance()}
          onNextSeason={() => void nextSeason()}
          onNextDay={() => void nextDay()}
          ready={tChecked}
          onNewGame={IN_BROWSER ? (mode, club) => {
            leagueMatchLive.current = false;
            setLeagueShown(false);
            reset();
            void newGame(mode, club).then((t) => { if (t) setTab("match"); });
          } : undefined}
          onNew={() => {
            if (window.confirm("Start a new tournament? This one will be lost.")) {
              leagueMatchLive.current = false;
              setLeagueShown(false);
              void clearTournament().then(reset);
            }
          }}
        />
        </>
      ) : (
      <>

      {tournament && (
        <MatchBar
          tournament={tournament}
          busy={tBusy}
          shown={leagueShown}
          over={state?.finished === true}
          onNextMatch={() => void playMyMatch()}
          onSeason={() => setTab("tournament")}
          onTransfers={() => setTab("transfers")}
          onNextDay={() => void nextDay()}
        />
      )}
      <div className="controls">
        <button
          type="button"
          className={`btn ${isRunning ? "btn-pause" : "btn-play"}`}
          onClick={handlePlayPause}
          disabled={leagueShown && state?.finished === true}
        >
          {isRunning ? "⏸ Pause"
            : leagueShown && (state?.tick ?? 0) <= 1 ? "▶ Kick off"
            : status === "idle" ? "▶ Start" : "▶ Resume"}
        </button>
        {/* A league match cannot be reset: that would give up a losing position (and load a practice match). */}
        {!leagueShown && (
          <button type="button" className="btn btn-reset" onClick={reset}>
            ↺ Reset
          </button>
        )}

        <div className="speed-group">
          {SPEEDS.map((s, i) => (
            <button
              key={s.label}
              type="button"
              className={`speed-btn ${i === speedIdx ? "active" : ""}`}
              onClick={() => setSpeedIdx(i)}
            >
              {s.label}
            </button>
          ))}
        </div>
      </div>

      <div className="scoreboard">
        <div className="score-team home">
          <span className="team-dot home-dot" />
          {state ? <Club name={state.home_team.name} /> : "Home FC"}
        </div>
        <div className="score-goals">
          <span className="goal-count">{homeGoals}</span>
          <span className="score-sep"> — </span>
          <span className="goal-count">{awayGoals}</span>
        </div>
        <div className="score-team away">
          {state ? <Club name={state.away_team.name} /> : "Away FC"}
          <span className="team-dot away-dot" />
        </div>
      </div>

      <div className="stage">
        <TacticsPanel
          team={state?.home_team ?? null}
          side="home"
          onTeamChange={handleTeamTactic}
          onFormationChange={handleFormationChange}
          onPlayerChange={handlePlayerTactic}
        />

        {/* Pitch and its caption are one column, so the sidebars cannot
            become extra columns and squeeze the canvas. */}
        <div className="stage-center">
          <div className="pitch-wrap">
            <Pitch state={state} playback={playback} />
            {banner && (
              <div className={`event-banner ${banner.kind === "goal" ? "goal" : ""}`}>
                <div className="event-banner-text">{banner.detail}</div>
                {banner.player_name && (
                  <div className="event-banner-sub">{banner.player_name}</div>
                )}
              </div>
            )}
          </div>

          <div className="info-bar">
            {/* Clock counts within the half, so it restarts at the interval
                the way a real one does. */}
            <span>
              <strong>{state ? (state.half === 1 ? "1st" : "2nd") : "—"}</strong> half
            </span>
            {/* The clock comes from the backend so the tick->minute mapping
                lives in one place and cannot drift. */}
            <span>
              Clock{" "}
              <strong>
                {state
                  ? `${state.clock_minute}'${String(state.clock_second).padStart(2, "0")}`
                  : "—"}
              </strong>
            </span>
            <span>Tick <strong>{state?.tick ?? "—"}</strong></span>
            <span>Ball <strong>{ball?.state ?? "—"}</strong></span>
                <span>Holder <strong>{ownerName}</strong></span>
            {state?.finished && <span className="full-time-flag">Full time</span>}
            {!state?.finished && (state?.restart_pause ?? 0) > 0 && (
              <span className="paused-flag">
                Restart in {((state!.restart_pause / 30)).toFixed(1)}s
              </span>
            )}
            {!state?.finished && (state?.restart_pause ?? 0) <= 0 && state?.restart_setup && (
              <span className="paused-flag">{state.restart_setup}</span>
            )}
          </div>
        </div>

        <TacticsPanel
          team={state?.away_team ?? null}
          side="away"
          onTeamChange={handleTeamTactic}
          onFormationChange={handleFormationChange}
          onPlayerChange={handlePlayerTactic}
        />
      </div>

      {/* Log and stats sit side by side below the pitch. */}
      <div className="summary">
      <div className="match-log">
        <h2>Match log</h2>
        {log.length === 0 ? (
          <p className="log-empty">No events yet.</p>
        ) : (
          <ul>
            {log.map((e) => (
              <li key={`${e.tick}-${e.kind}-${e.detail}`} className={`log-${e.kind}`}>
                <span className="log-time">
                  {Math.floor(e.tick / 30 / 60)}&apos;
                  {String(Math.floor((e.tick / 30) % 60)).padStart(2, "0")}
                </span>
                <span className="log-detail">{e.detail}</span>
                {e.player_name && <span className="log-player"><Player name={e.player_name} /></span>}
              </li>
            ))}
          </ul>
        )}
      </div>

        <StatsTable
          stats={state?.stats}
          homeName={state?.home_team.name ?? "Home"}
          awayName={state?.away_team.name ?? "Away"}
        />
      </div>

      </>
      )}

      {tab === "match" && (
        <div className="legend">
          <span><span className="dot home-dot" /> {state?.home_team.name ?? "Home"}</span>
          <span><span className="dot away-dot" /> {state?.away_team.name ?? "Away"}</span>
          <span><span className="dot ball-dot" /> Ball</span>
          <span><span className="dot carrier-ring" /> Ball carrier</span>
        </div>
      )}
    </main>
    </div>
    </RosterProvider>
  );
}
