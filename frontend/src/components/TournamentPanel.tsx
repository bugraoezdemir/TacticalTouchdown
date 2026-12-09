import { useState } from "react";
import type { Fixture, TableRow, Tournament } from "../types/simulation";
import { buildRows } from "./StatsTable";
import { KitSwatch, sliderTitle, tone } from "./ProfilesTab";
import { NewGame } from "./NewGame";
import { Club } from "../links";

interface Props {
  tournament: Tournament | null;
  busy: boolean;
  onCreate: (seed: number, userTeamIndex: number) => void;
  onStartMatch: () => void;
  onAdvance: () => void;
  onNextSeason: () => void;
  /** The transfer window's next day (task 6.18). */
  onNextDay?: () => void;
  onNew: () => void;
  /** The browser game: a new Ladder or League game with the club chosen (absent: the old New tournament button). */
  onNewGame?: (mode: "ladder" | "league", club: string) => void;
  /** The first look for a saved game is done (the browser game shows its start screen only then). */
  ready?: boolean;
}

/** The names are fixed, so setup can offer them before a tournament exists.
 *  Kept in sync with engine/tournament.py CITY_NAMES. */
const CITY_NAMES = [
  "Aachen", "Augsburg", "Berlin", "Bielefeld", "Bochum", "Bonn",
  "Bremen", "Dortmund", "Dresden", "Erfurt", "Essen", "Freiburg",
  "Hamburg", "Hannover", "Karlsruhe", "Kassel", "Kiel", "Leipzig",
  "Lubeck", "Mainz", "Munster", "Nurnberg", "Rostock", "Stuttgart",
];

export function TournamentPanel({
  tournament, busy, onCreate, onStartMatch, onAdvance, onNextSeason, onNextDay, onNew, onNewGame, ready = true,
}: Props) {
  // The browser game's New game choice, open or closed.
  const [choosing, setChoosing] = useState(false);
  // Which result row is showing its stats, as "homeId-awayId".
  const [expanded, setExpanded] = useState<string | null>(null);
  // The past seasons are their own page, reached from a link under the title.
  const [showHistory, setShowHistory] = useState(false);

  if (!tournament && onNewGame) {
    if (!ready) return null;
    return <NewGame busy={busy} first onStart={onNewGame} />;
  }
  if (!tournament) {
    return (
      <div className="tournament-setup">
        <h2>Frozen minds, moving tactics</h2>
        <p className="muted">
          The 24 sides of the mind ladder as they stood after its season 131,
          on the new engine (crossing and run values, a ball from behind hard
          to strike first time; defenders weigh their options and close the carrier's exits together):
          six leagues of four, home and away, six matchdays a season. Every
          side keeps the mind it had then, for good. Only tactics change. All
          sides start with a plain 4-4-2. After a season, sides due in League
          4 are crossed with a side of Leagues 1 and 2 and one slider is
          nudged, sides due in League 5 vary 1–5 sliders, sides due in League
          6 get fresh tactics. A league winner and a runner-up keep their
          tactics. You manage Freiburg, which thinks with the engine's own
          mind and starts in League 5.
        </p>
        <button
          className="primary"
          disabled={busy}
          onClick={() => onCreate(0, CITY_NAMES.indexOf("Freiburg"))}
        >
          Start as Freiburg
        </button>
      </div>
    );
  }

  const day = tournament.current_matchday;
  const dayFixtures = tournament.fixtures.filter((f) => f.matchday === day);
  const userFixture = dayFixtures.find((f) => f.involves_user);
  const teamById = new Map(tournament.teams.map((t) => [t.team_id, t]));
  const kitOf = (id: number) => teamById.get(id)?.kit;
  const leagues = tournament.divisions.length;
  const leagueName = (d: number) => `League ${d}`;
  const byLeague = (list: Fixture[]) =>
    [...new Set(list.map((f) => f.division))].sort((a, b) => a - b)
      .map((d) => ({ division: d, fixtures: list.filter((f) => f.division === d) }));

  const zone = (division: number, row: TableRow, size: number): string => {
    // The ladder: one up, one down; the third and fourth of the lower three
    // leagues, and the side relegated into them, have their tactics changed.
    const i = row.position - 1;
    const last = i === size - 1;
    if (tournament.ladder) {
      // The training ladder: two up, two down.
      if (i === 0 && division === 1) return "zone-champion";
      if (i < 2 && division > 1) return "zone-up";
      if (i >= size - 2 && division < leagues) return "zone-down";
      return "";
    }
    if (i === 0 && division === 1) return "zone-champion";
    if (i === 0) return "zone-up";
    if (last && division < leagues) return division >= leagues - 3 ? "zone-down-vary" : "zone-down";
    if (i >= 2 && division >= leagues - 2) return "zone-vary";
    return "";
  };

  // Every completed matchday, newest first. Without this the user only ever
  // saw the CURRENT day's fixtures, so results vanished the moment the season
  // moved on -- they were stored all along, just never rendered.
  const playedDays = [
    ...new Set(
      tournament.fixtures.filter((f) => f.played).map((f) => f.matchday),
    ),
  ].sort((a, b) => b - a);
  const job = tournament.sim_job;

  return (
    <div className="tournament">
      <div className="tournament-header">
        <div>
          <h2>
            {tournament.window_open
              ? `Season ${tournament.season - 1} · complete · transfer window open${tournament.window_day
                ? ` · day ${tournament.window_day} of ${tournament.window_days ?? 7}` : ""}`
              : <>Season {tournament.season} ·{" "}
                {tournament.finished
                  ? "complete"
                  : `Matchday ${day} of ${tournament.matchdays}`}</>}
          </h2>
          {tournament.history.length > 0 && (
            <button className="link-button" onClick={() => setShowHistory(!showHistory)}>
              {showHistory
                ? `← Back to season ${tournament.season}`
                : `Past seasons (${tournament.history.length}) →`}
            </button>
          )}
        </div>
        <div className="tournament-actions">
          <button
            className="primary"
            disabled={busy || tournament.finished || !tournament.user_match_pending}
            onClick={onStartMatch}
          >
            Play my match
          </button>
          {!tournament.ladder && <button
            disabled={busy || tournament.finished || tournament.user_match_pending
              || job?.running === true}
            onClick={onAdvance}
            title={
              tournament.user_match_pending
                ? "Play your match first"
                : "Simulate the other fixtures for this matchday"
            }
          >
            {busy ? "Starting…" : "Advance"}
          </button>}
          {tournament.window_open && tournament.window_day != null && !tournament.window_done && onNextDay && (
            <button
              className="primary"
              disabled={busy}
              onClick={onNextDay}
              title="The evening's answers to the day's offers, then the next morning's offers (see the Transfers tab)"
            >
              {tournament.window_day === (tournament.window_days ?? 7) ? "End the last day" : "Next day"}
            </button>
          )}
          {tournament.finished && (
            <button
              className={tournament.window_open && tournament.window_day != null && !tournament.window_done
                ? undefined : "primary"}
              disabled={busy || job?.running === true}
              onClick={onNextSeason}
              title={tournament.window_open
                ? "Close the transfer window and draw the new fixtures: offers to you expire, and the other clubs trade on through the days left"
                : tournament.ladder
                ? "Two up and two down per league, the draft in Leagues 3 and 4, then the transfer window (see the Transfers tab)"
                : "One up and one down per league, the search changes the lower leagues' tactics, and the new fixtures are drawn"}
            >
              {tournament.window_open ? `Close the window, start season ${tournament.season}`
                : tournament.ladder ? `End season ${tournament.season}` : `Start season ${tournament.season + 1}`}
            </button>
          )}
          {onNewGame ? (
            <button disabled={busy} onClick={() => setChoosing(!choosing)} aria-expanded={choosing}>
              New game…
            </button>
          ) : (
            <button disabled={busy} onClick={onNew}>
              New tournament
            </button>
          )}
        </div>
        {onNewGame && choosing && (
          <NewGame
            busy={busy}
            first={false}
            onStart={(mode, club) => { setChoosing(false); onNewGame(mode, club); }}
            onCancel={() => setChoosing(false)}
          />
        )}
      </div>

      {job?.running && (
        <div className="sim-progress">
          <div className="sim-progress-text">
            {tournament.ladder
              ? (job.matchday === 0
                ? `Every club against the engine — ${job.done} of ${job.total} matches done`
                : `Matchday ${job.matchday}: the other games, every club's training and the learning${tournament.yardstick ? " (then, after the last matchday, every club against the engine)" : ""} — ${job.done} of ${job.total} done`)
              : `Simulating matchday ${job.matchday} — ${job.done} of ${job.total} done`}
          </div>
          <div className="sim-progress-track">
            <div
              className="sim-progress-fill"
              style={{
                width: `${job.total > 0 ? (job.done / job.total) * 100 : 0}%`,
              }}
            />
          </div>
          <div className="sim-progress-note">
            Matches run in parallel, a few at a time.
          </div>
        </div>
      )}
      {job?.error && <div className="error">Simulation failed: {job.error}</div>}

      {tournament.user_match_pending && userFixture && (
        <p className="muted">
          Your fixture: <strong><Club name={userFixture.home_name} /></strong> v{" "}
          <strong><Club name={userFixture.away_name} /></strong>
        </p>
      )}

      {showHistory && tournament.history.length > 0 ? (
        <div className="season-history">
          {tournament.history.map((h, i) => (
            <details key={h.season} className="season-record" open={i === 0}>
              <summary>
                Season {h.season}: champions{" "}
                <strong>{h.divisions[0]?.table[0]?.name}</strong>
                {h.divisions.slice(1).map((d) => (
                  <span key={d.division} className="muted">
                    {" "}· {d.name}: {d.table[0]?.name}
                  </span>
                ))}
              </summary>
              <div className="season-tables">
                {h.divisions.map((d) => (
                  <div key={d.division}>
                    <h4>{d.name}</h4>
                    <ol className="season-final">
                      {d.table.map((r) => (
                        <li key={r.team_id} className={r.is_user ? "user-row" : ""}>
                          <KitSwatch kit={kitOf(r.team_id)} /><Club name={r.name} />
                          <span className="muted"> {r.points}</span>
                        </li>
                      ))}
                    </ol>
                  </div>
                ))}
              </div>
              <p className="muted">
                Up: {h.promoted.map((id) => teamById.get(id)?.name).join(", ")}
                <br />
                Down: {h.relegated.map((id) => teamById.get(id)?.name).join(", ")}
              </p>
              {h.changes.length > 0 && (
                <table className="match-stats">
                  <thead>
                    <tr><th>Side</th><th>Change</th><th>Slider</th><th>Was</th><th>Now</th></tr>
                  </thead>
                  <tbody>
                    {h.changes.map((c, j) => (
                      <tr key={j}>
                        <td>{c.name}</td>
                        <td>{c.kind ?? "varied"}</td>
                        <td>{sliderTitle(c.slider)}</td>
                        <td>{c.old.toFixed(2)}</td>
                        <td className={`bias-${tone(c.new)}`}>{c.new.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </details>
          ))}
        </div>
      ) : (
      <div className="tournament-body">
        <section>
          {tournament.divisions.map((div) => (
            <div key={div.division} className="league-block">
              <h3>{div.name}</h3>
              <table className="league-table">
                <thead>
                  <tr>
                    <th></th><th>Team</th><th>P</th><th>W</th><th>D</th><th>L</th>
                    <th>GF</th><th>GA</th><th>GD</th><th>Pts</th>
                    <th>Tactics</th><th>Mind</th>
                  </tr>
                </thead>
                <tbody>
                  {div.table.map((row) => (
                    <tr
                      key={row.team_id}
                      className={`${row.is_user ? "user-row" : ""} ${zone(div.division, row, div.table.length)}`}
                    >
                      <td className="muted">{row.position}</td>
                      <td><KitSwatch kit={kitOf(row.team_id)} /><Club name={row.name} /></td>
                      <td>{row.played}</td>
                      <td>{row.won}</td>
                      <td>{row.drawn}</td>
                      <td>{row.lost}</td>
                      <td>{row.goals_for}</td>
                      <td>{row.goals_against}</td>
                      <td>{row.goal_difference > 0 ? `+${row.goal_difference}` : row.goal_difference}</td>
                      <td><strong>{row.points}</strong></td>
                      <td className="muted" title={teamById.get(row.team_id)?.tactics_how}>
                        {teamById.get(row.team_id)?.tactics_label}
                      </td>
                      <td className="muted" title={teamById.get(row.team_id)?.mind_how}>
                        {teamById.get(row.team_id)?.mind_label}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}
          <p className="muted zone-key">
            <span className="zone-up key">up</span>{" "}
            <span className="zone-down key">down</span>{" "}
            <span className="zone-vary key">tactics changed by the search after the season</span>
          </p>
        </section>

        <section>
          <h3>Matchday {day}</h3>
          {byLeague(dayFixtures).map((group) => (
            <div key={group.division}>
              <h4 className="league-label">{leagueName(group.division)}</h4>
              <ul className="fixture-list">
                {group.fixtures.map((f) => (
                  <li
                    key={`${f.home_id}-${f.away_id}`}
                    className={f.involves_user ? "user-fixture" : ""}
                  >
                    <span className="fx-home"><Club name={f.home_name} /><KitSwatch kit={kitOf(f.home_id)} /></span>
                    <span className={f.live ? "fx-score fx-live" : "fx-score"}>
                      {f.played || f.live
                        ? `${f.home_goals} – ${f.away_goals}`
                        : "v"}
                    </span>
                    <span className="fx-away"><KitSwatch kit={kitOf(f.away_id)} /><Club name={f.away_name} /></span>
                  </li>
                ))}
              </ul>
            </div>
          ))}

          <h3>Results</h3>
          {playedDays.length === 0 ? (
            <p className="muted">No matches played yet.</p>
          ) : (
            <div className="results-history">
              {playedDays.map((md, i) => (
                <details key={`${tournament.season}-${md}`} className="result-day" open={i === 0}>
                  <summary>Matchday {md}</summary>
                  <ul className="fixture-list">
                    {tournament.fixtures
                      .filter((f) => f.matchday === md && f.played)
                      .sort((a, b) => a.division - b.division)
                      .map((f) => {
                        const key = `${f.home_id}-${f.away_id}`;
                        const open = expanded === key;
                        return (
                          <li key={key} className="result-row">
                            <button
                              className={
                                f.involves_user
                                  ? "result-line user-fixture"
                                  : "result-line"
                              }
                              onClick={() => setExpanded(open ? null : key)}
                              title={f.stats ? "Show match stats" : "No stats recorded"}
                            >
                              <span className="fx-home">
                                <span className="league-tag">L{f.division}</span>
                                {f.home_name}
                              </span>
                              <span className="fx-score">
                                {f.home_goals} – {f.away_goals}
                              </span>
                              <span className="fx-away">{f.away_name}</span>
                            </button>
                            {open && f.stats && (
                              <table className="match-stats">
                                <thead>
                                  <tr>
                                    <th><Club name={f.home_name} /></th>
                                    <th></th>
                                    <th><Club name={f.away_name} /></th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {buildRows(f.stats!.home, f.stats!.away).map((row) => (
                                    <tr key={row.label} className={row.sub ? "stats-sub" : undefined}>
                                      <td>{row.home}{row.percent ? "%" : ""}</td>
                                      <th>{row.label}</th>
                                      <td>{row.away}{row.percent ? "%" : ""}</td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            )}
                            {open && !f.stats && (
                              <p className="muted">No stats recorded.</p>
                            )}
                          </li>
                        );
                      })}
                  </ul>
                </details>
              ))}
            </div>
          )}

        </section>
      </div>
      )}
    </div>
  );
}
