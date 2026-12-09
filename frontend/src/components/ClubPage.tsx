import { useEffect, useState } from "react";
import { apiFetch } from "../api";
import { Player } from "../links";

/** A club's own page (task 6.17; the user: "We also need a team statistics section with the statistics per season and
 *  overall. The stats can include ranking, points, goals scored and conceded, possession, possession in final third,
 *  and whatever else that might be interesting."). */

interface Line {
  games: number; goals: number; conceded: number; clean_sheets: number; possession: number | null;
  final_third: number | null; shots: number; shots_against: number; on_target: number; xg: number;
  xg_against: number; pass_pct: number | null; crosses: number; corners: number;
}
interface SeasonRow {
  season: number; league: number; place: number | null; points: number | null; won: number | null;
  drawn: number | null; lost: number | null; goals: number | null; conceded: number | null;
  next_league: number | null; stats: Line | null;
}
interface ClubView {
  name: string; club_index: number; user: boolean; season: number; league: number | null; leagues: number;
  place: number; league_size: number; manager: string; archetype: string | null; formation: string | null;
  money: number | null; club_rating: number | null;
  now: { points: number; won: number; drawn: number; lost: number; goals: number; conceded: number; stats: Line | null };
  seasons: SeasonRow[];
  overall: { seasons: number; titles: number; league_wins: number; promotions: number; relegations: number;
    best: [number, number] | null; won: number; drawn: number; lost: number; goals: number; conceded: number;
    stats: Line | null };
  squad: { name: string; id: number; position: string; apps: number; goals: number; assists: number;
    rank: number | null; words: string | null }[];
}

const POS: Record<string, string> = { G: "Goalkeepers", D: "Defenders", M: "Midfielders", F: "Forwards" };
const n1 = (x: number | null) => (x == null ? "—" : `${x}%`);

/** The statistics of one season (or all of them), per game where it reads better. */
function StatCells({ s }: { s: Line | null }) {
  if (!s) return <td colSpan={7} className="muted small">not recorded</td>;
  return (
    <>
      <td>{n1(s.possession)}</td><td>{n1(s.final_third)}</td><td>{s.shots} / {s.shots_against}</td>
      <td>{s.xg.toFixed(2)} / {s.xg_against.toFixed(2)}</td><td>{n1(s.pass_pct)}</td><td>{s.crosses}</td>
      <td>{s.clean_sheets}</td>
    </>
  );
}
const STAT_HEAD = (
  <>
    <th title="Share of the ball">Poss.</th><th title="Share of the ball in the final third">Final third</th>
    <th title="Shots per game, for and against">Shots</th><th title="Expected goals per game, for and against">xG</th>
    <th>Pass %</th><th title="Crosses per game">Crosses</th><th title="Clean sheets">CS</th>
  </>
);

export function ClubPage({ club }: { club: number }) {
  const [c, setC] = useState<ClubView | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    setC(null);
    setError(null);
    void apiFetch(`/tournament/club?club=${club}`)
      .then(async (r) => (r.ok ? r.json() : Promise.reject((await r.json().catch(() => null))?.detail ?? r.status)))
      .then(setC)
      .catch((e) => setError(String(e)));
  }, [club]);
  if (error) return <div className="error">This club could not be found ({error}).</div>;
  if (!c) return <p className="muted">Loading…</p>;
  const o = c.overall;
  const pts = (w: number, d: number) => 3 * w + d;
  return (
    <div className="entity-page">
      <div className="entity-head">
        <h2>{c.name}</h2>
        <div className="entity-meta">
          {c.leagues > 1 ? `League ${c.league} · ` : ""}{c.place}. of {c.league_size} · {c.manager}
          {c.archetype && !c.user ? ` (${c.archetype.replace(/_/g, " ")})` : ""}
          {c.formation ? ` · ${c.formation}` : ""}
          {c.money != null ? ` · ${c.money.toFixed(1)} m` : ""}
          {c.club_rating != null ? ` · club rating ${c.club_rating}` : ""}
          {c.user && <> · <a className="name-link" href="#team">your tactics and strategy</a></>}
        </div>
      </div>

      <section className="entity-section">
        <h3>Season {c.season}</h3>
        <table className="league-table tx-table">
          <thead><tr><th>Place</th><th>Pts</th><th>W</th><th>D</th><th>L</th><th>GF</th><th>GA</th>{STAT_HEAD}</tr></thead>
          <tbody>
            <tr>
              <td>{c.place}.</td><td>{c.now.points}</td><td>{c.now.won}</td><td>{c.now.drawn}</td><td>{c.now.lost}</td>
              <td>{c.now.goals}</td><td>{c.now.conceded}</td><StatCells s={c.now.stats} />
            </tr>
          </tbody>
        </table>
      </section>

      <section className="entity-section">
        <h3>Overall</h3>
        <p>
          {o.seasons} season{o.seasons === 1 ? "" : "s"}: {o.titles} title{o.titles === 1 ? "" : "s"}
          {c.leagues > 1 ? `, ${o.league_wins} league win${o.league_wins === 1 ? "" : "s"}, ${o.promotions} promotion${o.promotions === 1 ? "" : "s"}, ${o.relegations} relegation${o.relegations === 1 ? "" : "s"}` : ""}
          {o.best ? `; best: ${o.best[1]}. in League ${o.best[0]}` : ""}.
          {" "}Won {o.won}, drawn {o.drawn}, lost {o.lost} ({pts(o.won, o.drawn)} points), goals {o.goals}:{o.conceded}.
        </p>
        {o.stats && (
          <table className="league-table tx-table">
            <thead><tr><th>Games</th>{STAT_HEAD}</tr></thead>
            <tbody><tr><td>{o.stats.games}</td><StatCells s={o.stats} /></tr></tbody>
          </table>
        )}
      </section>

      <section className="entity-section">
        <h3>Past seasons</h3>
        {c.seasons.length === 0 ? <p className="muted">No finished season yet.</p> : (
          <table className="league-table tx-table">
            <thead>
              <tr><th>Season</th>{c.leagues > 1 && <th>Lg</th>}<th>Place</th><th>Pts</th><th>W</th><th>D</th><th>L</th>
                <th>GF</th><th>GA</th>{STAT_HEAD}{c.leagues > 1 && <th>Then</th>}</tr>
            </thead>
            <tbody>
              {c.seasons.map((s) => (
                <tr key={s.season}>
                  <td>{s.season}</td>{c.leagues > 1 && <td>{s.league}</td>}<td>{s.place ?? "—"}.</td><td>{s.points}</td>
                  <td>{s.won}</td><td>{s.drawn}</td><td>{s.lost}</td><td>{s.goals}</td><td>{s.conceded}</td>
                  <StatCells s={s.stats} />
                  {c.leagues > 1 && <td>{s.next_league == null ? "" : s.next_league < s.league ? "▲ up"
                    : s.next_league > s.league ? "▼ down" : ""}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="entity-section">
        <h3>Squad</h3>
        <div className="club-squad">
          {(["G", "D", "M", "F"] as const).map((pos) => (
            <div key={pos}>
              <h4>{POS[pos]}</h4>
              <table className="league-table tx-table">
                <tbody>
                  {c.squad.filter((p) => p.position === pos).map((p) => (
                    <tr key={p.id}>
                      <td><Player name={p.name} club={c.club_index} id={p.id} /></td>
                      <td title="League games">{p.apps}</td>
                      <td title="Goals, assists">{p.goals}/{p.assists}</td>
                      <td className="small">{p.words ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
