import { useCallback, useEffect, useState } from "react";
import { apiFetch } from "../api";
import { Club, Player } from "../links";

/** The training ladder (2026-11-30): every club against the engine, full matches at the start and after every season,
 * and the players each club released in its drafts. */

interface Judge { label: string; score: number; goals: number; xg: number }
interface Released { position: string; name: string; rating: number }
interface Draft { season: number; released: Released[] }
interface Club {
  team_id: number; name: string; is_user: boolean; division: number; style: string; divisions: number[];
  judge: Judge[]; drafted: number; drafts: Draft[];
}
interface LadderView {
  season: number; matchday: number; matchdays: number; labels: string[]; judge_games: number; clubs: Club[];
}

const sign = (v: number | null | undefined, digits = 2) =>
  v == null ? "—" : `${v >= 0 ? "+" : ""}${v.toFixed(digits)}`;

export function LadderTab({ season, matchday }: { season: number; matchday: number }) {
  const [data, setData] = useState<LadderView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [show, setShow] = useState<"score" | "goals" | "xg">("score");

  const load = useCallback(async () => {
    try {
      const res = await apiFetch("/tournament/ladder");
      if (!res.ok) throw new Error((await res.json().catch(() => null))?.detail ?? `Request failed (${res.status})`);
      setData(await res.json());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);
  useEffect(() => { void load(); }, [load, season, matchday]);

  if (error) return <p className="error">{error}</p>;
  if (!data) return <p className="muted">Loading the ladder…</p>;

  const last = data.labels.length - 1;
  const clubs = [...data.clubs].sort((a, b) =>
    last < 0 ? a.division - b.division : (b.judge[last]?.[show] ?? 0) - (a.judge[last]?.[show] ?? 0));
  const what = show === "score" ? "score (goals + 2 × xG + final-third time, for minus against)"
    : show === "goals" ? "goal difference" : "expected-goal difference";

  return (
    <div className="profiles">
      <div className="page-sub">
        Season {data.season}, matchday {data.matchday} of {data.matchdays}.{" "}
        <button className="link-button" onClick={() => void load()}>Refresh</button>
      </div>
      <p className="small muted">
        At the start and after every season each club's league XI plays {data.judge_games} full matches against the
        engine (the same seeds every time, half at home), played automatically. Each number is the club's {what} per
        match; 0 = as good as the engine. Clubs are sorted by the latest judgement.
      </p>
      <div className="tab-bar" style={{ flexWrap: "wrap" }}>
        {(["score", "goals", "xg"] as const).map((k) => (
          <button key={k} className={show === k ? "tab active" : "tab"} onClick={() => setShow(k)}>
            {k === "score" ? "Score" : k === "goals" ? "Goals" : "Expected goals"}
          </button>
        ))}
      </div>
      {data.labels.length === 0 ? (
        <p className="muted">The first judgement is still running.</p>
      ) : (
        <table className="league-table">
          <thead>
            <tr>
              <th>#</th><th>Club</th><th>League</th><th>AI manager</th>
              {data.labels.map((l) => <th key={l}>{l}</th>)}
              {last > 0 && <th>Change</th>}
              <th title="Players released in the drafts so far">Drafted</th>
            </tr>
          </thead>
          <tbody>
            {clubs.map((c, i) => {
              const first = c.judge[0]?.[show];
              const now = c.judge[last]?.[show];
              return (
                <tr key={c.team_id} className={c.is_user ? "user-row" : undefined}>
                  <td>{i + 1}</td>
                  <td><Club name={c.name} />{c.is_user ? " (you)" : ""}</td>
                  <td>{c.division}</td>
                  <td className="small">{c.is_user ? "you (tactics)" : c.style}</td>
                  {data.labels.map((l, k) => <td key={l}>{sign(c.judge[k]?.[show])}</td>)}
                  {last > 0 && <td><b>{first == null || now == null ? "—" : sign(now - first)}</b></td>}
                  <td>{c.drafted}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
      <h3>Drafts</h3>
      <p className="small muted">
        At every season's end, clubs that will play in League 4 release their 4 poorest players and clubs in League 3
        their 2 (rating = half the results of the halves he played in, half his own credit against his position's);
        each is replaced by a new player with a fresh mind.
      </p>
      {data.clubs.every((c) => c.drafts.length === 0) ? (
        <p className="muted">No draft yet.</p>
      ) : (
        <ul className="small">
          {data.clubs.flatMap((c) => c.drafts.map((d) => (
            <li key={`${c.team_id}-${d.season}`}>
              Season {d.season}, <b><Club name={c.name} /></b>{c.is_user ? " (you)" : ""}: released{" "}
              {d.released.map((r, i) => <span key={i}>{i > 0 && ", "}<Player name={r.name} /> ({r.position}, {sign(r.rating)})</span>)}
            </li>
          )))}
        </ul>
      )}
    </div>
  );
}
