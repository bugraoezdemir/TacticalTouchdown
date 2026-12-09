import { useCallback, useEffect, useState } from "react";
import { apiFetch } from "../api";
import { Club } from "../links";

/** Personal minds: the transfer window between two seasons -- who moved where for what, and every side's money. */

interface WMove {
  name: string; group: string; career: number; matches: number; frm: string; to: string; price: number;
  depth: boolean;
}
interface WTeam {
  team_id: number; name: string; division: number; division_before: number; is_user: boolean;
  bought: number; sold: number; spent: number; earned: number; money_now: number;
  money_before?: number; money_after?: number; squad: number; varied: number; reset: number;
}
interface Window {
  season: number | null; seasons: number[]; recorded?: boolean; moves: WMove[]; teams: WTeam[];
  total?: number;
}

const sign = (v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}`;

export function WindowReport({ season, open }: { season: number; open: boolean }) {
  const [data, setData] = useState<Window | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async (s: number | null) => {
    try {
      const res = await apiFetch(`/tournament/window${s ? `?season=${s}` : ""}`);
      if (!res.ok) throw new Error((await res.json().catch(() => null))?.detail ?? `Request failed (${res.status})`);
      setData(await res.json());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);
  useEffect(() => { void load(null); }, [load, season]);

  if (error) return <p className="error">{error}</p>;
  if (!data || data.season == null) return null;
  const moves = [...data.moves].sort((a, b) => b.price - a.price);
  const money = (t: WTeam) => t.money_after ?? t.money_now;
  const teams = [...data.teams].sort((a, b) => money(b) - money(a));

  return (
    <details className="window-report" open={open} style={{ marginBottom: 16 }}>
      <summary>
        <strong>Transfer window after season {data.season}</strong>: {data.moves.length} moves for{" "}
        {(data.total ?? 0).toFixed(1)}
        <span className="muted small"> · show the window after season{" "}
          <select value={data.season} onClick={(e) => e.stopPropagation()}
            onChange={(e) => void load(Number(e.target.value))}>
            {[...data.seasons].reverse().map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
        </span>
      </summary>

      <h4>Who moved where</h4>
      {moves.length === 0 ? <p className="muted small">No transfers in this window.</p> : (
        <div className="profile-scroll">
          <table className="squad-table">
            <thead><tr>
              <th>Player</th><th>Group</th>
              <th title="His career rating when he moved, and his matches so far">Rating then</th>
              <th>From</th><th>To</th><th title="In millions">Price</th>
            </tr></thead>
            <tbody>
              {moves.map((m, i) => (
                <tr key={i}>
                  <td>{m.name}</td><td className="muted">{m.group}</td>
                  <td>{sign(m.career)} <span className="muted small">in {m.matches}</span></td>
                  <td>{m.frm}</td><td>{m.to}</td>
                  <td>{m.price.toFixed(1)}{m.depth ? <span className="muted small"> (depth)</span> : ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <h4>Every side's wealth</h4>
      {!data.recorded && (
        <p className="muted small">This window was played before the money was recorded per window: the money shown is
          each side's money now.</p>
      )}
      <div className="profile-scroll">
        <table className="squad-table">
          <thead><tr>
            <th>Side</th><th title="The league it plays in now (before the window, if different)">League</th>
            {data.recorded && <th title="After this season's prizes and next season's income">Before the window</th>}
            <th>{data.recorded ? "After the window" : "Money now"}</th>
            <th>Bought</th><th>Sold</th><th>Squad</th>
            <th title="Players varied, and reset to the base mind, after this window">Varied / reset</th>
          </tr></thead>
          <tbody>
            {teams.map((t) => (
              <tr key={t.team_id} className={t.is_user ? "squad-selected" : ""}>
                <td><Club name={t.name} />{t.is_user ? " ★" : ""}</td>
                <td>{t.division}{t.division_before !== t.division
                  ? <span className="muted small"> (from {t.division_before})</span> : ""}</td>
                {data.recorded && <td>{t.money_before?.toFixed(1)}</td>}
                <td>{money(t).toFixed(1)}</td>
                <td>{t.bought ? `${t.bought} for ${t.spent.toFixed(1)}` : "—"}</td>
                <td>{t.sold ? `${t.sold} for ${t.earned.toFixed(1)}` : "—"}</td>
                <td>{t.squad}</td>
                <td>{t.varied || t.reset ? `${t.varied} / ${t.reset}` : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
