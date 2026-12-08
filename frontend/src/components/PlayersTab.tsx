import { useCallback, useEffect, useMemo, useState } from "react";
import { apiFetch } from "../api";

/** Players (v0.1.0, 2026-12-07, Workplan task 6.12): every squad player of the ladder with his league numbers this
 * season or over his career, his rating among the players of his position, and his past seasons (click a name). */

interface SeasonLine {
  season: number; club: string; div: number | null; role: string | null; rating: number | null;
  rank: number | null; words: string | null; apps: number; goals: number; assists: number; xg: number;
  chances: number; won: number; clean_sheets: number; conceded: number;
}
interface Player {
  club: string; club_index: number; id: number; name: string; position: string; role: string | null;
  league: number | null; user: boolean; rating: number | null; rank: number | null; words: string | null;
  apps: number; minutes: number; goals: number; assists: number; shots: number; on_target: number; xg: number;
  chances: number; cross_chances: number; passes: number; passes_completed: number; won: number;
  clean_sheets: number; conceded: number; blame: number; touches: number; seasons: SeasonLine[];
}
interface PlayersView { recorded: boolean; season: number; matchday: number; scope: string; players: Player[] }

const POSITIONS: Record<string, string> = { G: "Keeper", D: "Defender", M: "Midfielder", F: "Forward" };
type Key = "name" | "club" | "league" | "position" | "apps" | "goals" | "assists" | "shots" | "xg" | "chances"
  | "cross_chances" | "pass_pct" | "won" | "clean_sheets" | "conceded" | "blame" | "rank";

const passPct = (p: Player) => (p.passes > 0 ? (100 * p.passes_completed) / p.passes : null);
const value = (p: Player, k: Key): number | string | null =>
  k === "pass_pct" ? passPct(p) : k === "position" ? "GDMF".indexOf(p.position) : (p[k] as number | string | null);
const showsSheets = (p: Player) => p.position === "G" || p.position === "D";
const rankWords = (p: { rank: number | null; words: string | null }) =>
  p.rank == null ? "—" : `${p.words} (top ${Math.max(1, Math.round(100 * (1 - p.rank)))}%)`;

export function PlayersTab({ season, matchday }: { season: number; matchday: number }) {
  const [data, setData] = useState<PlayersView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [scope, setScope] = useState<"season" | "career">("season");
  const [league, setLeague] = useState<string>("all");
  const [club, setClub] = useState<string>("all");
  const [position, setPosition] = useState<string>("all");
  const [search, setSearch] = useState("");
  const [sort, setSort] = useState<{ key: Key; down: boolean }>({ key: "goals", down: true });
  const [open, setOpen] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const res = await apiFetch(`/tournament/players?scope=${scope}`);
      if (!res.ok) throw new Error((await res.json().catch(() => null))?.detail ?? `Request failed (${res.status})`);
      setData(await res.json());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [scope]);
  useEffect(() => { void load(); }, [load, season, matchday]);

  const clubs = useMemo(() => [...new Set((data?.players ?? []).map((p) => p.club))].sort(), [data]);
  const leagues = useMemo(() => [...new Set((data?.players ?? []).map((p) => p.league).filter((d) => d != null))]
    .sort((a, b) => (a as number) - (b as number)), [data]);
  const rows = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = (data?.players ?? []).filter((p) =>
      (league === "all" || String(p.league) === league) && (club === "all" || p.club === club)
      && (position === "all" || p.position === position) && (!q || p.name.toLowerCase().includes(q)));
    const dir = sort.down ? -1 : 1;
    return [...list].sort((a, b) => {
      const x = value(a, sort.key), y = value(b, sort.key);
      if (x == null && y == null) return 0;
      if (x == null) return 1;
      if (y == null) return -1;
      if (typeof x === "string" || typeof y === "string") return dir * String(x).localeCompare(String(y));
      return dir * (x - y);
    });
  }, [data, league, club, position, search, sort]);

  if (error) return <p className="error">{error}</p>;
  if (!data) return <p className="muted">Loading the players…</p>;

  const head = (key: Key, label: string, title?: string) => (
    <th title={title} style={{ cursor: "pointer", whiteSpace: "nowrap" }}
      onClick={() => setSort((s) => ({ key, down: s.key === key ? !s.down : key !== "name" && key !== "club" }))}>
      {label}{sort.key === key ? (sort.down ? " ▼" : " ▲") : ""}
    </th>
  );
  const keyOf = (p: Player) => `${p.club_index}-${p.id}`;

  return (
    <div className="profiles">
      <div className="page-sub">
        Season {data.season}, after matchday {data.matchday}.{" "}
        <button className="link-button" onClick={() => void load()}>Refresh</button>
      </div>
      {!data.recorded && <p className="error">Player statistics are switched off in this game (TL_PSTATS=0).</p>}
      <details className="explain">
        <summary>What the columns mean</summary>
        <p className="small muted">
        League games only. A chance made is the last pass before a team-mate's shot; an assist, the one before a goal.
        Balls won counts every time a player got the ball from the other side. Clean sheets are shown for keepers
        and defenders. The blame is a player's share of the goals his side conceded. The rating ranks a player against
        every player of his position in the ladder, by his results and his own play this season. Click a name for
        his past seasons.
        </p>
      </details>
      <div className="tab-bar" style={{ flexWrap: "wrap", alignItems: "center", gap: 8 }}>
        {(["season", "career"] as const).map((k) => (
          <button key={k} className={scope === k ? "tab active" : "tab"} onClick={() => setScope(k)}>
            {k === "season" ? "This season" : "Career"}
          </button>
        ))}
        <select value={league} onChange={(e) => setLeague(e.target.value)}>
          <option value="all">All leagues</option>
          {leagues.map((d) => <option key={d} value={String(d)}>League {d}</option>)}
        </select>
        <select value={club} onChange={(e) => setClub(e.target.value)}>
          <option value="all">All clubs</option>
          {clubs.map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
        <select value={position} onChange={(e) => setPosition(e.target.value)}>
          <option value="all">All positions</option>
          {Object.entries(POSITIONS).map(([k, v]) => <option key={k} value={k}>{v}s</option>)}
        </select>
        <input placeholder="Search a name" value={search} onChange={(e) => setSearch(e.target.value)} />
        <span className="muted small">{rows.length} players</span>
      </div>
      <table className="league-table tx-table">
        <thead>
          <tr>
            {head("name", "Player")}{head("club", "Club")}{head("league", "Lg", "League")}
            {head("position", "Pos", "Position")}{head("apps", "Apps", "League games")}{head("goals", "G", "Goals")}
            {head("assists", "A", "Assists")}{head("shots", "Sh", "Shots (on target)")}
            {head("xg", "xG", "Expected goals of his shots")}{head("chances", "Ch", "Chances made")}
            {head("cross_chances", "Cr", "Crosses that led to a shot")}
            {head("pass_pct", "Pass %", "Passes completed")}{head("won", "Won", "Balls won")}
            {head("clean_sheets", "CS", "Clean sheets (keepers and defenders)")}
            {head("conceded", "GA", "Goals conceded while he was on the pitch")}
            {head("blame", "Blame", "His share of the goals conceded")}{head("rank", "Rating")}
          </tr>
        </thead>
        <tbody>
          {rows.map((p) => {
            const k = keyOf(p);
            const pct = passPct(p);
            return [
              <tr key={k} className={p.user ? "user-row" : undefined}>
                <td><button className="link-button" onClick={() => setOpen(open === k ? null : k)}>{p.name}</button></td>
                <td>{p.club}{p.user ? " (you)" : ""}</td>
                <td>{p.league ?? "—"}</td>
                <td>{p.position}</td>
                <td>{p.apps}</td>
                <td>{p.goals}</td>
                <td>{p.assists}</td>
                <td>{p.shots} ({p.on_target})</td>
                <td>{p.xg.toFixed(2)}</td>
                <td>{p.chances}</td>
                <td>{p.cross_chances}</td>
                <td>{pct == null ? "—" : `${pct.toFixed(0)}%`}</td>
                <td>{p.won}</td>
                <td>{showsSheets(p) ? p.clean_sheets : "—"}</td>
                <td>{p.conceded}</td>
                <td>{p.blame.toFixed(2)}</td>
                <td className="small">{rankWords(p)}</td>
              </tr>,
              open === k && (
                <tr key={`${k}-card`}>
                  <td colSpan={17}>
                    <div className="small" style={{ padding: "6px 4px" }}>
                      <b>{p.name}</b>, {POSITIONS[p.position] ?? p.position}{p.role ? ` (plays ${p.role})` : ""}, {p.club}.
                      {" "}{p.apps} league games, {p.minutes} minutes, {p.touches} touches, {p.passes} passes.
                      {p.seasons.length === 0 ? (
                        <p className="muted">No finished season yet.</p>
                      ) : (
                        <table className="league-table" style={{ marginTop: 6 }}>
                          <thead>
                            <tr><th>Season</th><th>Club</th><th>Lg</th><th>Apps</th><th>G</th><th>A</th><th>xG</th>
                              <th>Ch</th><th>Won</th><th>CS</th><th>GA</th><th>Rating</th></tr>
                          </thead>
                          <tbody>
                            {p.seasons.map((s) => (
                              <tr key={s.season}>
                                <td>{s.season}</td><td>{s.club}</td><td>{s.div ?? "—"}</td><td>{s.apps}</td>
                                <td>{s.goals}</td><td>{s.assists}</td><td>{s.xg.toFixed(2)}</td><td>{s.chances}</td>
                                <td>{s.won}</td><td>{s.clean_sheets}</td><td>{s.conceded}</td><td>{rankWords(s)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      )}
                    </div>
                  </td>
                </tr>
              ),
            ];
          })}
        </tbody>
      </table>
    </div>
  );
}
