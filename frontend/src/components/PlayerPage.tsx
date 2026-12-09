import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import { apiFetch } from "../api";
import { Club } from "../links";

/** A player's own page (task 6.17): his rating and its parts, his skills (the body and technique, the same for
 *  everyone today) with his mental skills (his mind, grouped as in the Minds tracker) behind a click, his league and
 *  training statistics, and his past seasons. */

interface Counts {
  apps: number; minutes: number; goals: number; assists: number; shots: number; on_target: number; xg: number;
  chances: number; cross_chances: number; passes: number; passes_completed: number; won: number;
  clean_sheets: number; conceded: number; blame: number;
}
interface SeasonLine extends Counts {
  season: number; club: string; div: number | null; role: string | null; rank: number | null; words: string | null;
  score?: number | null; train?: Counts;
}
interface Value { name: string; note?: string; u: number; club: number; own: number; theta: number; held: boolean;
  own_part: boolean; gene?: string; term?: string }
interface MindNode { id: string; parent: string | null; title: string; blurb: string; settings: Value[] }
interface Mind {
  kinds: { kind: string; name: string; values: Value[] }[];
  nodes: MindNode[];
  his_own: { name: string; own: number; u: number }[];
  farthest: { name: string; u: number; club: number }[];
}
interface PlayerView {
  name: string; club: string; club_index: number; id: number; at_club: boolean; position: string | null;
  position_words: string | null; role: string | null; league: number | null; user: boolean; season: number;
  rating: { score: number; rank: number; words: string } | null;
  rating_parts: { club: number; standing: number | null; stats: number; games: number; train_games: number;
    prev: number | null; elo: number } | null;
  skills: { group: string; name: string; value: number }[]; skills_note: string; mind: Mind | null;
  season_stats: Counts; career: Counts; train: Counts; train_career: Counts; seasons: SeasonLine[];
  moves: { season: number; frm: string; to: string }[];
}

const top = (rank: number) => `top ${Math.max(1, Math.round(100 * (1 - rank)))}%`;
const signed = (x: number, d = 2) => `${x >= 0 ? "+" : ""}${x.toFixed(d)}`;
const pct = (c: Counts) => (c.passes > 0 ? `${Math.round((100 * c.passes_completed) / c.passes)}%` : "—");

/** A value between -1 and 1 as a bar from the middle (0 = the engine's own), with his club's value marked. */
function Bar({ u, club }: { u: number; club?: number }) {
  const w = Math.min(Math.abs(u), 1) * 50;
  return (
    <span className="mind-bar" title={`${signed(u)} of its range${club === undefined ? "" : `; his club ${signed(club)}`}`}>
      <span className={`mind-bar-fill ${u >= 0 ? "up" : "down"}`}
        style={{ left: u >= 0 ? "50%" : `${50 - w}%`, width: `${w}%` }} />
      {club !== undefined && <span className="mind-bar-club" style={{ left: `${50 + Math.max(-1, Math.min(1, club)) * 50}%` }} />}
    </span>
  );
}

function StatsTable({ rows }: { rows: { label: string; c: Counts }[] }) {
  return (
    <table className="league-table tx-table">
      <thead>
        <tr><th></th><th>Games</th><th>G</th><th>A</th><th>Shots</th><th>xG</th><th>Ch</th><th>Cr</th><th>Pass %</th>
          <th>Won</th><th>Blame</th><th>CS</th><th>GA</th></tr>
      </thead>
      <tbody>
        {rows.map(({ label, c }) => (
          <tr key={label}>
            <td>{label}</td><td>{c.apps}</td><td>{c.goals}</td><td>{c.assists}</td><td>{c.shots} ({c.on_target})</td>
            <td>{c.xg.toFixed(2)}</td><td>{c.chances}</td><td>{c.cross_chances}</td><td>{pct(c)}</td><td>{c.won}</td>
            <td>{c.blame.toFixed(2)}</td><td>{c.clean_sheets}</td><td>{c.conceded}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function MindView({ mind }: { mind: Mind }) {
  const children = (id: string | null) => mind.nodes.filter((n) => n.parent === id);
  const node = (n: MindNode, depth: number): ReactNode => (
    <div key={n.id} className={`mind-node depth-${depth}`}>
      <div className="mind-node-title">{n.title}</div>
      {n.blurb && depth <= 1 && <p className="muted small">{n.blurb}</p>}
      {n.settings.length > 0 && (
        <table className="mind-table">
          <tbody>
            {n.settings.map((s) => (
              <tr key={s.gene} className={s.held ? "held" : undefined}>
                <td className="mind-name" title={s.term ? `${s.term}: ${s.note}` : s.note}>{s.name}</td>
                <td>{s.held ? <span className="muted small">fixed: the engine's truth</span> : <Bar u={s.u} club={s.club} />}</td>
                <td className="small">{s.held ? "" : signed(s.u)}</td>
                <td className="small muted">{s.own_part ? `his own ${signed(s.own)}` : "the club's"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {children(n.id).map((c) => node(c, depth + 1))}
    </div>
  );
  return (
    <div className="mind">
      <p className="muted small">
        Every value is shown on its own range: the middle is the engine's own judgement, a full bar the furthest the
        learning may take it. The tick marks his club's value; the rest is his own, learned from his games.
      </p>
      <div className="mind-summary">
        <div>
          <h4>What makes him himself</h4>
          <ul>{mind.his_own.map((x) => <li key={x.name}>{x.name} <span className="muted">{signed(x.own)} against his club</span></li>)}</ul>
        </div>
        <div>
          <h4>Furthest from the engine's own</h4>
          <ul>{mind.farthest.map((x) => <li key={x.name}>{x.name} <span className="muted">{signed(x.u)}</span></li>)}</ul>
        </div>
      </div>
      <div className="mind-node depth-0">
        <div className="mind-node-title">Judging the options</div>
        <p className="muted small">How he sees each kind of option before he picks one.</p>
        <table className="mind-table">
          <thead><tr><th></th>{mind.kinds[0]?.values.map((v) => <th key={v.name} title={v.note}>{v.name}</th>)}</tr></thead>
          <tbody>
            {mind.kinds.map((k) => (
              <tr key={k.kind}>
                <td className="mind-name">{k.name}</td>
                {k.values.map((v) => <td key={v.name} title={`${v.note}: ${signed(v.u)}`}><Bar u={v.u} club={v.club} /></td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {children(null).map((n) => node(n, 0))}
    </div>
  );
}

export function PlayerPage({ club, id }: { club: number; id: number }) {
  const [p, setP] = useState<PlayerView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [mindOpen, setMindOpen] = useState(false);
  useEffect(() => {
    setP(null);
    setError(null);
    void apiFetch(`/tournament/player?club=${club}&id=${id}`)
      .then(async (r) => (r.ok ? r.json() : Promise.reject((await r.json().catch(() => null))?.detail ?? r.status)))
      .then(setP)
      .catch((e) => setError(String(e)));
  }, [club, id]);
  if (error) return <div className="error">This player could not be found ({error}).</div>;
  if (!p) return <p className="muted">Loading…</p>;
  const parts = p.rating_parts;
  const groups = [...new Set(p.skills.map((s) => s.group))];
  return (
    <div className="entity-page">
      <div className="entity-head">
        <h2>{p.name}</h2>
        <div className="entity-meta">
          {p.position_words ?? "—"}{p.role ? ` (plays ${p.role})` : ""} · <Club name={p.club} club={p.club_index} />
          {p.league != null ? ` · League ${p.league}` : ""}{p.user ? " · your club" : ""}
          {!p.at_club && " · no longer in the squad"}
        </div>
      </div>

      <section className="entity-section">
        <h3>Rating</h3>
        {p.rating ? (
          <div className="rating-row">
            <div className="rating-big"><b>{p.rating.words}</b><span className="muted"> · {top(p.rating.rank)} of the {p.position_words?.toLowerCase()}s</span></div>
            {parts && (
              <div className="rating-parts">
                <span title="His club's level from its league games (a club rating that counts each result by the opponent's strength)">
                  Club {signed(parts.club)} <span className="muted">({Math.round(parts.elo)})</span></span>
                <span title="His standing within his club from training: his statistics and own play against his clubmates of his position">
                  Training {parts.standing == null ? "—" : signed(parts.standing)} <span className="muted">({parts.train_games} games)</span></span>
                <span title="His league statistics against his position in his league; few games count less">
                  League play {signed(parts.stats)} <span className="muted">({parts.games} games)</span></span>
                {parts.prev != null && <span title="Last season's score, which counts less as the season goes on">Last season {signed(parts.prev)}</span>}
              </div>
            )}
          </div>
        ) : <p className="muted">No rating yet: he has not played this season.</p>}
      </section>

      <section className="entity-section">
        <h3>Skills</h3>
        {p.skills.length > 0 ? (
          <>
            <div className="skills">
              {groups.map((g) => (
                <div key={g} className="skill-group">
                  <h4>{g}</h4>
                  {p.skills.filter((s) => s.group === g).map((s) => (
                    <div key={s.name} className="skill">
                      <span>{s.name}</span>
                      <span className="skill-meter"><span style={{ width: `${s.value}%` }} /></span>
                      <b>{s.value}</b>
                    </div>
                  ))}
                </div>
              ))}
            </div>
            <p className="muted small">{p.skills_note}</p>
          </>
        ) : <p className="muted">—</p>}
        {p.mind && (
          <div className="mental">
            <button type="button" className="act" aria-expanded={mindOpen} onClick={() => setMindOpen(!mindOpen)}>
              {mindOpen ? "▾" : "▸"} Mental skills: his mind
            </button>
            {mindOpen && <MindView mind={p.mind} />}
          </div>
        )}
      </section>

      <section className="entity-section">
        <h3>Statistics</h3>
        <StatsTable rows={[
          { label: `League, season ${p.season}`, c: p.season_stats },
          { label: "League, career", c: p.career },
          { label: `Training, season ${p.season}`, c: p.train },
          { label: "Training, career", c: p.train_career },
        ]} />
        <p className="muted small">G goals, A assists, Ch chances made, Cr crosses that led to a shot, Won balls won,
          Blame his share of the goals conceded, CS clean sheets, GA goals conceded while he was on the pitch. Training
          games are a quarter of a match, the club against itself.</p>
      </section>

      <section className="entity-section">
        <h3>Past seasons</h3>
        {p.seasons.length === 0 ? <p className="muted">No finished season yet.</p> : (
          <table className="league-table tx-table">
            <thead>
              <tr><th>Season</th><th>Club</th><th>Lg</th><th>Games</th><th>G</th><th>A</th><th>xG</th><th>Ch</th>
                <th>Won</th><th>Blame</th><th>Rating</th></tr>
            </thead>
            <tbody>
              {[...p.seasons].reverse().map((s) => (
                <tr key={`${s.season}-${s.club}`}>
                  <td>{s.season}</td><td><Club name={s.club} /></td><td>{s.div ?? "—"}</td><td>{s.apps}</td>
                  <td>{s.goals}</td><td>{s.assists}</td><td>{s.xg.toFixed(2)}</td><td>{s.chances}</td><td>{s.won}</td>
                  <td>{s.blame.toFixed(2)}</td>
                  <td className="small">{s.rank == null ? "—" : `${s.words} (${top(s.rank)})`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {p.moves.length > 0 && (
          <p className="small">Transfers: {p.moves.map((m, k) => (
            <span key={k}>{k > 0 ? "; " : ""}season {m.season}, <Club name={m.frm} /> to <Club name={m.to} /></span>
          ))}</p>
        )}
      </section>
    </div>
  );
}
