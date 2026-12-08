import { Fragment, useCallback, useEffect, useState } from "react";
import { apiFetch } from "../api";

/** Personal minds (WP10): every side's players, how each one's mind has evolved, and what each value means. */

interface Gene { name: string; group: string; text: string; moment: string | null; inert: boolean }
interface RatingRow {
  season: number; rating: number | null; credit_per_match?: number | null; matches: number;
  career?: number; team?: string;
}
interface Move { season: number; frm: string; to: string; price: number; depth: boolean }
interface TransferRow extends Move { name: string; group: string; career: number }
interface Change { season: number; kind: string; values: Record<string, number> }
interface Trial {
  season: number; matchday: number; keep: boolean; mean: number; t: number; n: number; parted: number;
  moved: Record<string, number>;
}
interface Player {
  pid: number; name: string; slot: number | null; role: string; mind: Record<string, number>; streak: number;
  rating: number | null; credit_per_match: number | null; ratings: RatingRow[]; changes: Change[];
  trials?: Trial[]; season_rating?: number | null; matches?: number; value?: number; moves?: Move[];
}
interface Team {
  team_id: number; name: string; division: number; is_user: boolean; players: Player[];
  money?: number; reputation?: number; ranks?: number[];
}
interface TacticsEntry { season: number; matchday: number; time: string; source: string;
  value: { tactics: Record<string, unknown>; player_biases: Record<string, unknown> } }
interface Evolution {
  season: number; genes: Gene[]; zones: Record<string, string>; moments: Record<string, string>;
  teams: Team[]; rules: string; tactics_log: TacticsEntry[]; system?: string; transfers?: TransferRow[];
}

const POSITIONS = ["GK", "LD", "CD", "CD", "RD", "LM", "CM", "CM", "RM", "CF", "CF"];
const sign = (v: number | null | undefined, digits = 2) =>
  v == null ? "—" : `${v >= 0 ? "+" : ""}${v.toFixed(digits)}`;
const times = (v: number) => `×${v.toFixed(2)}`;
/** "pass_worth:fin_flank" -> "pass_worth (fin flank)"; "x:won" -> "x (just after winning the ball)". */
const label = (k: string) => {
  const [g, ctx] = k.split(":");
  if (!ctx) return g;
  if (ctx === "won" || ctx === "lost") return `${g} (just after ${ctx === "won" ? "winning" : "losing"} the ball)`;
  return `${g} (${ctx.replace("_", " ")})`;
};

/** compact (the Team tab): one side only (teamId), its squad and the player card, without the league-wide parts. */
export function EvolutionTab({ season, teamId: fixedTeam, compact = false }:
  { season: number; teamId?: number; compact?: boolean }) {
  const [data, setData] = useState<Evolution | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [teamId, setTeamId] = useState<number | null>(null);
  const [pid, setPid] = useState<number | null>(null);
  const [showAll, setShowAll] = useState(false);
  useEffect(() => setPid(null), [fixedTeam]);

  const load = useCallback(async () => {
    try {
      const res = await apiFetch("/tournament/evolution");
      if (!res.ok) throw new Error((await res.json().catch(() => null))?.detail ?? `Request failed (${res.status})`);
      const d: Evolution = await res.json();
      setData(d);
      setError(null);
      setTeamId((cur) => cur ?? d.teams.find((t) => t.is_user)?.team_id ?? d.teams[0]?.team_id ?? null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);
  useEffect(() => { void load(); }, [load, season]);

  if (error) return <p className="error">{error}</p>;
  if (!data) return <p className="muted">Loading the evolution…</p>;

  const team = data.teams.find((t) => t.team_id === (fixedTeam ?? teamId)) ?? data.teams[0];
  const player = team?.players.find((p) => p.pid === pid) ?? null;
  const leagues = [...new Set(data.teams.map((t) => t.division))].sort((a, b) => a - b);
  const groups = [...new Set(data.genes.map((g) => g.group))];
  const trialsOn = data.system === "trials";
  const squadsOn = data.system === "transfers";
  const pos = (slot: number | null) => (slot == null ? "bench" : POSITIONS[slot]);

  return (
    <div className="profiles">
      {!compact && (<>
      <div className="page-sub">
        Personal minds, season {data.season}.{" "}
        <button className="link-button" onClick={() => void load()}>Refresh</button>
      </div>
      <details>
        <summary>How the evolution works</summary>
        <p className="small" style={{ whiteSpace: "pre-wrap" }}>{data.rules}</p>
        <p className="small">{squadsOn
          ? "A match rating is a player's credits in the match compared with his position group (0 = the group's average; +1 = one spread above). His career rating sums them over every match he has played and divides by his matches plus 30, so a player with few matches sits near 0. "
          : "A rating is a player's credits per match over the season, compared with every player in the same role (0 = the role's average; +1 = one spread above). "}
          Credits are value-based: what an action adds to his
          side's chance of a goal in the next 15 seconds, minus what it adds to the opponent's. A pass that arrives earns
          the passer and the receiver the same; a loss costs the player who lost it, and the opponent who won it gains the
          same; every credit also reaches the earlier players of the move, halved per link back. Defenders earn by
          winning the ball, blocking, saving and pressing, and lose by letting their man or lane be used.</p>
      </details>

      <div className="tab-bar" style={{ flexWrap: "wrap" }}>
        {leagues.map((d) => (
          <span key={d} style={{ marginRight: 12 }}>
            <span className="muted small">League {d}: </span>
            {data.teams.filter((t) => t.division === d).map((t) => (
              <button key={t.team_id} className={t.team_id === team?.team_id ? "tab active" : "tab"}
                onClick={() => { setTeamId(t.team_id); setPid(null); }}>
                {t.name}{t.is_user ? " ★" : ""}
              </button>
            ))}
          </span>
        ))}
      </div>
      </>)}

      {team && (
        <>
          {compact
            ? <h3>Squad and minds <span className="muted small">click a player for his story
                <button className="link-button" onClick={() => void load()}> refresh</button></span></h3>
            : <h3>{team.name}{team.is_user ? " (your side: the control, every player keeps the base mind)" : ""}</h3>}
          {squadsOn && (
            <p className="small">
              League {team.division} · {team.players.length} players · money {team.money?.toFixed(1)} ·
              reputation {team.reputation?.toFixed(1)} (average global rank; lower is better)
              {team.ranks?.length ? ` · ranks ${team.ranks.join(", ")}` : ""}
            </p>
          )}
          <div className="profile-scroll">
            {squadsOn ? (
            <table className="squad-table">
              <thead>
                <tr>
                  <th>Pos</th><th>Name</th><th>Group</th>
                  <th title="Over every match he has played, shrunk toward 0 while he has few matches; picks the line-up">Career</th>
                  <th title="This season so far">Season</th>
                  <th>Matches</th>
                  <th title="2 x league factor x e^(4 x career rating), in millions">Value</th>
                  <th title="Values of his mind off the base (the engine's own)">Values changed</th>
                  <th title="Variations and resets so far">Changes</th>
                  <th title="Transfers so far">Moves</th>
                  <th title="Successive seasons in the bottom quarter of his group (3 = back to the base mind)">Bad seasons</th>
                </tr>
              </thead>
              <tbody>
                {team.players.map((p) => (
                  <tr key={p.pid} className={p.pid === pid ? "squad-selected" : ""}
                    onClick={() => setPid(p.pid === pid ? null : p.pid)} style={{ cursor: "pointer" }}>
                    <td className={p.slot == null ? "muted" : ""}>{pos(p.slot)}</td>
                    <td>{p.name}</td>
                    <td className="muted">{p.role}</td>
                    <td>{sign(p.rating)}</td>
                    <td>{sign(p.season_rating)}</td>
                    <td>{p.matches ?? 0}</td>
                    <td>{p.value?.toFixed(1)}</td>
                    <td>{Object.keys(p.mind).length || "—"}</td>
                    <td>{p.changes.length || "—"}</td>
                    <td>{p.moves?.length || "—"}</td>
                    <td>{p.streak || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            ) : (
            <table className="squad-table">
              <thead>
                <tr>
                  <th>#</th><th>Pos</th><th>Name</th><th>Role</th>
                  <th title="Against his role, this season so far (else the last season)">Rating</th>
                  <th title="Credits per match, this season so far">Credits/match</th>
                  <th title="Values of his mind off the base (the engine's own)">Values changed</th>
                  <th title="Changes to his mind kept so far">Changes</th>
                  {trialsOn
                    ? <th title="New minds tried / kept (kept only if his side clearly gained on the replayed moments)">Trials</th>
                    : <th title="Successive seasons in the bottom quarter of his role (3 = back to the base mind)">Bad seasons</th>}
                </tr>
              </thead>
              <tbody>
                {team.players.map((p) => (
                  <tr key={p.pid} className={p.pid === pid ? "squad-selected" : ""}
                    onClick={() => setPid(p.pid === pid ? null : p.pid)} style={{ cursor: "pointer" }}>
                    <td className="muted">{p.slot == null ? "—" : p.slot + 1}</td>
                    <td>{pos(p.slot)}</td>
                    <td>{p.name}</td>
                    <td className="muted">{p.role}</td>
                    <td>{sign(p.rating)}</td>
                    <td>{sign(p.credit_per_match, 3)}</td>
                    <td>{Object.keys(p.mind).length || "—"}</td>
                    <td>{p.changes.length || "—"}</td>
                    {trialsOn
                      ? <td>{p.trials?.length ? `${p.trials.length} / ${p.trials.filter((x) => x.keep).length}` : "—"}</td>
                      : <td>{p.streak || "—"}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
            )}
          </div>
        </>
      )}

      {player && team && (
        <div className="player-card">
          <h4>{player.name}, {pos(player.slot)} ({player.role}), {team.name}</h4>
          <div style={{ display: "flex", gap: 24, flexWrap: "wrap" }}>
            <div>
              <h5>Rating, season by season</h5>
              {squadsOn ? (
                <table className="squad-table">
                  <thead><tr><th>Season</th><th>Side</th><th>Season rating</th><th>Career after</th><th>Matches</th></tr></thead>
                  <tbody>
                    {player.ratings.length === 0 && <tr><td colSpan={5} className="muted">No season finished yet.</td></tr>}
                    {player.ratings.map((r) => (
                      <tr key={r.season}><td>{r.season}</td><td>{r.team}</td><td>{sign(r.rating)}</td>
                        <td>{sign(r.career)}</td><td>{r.matches}</td></tr>
                    ))}
                  </tbody>
                </table>
              ) : (
              <table className="squad-table">
                <thead><tr><th>Season</th><th>Rating</th><th>Credits/match</th><th>Matches</th></tr></thead>
                <tbody>
                  {player.ratings.length === 0 && <tr><td colSpan={4} className="muted">No season finished yet.</td></tr>}
                  {player.ratings.map((r) => (
                    <tr key={r.season}><td>{r.season}</td><td>{sign(r.rating)}</td>
                      <td>{sign(r.credit_per_match, 3)}</td><td>{r.matches}</td></tr>
                  ))}
                </tbody>
              </table>
              )}
            </div>
            {squadsOn && (
              <div>
                <h5>Transfers</h5>
                {!player.moves?.length && <p className="muted small">None: he has always played for {team.name}.</p>}
                <ul className="small">
                  {player.moves?.map((m, i) => (
                    <li key={i}>After season {m.season}: {m.frm} → {m.to} for {m.price.toFixed(1)}{m.depth ? " (depth)" : ""}</li>
                  ))}
                </ul>
              </div>
            )}
            <div>
              <h5>Changes to his mind</h5>
              {player.changes.length === 0 && <p className="muted small">None: he still thinks with the base mind.</p>}
              <ul className="small">
                {player.changes.map((c, i) => (
                  <li key={i}>
                    {c.kind === "reset" ? <>After season {c.season}: reset to the base mind (3 bad seasons in a row)</> :
                      c.kind === "kept" ? <>Season {c.season}: kept after a trial: {Object.entries(c.values).map(([g, v]) => `${label(g)} ${times(v)}`).join(", ")}</> :
                      <>After season {c.season}: varied: {Object.entries(c.values).map(([g, v]) => `${label(g)} ${times(v)}`).join(", ")}</>}
                  </li>
                ))}
              </ul>
            </div>
            {trialsOn && (
              <div>
                <h5>Trials</h5>
                {!player.trials?.length && <p className="muted small">No trial yet.</p>}
                {!!player.trials?.length && (
                  <table className="squad-table">
                    <thead><tr>
                      <th>Season</th><th>Day</th><th>Result</th>
                      <th title="His side's average gain a replayed moment with the new mind (value-based credits)">Gain</th>
                      <th title="The gain over its standard error: 1 or more (and a positive gain) keeps the new mind">t</th>
                      <th title="Moments replayed / moments where the new mind made a difference">Moments</th>
                      <th>Values tried</th>
                    </tr></thead>
                    <tbody>
                      {player.trials.map((x, i) => (
                        <tr key={i}>
                          <td>{x.season}</td><td>{x.matchday}</td>
                          <td className={x.keep ? "high" : "muted"}>{x.keep ? "kept" : "dropped"}</td>
                          <td>{sign(x.mean, 3)}</td><td>{x.t.toFixed(1)}</td><td>{x.n} / {x.parted}</td>
                          <td className="small">{Object.entries(x.moved).map(([g, v]) => `${label(g)} ${times(v)}`).join(", ")}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            )}
          </div>
          <h5>His mind now {Object.keys(player.mind).length === 0 && <span className="muted small">(the base mind: every value ×1.00)</span>}
            <label className="small" style={{ marginLeft: 12 }}>
              <input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} /> show all values
            </label>
          </h5>
          <table className="squad-table">
            <thead><tr><th>Value</th><th>Group</th><th>Context</th><th>His</th><th>What it means</th></tr></thead>
            <tbody>
              {data.genes.filter((g) => showAll || Object.keys(player.mind).some((k) => k.split(":")[0] === g.name)).flatMap((g) => {
                const keys = Object.keys(player.mind).filter((k) => k.split(":")[0] === g.name).sort();
                const shown = keys.length ? keys : [g.name];
                return shown.map((k) => {
                  const v = player.mind[k];
                  const ctx = k.includes(":") ? k.split(":")[1] : null;
                  const where = ctx == null ? "everywhere" : data.zones[ctx] ? `in ${ctx.replace("_", " ")}` : `just after the ball is ${ctx}`;
                  return (
                    <tr key={k}>
                      <td>{g.name}</td><td className="muted">{g.group}</td>
                      <td className="muted small" title={ctx ? (data.zones[ctx] ?? data.moments[ctx] ?? "") : ""}>{where}</td>
                      <td className={v === undefined ? "muted" : v > 1 ? "high" : v < 1 ? "low" : ""}>
                        {v === undefined ? "×1.00" : times(v)}</td>
                      <td className="small">{g.text}{g.inert ? " (switched off in the engine)" : ""}</td>
                    </tr>
                  );
                });
              })}
            </tbody>
          </table>
        </div>
      )}

      {!compact && (<>
      <details style={{ marginTop: 16 }}>
        <summary>What each value means</summary>
        <p className="small">Every value multiplies one of the engine's judgement constants: ×1.00 is the engine's own
          judgement (the base mind), ×2.00 doubles it, ×0.50 halves it; values stay between ×0.50 and ×2.00. The physics
          never changes: a mind changes how a player judges, not what he can do.</p>
        {groups.map((grp) => (
          <Fragment key={grp}>
            <h5>{grp}</h5>
            <table className="squad-table">
              <tbody>
                {data.genes.filter((g) => g.group === grp).map((g) => (
                  <tr key={g.name}>
                    <td>{g.name}</td>
                    <td className="small">{g.text}{g.inert ? " (switched off in the engine)" : ""}
                      {g.moment && <span className="muted"> · may differ just after the ball is {g.moment}</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Fragment>
        ))}
        <h5>Contexts: where on the pitch</h5>
        <p className="small">A mind can hold a different value of the same judgement in each of six zones of the pitch,
          seen from the player's own side, and a different value again in the first seconds after his side has won or
          lost the ball. Variation works context by context: a value can be raised in one zone and lowered in another.
          A player's value in a context multiplies his whole value (shown as "everywhere") when he has one.</p>
        <table className="squad-table"><tbody>
          {Object.entries(data.zones).map(([k, v]) => <tr key={k}><td>{k}</td><td className="small">{v}</td></tr>)}
        </tbody></table>
        <h5>Contexts: moments</h5>
        <table className="squad-table"><tbody>
          {Object.entries(data.moments).map(([k, v]) => <tr key={k}><td>{k}</td><td className="small">{v}</td></tr>)}
        </tbody></table>
      </details>

      {squadsOn && (
        <details style={{ marginTop: 16 }}>
          <summary>Transfers ({data.transfers?.length ?? 0}, newest first)</summary>
          <table className="squad-table">
            <thead><tr><th>After season</th><th>Player</th><th>Group</th><th>Career then</th><th>From</th><th>To</th><th>Price</th></tr></thead>
            <tbody>
              {[...(data.transfers ?? [])].reverse().map((m, i) => (
                <tr key={i}><td>{m.season}</td><td>{m.name}</td><td className="muted">{m.group}</td><td>{sign(m.career)}</td>
                  <td>{m.frm}</td><td>{m.to}</td><td>{m.price.toFixed(1)}{m.depth ? " (depth)" : ""}</td></tr>
              ))}
            </tbody>
          </table>
        </details>
      )}

      <details style={{ marginTop: 16 }}>
        <summary>Your tactical history ({data.tactics_log.length} entries, newest last)</summary>
        <table className="squad-table">
          <thead><tr><th>Season</th><th>Matchday</th><th>When</th><th>From</th><th>Changed</th></tr></thead>
          <tbody>
            {data.tactics_log.map((e, i) => {
              const prev = i > 0 ? data.tactics_log[i - 1].value.tactics : null;
              const changed = Object.entries(e.value.tactics)
                .filter(([k, v]) => prev === null ? false : JSON.stringify(prev[k]) !== JSON.stringify(v))
                .map(([k, v]) => `${k} ${typeof v === "number" ? (v as number).toFixed(2) : JSON.stringify(v)}`);
              return (
                <tr key={i}><td>{e.season}</td><td>{e.matchday}</td><td className="muted small">{e.time}</td>
                  <td>{e.source}</td><td className="small">{i === 0 ? "the start" : changed.join(", ") || "player sliders"}</td></tr>
              );
            })}
          </tbody>
        </table>
      </details>
      </>)}
    </div>
  );
}
