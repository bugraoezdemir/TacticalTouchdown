import { useEffect, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import type { SquadPlayer, Tournament, TournamentTeam } from "../types/simulation";
import { FORMATIONS } from "../types/simulation";
import { ATTACKING, DEFENDING, SHAPE } from "./TacticsPanel";
import type { Action } from "./TacticsPanel";
import { KitSwatch, sliderTitle, tone } from "./ProfilesTab";
import { EvolutionTab } from "./EvolutionTab";
import { Club, Player } from "../links";

const MIN = 0.5;
const MAX = 2.0;
const STEP = 0.05;

/** The attributes a player has, as the engine uses them (0-100). */
const ATTRS: { key: keyof SquadPlayer; label: string; title: string }[] = [
  { key: "speed", label: "Spd", title: "Speed" },
  { key: "strength", label: "Str", title: "Strength" },
  { key: "intelligence", label: "Int", title: "Intelligence" },
  { key: "passing", label: "Pas", title: "Passing" },
  { key: "shooting", label: "Sht", title: "Shooting" },
  { key: "dribbling", label: "Drb", title: "Dribbling" },
  { key: "goalkeeping", label: "GK", title: "Goalkeeping" },
];

interface Props {
  tournament: Tournament | null;
  busy: boolean;
  /** Change the user's stored team tactics (persists for the season). */
  onTactics: (teamId: number, patch: Record<string, unknown>) => void;
  /** Set the user's club's strategy weights (the training ladder only). */
  onStrategy?: (teamId: number, weights: Record<string, number>) => void;
}

/** The strategy parts in words (the ladder's strategy functions, 2026-12-03). */
const STRATEGY_LABELS: Record<string, string> = {
  press: "High press",
  counter: "Counter attacks",
  possession: "Possession",
  wing: "Wing attacks",
  central: "Central attacks",
  through: "Through balls",
  direct: "Direct play",
  // 2026-12-07 (TL_STRAT_MORE): the five more parts
  box: "Shots from the box",
  shoot: "Shoot when open",
  behind: "Behind the ball",
  territory: "Final-third possession",
  defence: "Heavy defence",
};
const STRATEGY_STEP = 0.1;

const sameWeights = (a: Record<string, number>, b: Record<string, number>) => {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  return [...keys].every((k) => Math.abs((a[k] ?? 0) - (b[k] ?? 0)) < 1e-6);
};

export type PitchMode = "move" | "runs";

const hasRun = (p: SquadPlayer) =>
  p.run_dx !== undefined && p.run_dx !== null && p.run_dy !== undefined && p.run_dy !== null;

/** The pitch, the team attacking to the right, each player at the station the
 *  shape gives him at kick-off -- the same stations a match starts from. On
 *  your own team the outfielders can be dragged: in "move" mode that sets a
 *  custom station, in "runs" mode it draws his run (an arrow). */
function FormationPitch({
  team, selected, editable, mode, onSelect, onMove, onRun,
}: {
  team: TournamentTeam;
  selected: number | null;
  editable: boolean;
  mode: PitchMode;
  onSelect: (slot: number) => void;
  onMove: (slot: number, x: number, y: number) => void;
  onRun: (slot: number, x: number, y: number) => void;
}) {
  const squad = team.squad ?? [];
  const svgRef = useRef<SVGSVGElement>(null);
  // The player being dragged (or the end of the run being drawn) and where it
  // is now; held until the stored squad comes back so nothing jumps back to
  // its old spot meanwhile.
  const [drag, setDrag] = useState<{ slot: number; x: number; y: number; moved: boolean } | null>(null);
  useEffect(() => setDrag(null), [team]);
  const drawing = mode === "runs" && drag?.moved ? drag : null;

  const toPitch = (e: ReactPointerEvent): [number, number] | null => {
    const svg = svgRef.current;
    const m = svg?.getScreenCTM();
    if (!svg || !m) return null;
    const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    return [Math.min(103, Math.max(2, pt.x)), Math.min(67, Math.max(1, pt.y))];
  };

  return (
    <svg ref={svgRef} className={editable ? "formation-pitch editable" : "formation-pitch"}
      viewBox="-5 -3 115 74" role="img"
      aria-label={`${team.name} in ${team.tactics.formation}`}
      onPointerMove={(e) => {
        if (!drag) return;
        const at = toPitch(e);
        if (at) setDrag({ ...drag, x: at[0], y: at[1], moved: true });
      }}
      onPointerUp={() => {
        if (!drag) return;
        if (!drag.moved) { onSelect(drag.slot); setDrag(null); }
        else if (mode === "runs") onRun(drag.slot, drag.x, drag.y);
        else onMove(drag.slot, drag.x, drag.y);
      }}
      onPointerCancel={() => setDrag(null)}
    >
      <rect x={-5} y={-3} width={115} height={74} fill="#2d8a2d" />
      {[0, 1, 2, 3, 4, 5, 6].map((i) => (
        <rect key={i} x={i * 15} y={0} width={15} height={68}
          fill={i % 2 === 0 ? "#2d8a2d" : "#319631"} />
      ))}
      <g fill="none" stroke="rgba(255,255,255,0.85)" strokeWidth={0.3}>
        <rect x={0} y={0} width={105} height={68} />
        <line x1={52.5} y1={0} x2={52.5} y2={68} />
        <circle cx={52.5} cy={34} r={9.15} />
        <rect x={0} y={13.85} width={16.5} height={40.3} />
        <rect x={88.5} y={13.85} width={16.5} height={40.3} />
        <rect x={0} y={24.85} width={5.5} height={18.3} />
        <rect x={99.5} y={24.85} width={5.5} height={18.3} />
        <rect x={-2.5} y={30.34} width={2.5} height={7.32} />
        <rect x={105} y={30.34} width={2.5} height={7.32} />
      </g>
      <defs>
        <marker id="run-head" viewBox="0 0 10 10" refX="8" refY="5"
          markerWidth="4" markerHeight="4" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#ffeb3b" />
        </marker>
      </defs>
      <text x={101} y={-0.8} className="formation-arrow">attacking →</text>
      {/* Where the formation itself would have a moved player. */}
      {squad.filter((p) => p.moved && p.default_x !== undefined).map((p) => (
        <g key={`home-${p.slot}`} className="formation-ghost">
          <line x1={p.default_x} y1={p.default_y} x2={p.x} y2={p.y} />
          <circle cx={p.default_x} cy={p.default_y} r={1.6} />
        </g>
      ))}
      {/* Runs: from his station, wherever he stands now. */}
      {squad.filter((p) => hasRun(p) && drawing?.slot !== p.slot).map((p) => {
        const at = mode === "move" && drag?.slot === p.slot ? drag : p;
        return (
          <line key={`run-${p.slot}`} className={mode === "runs" ? "formation-run" : "formation-run dim"}
            x1={at.x} y1={at.y} x2={at.x + (p.run_dx as number)} y2={at.y + (p.run_dy as number)}
            markerEnd="url(#run-head)" />
        );
      })}
      {drawing && (() => {
        const p = squad.find((q) => q.slot === drawing.slot);
        return p ? (
          <line className="formation-run drawing" x1={p.x} y1={p.y} x2={drawing.x} y2={drawing.y}
            markerEnd="url(#run-head)" />
        ) : null;
      })()}
      {squad.map((p) => {
        const isSel = selected === p.slot;
        const own = Object.keys(p.overrides).length > 0;
        const here = mode === "move" && drag?.slot === p.slot ? drag : p;
        const movable = editable && p.position !== "GK";
        return (
          <g key={p.slot}
            className={movable ? "formation-player movable" : "formation-player"}
            onPointerDown={(e) => {
              if (!movable) { onSelect(p.slot); return; }
              e.preventDefault();
              svgRef.current?.setPointerCapture(e.pointerId);
              setDrag({ slot: p.slot, x: p.x, y: p.y, moved: false });
            }}
          >
            {isSel && <circle cx={here.x} cy={here.y} r={3.6} fill="none" stroke="#ffc107" strokeWidth={0.5} />}
            <circle cx={here.x} cy={here.y} r={2.4} fill={team.kit.shirt}
              stroke={p.moved ? "#ffc107" : "rgba(0,0,0,0.5)"} strokeWidth={p.moved ? 0.4 : 0.25} />
            <text x={here.x} y={here.y + 5.2} className="formation-label">
              {p.position}{own ? "*" : ""}
            </text>
            {p.name && (
              <text x={here.x} y={here.y + 8.4} className="formation-label">
                {p.name.split(" ").slice(-1)[0]}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}

function Bar({ value }: { value: number }) {
  return (
    <span className="attr-cell">
      <span className="attr-bar" style={{ width: `${Math.max(0, Math.min(100, value))}%` }} />
      <span className="attr-num">{Math.round(value)}</span>
    </span>
  );
}

export function TeamTab({ tournament, busy, onTactics, onStrategy }: Props) {
  const [teamId, setTeamId] = useState<number | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  // A slider being dragged: shown at once, stored on release, dropped when the
  // stored tactics come back.
  const [draft, setDraft] = useState<Record<string, number>>({});
  useEffect(() => setDraft({}), [tournament]);
  // The same for a strategy slider.
  const [sDraft, setSDraft] = useState<Record<string, number>>({});
  useEffect(() => setSDraft({}), [tournament]);
  const [mode, setMode] = useState<PitchMode>("move");

  if (!tournament) {
    return <p className="muted">Create a tournament first (Tournament tab).</p>;
  }
  const team =
    tournament.teams.find((t) => t.team_id === (teamId ?? tournament.user_team_id))
    ?? tournament.teams[0];
  const editable = team.is_user;
  const squad = team.squad ?? [];
  const row = tournament.divisions
    .find((d) => d.division === team.division)?.table
    .find((r) => r.team_id === team.team_id);
  const player = squad.find((p) => p.slot === selected) ?? null;
  const moved = squad.filter((p) => p.moved).length;
  const runs = squad.filter(hasRun).length;
  const byLeague = [...tournament.teams].sort(
    (a, b) => a.division - b.division || a.name.localeCompare(b.name),
  );

  const sliderGroup = (title: string, sliders: { key: Action; label: string }[]) => (
    <div className="team-slider-group">
      <h4>{title}</h4>
      {sliders.map(({ key, label }) => {
        const v = draft[key] ?? (team.tactics[key] as number);
        const commit = () => {
          if (draft[key] !== undefined) onTactics(team.team_id, { [key]: draft[key] });
        };
        return (
          <label key={key} className="team-slider">
            <span>{label}</span>
            <input
              type="range" min={MIN} max={MAX} step={STEP} value={v}
              disabled={!editable}
              onChange={(e) => setDraft({ ...draft, [key]: Number(e.target.value) })}
              onPointerUp={commit}
              onKeyUp={commit}
              onBlur={commit}
            />
            <span className={`team-slider-value bias-${tone(v)}`}>{v.toFixed(2)}×</span>
          </label>
        );
      })}
    </div>
  );

  const strategy = tournament.strategy ?? null;
  const weights: Record<string, number> = strategy?.clubs[String(team.team_id)] ?? {};
  const shown: Record<string, number> = { ...weights, ...sDraft };
  const presetNow = strategy
    ? (Object.keys(shown).every((k) => !shown[k]) ? "none"
      : Object.entries(strategy.presets).find(([, w]) => sameWeights(w, shown))?.[0] ?? "custom")
    : "none";
  const sendStrategy = (w: Record<string, number>) => {
    const clean = Object.fromEntries(Object.entries(w).filter(([, v]) => v > 0));
    onStrategy?.(team.team_id, clean);
  };

  const strategySection = strategy && (
    <>
      <h3>Strategy {editable ? "" : <span className="muted small">(view only)</span>}</h3>
      <div className="team-shape-row">
        <span>Preset</span>
        {editable ? (
          <select value={presetNow} disabled={busy}
            onChange={(e) => {
              const v = e.target.value;
              if (v === "custom") return;
              sendStrategy(v === "none" ? {} : strategy.presets[v]);
            }}>
            <option value="none">none: the result alone</option>
            {Object.keys(strategy.presets).map((k) => <option key={k} value={k}>{k}</option>)}
            {presetNow === "custom" && <option value="custom">custom</option>}
          </select>
        ) : (
          <strong>{presetNow === "none" ? "none: the result alone" : presetNow}</strong>
        )}
      </div>
      <div className="team-sliders">
        <div className="team-slider-group">
          {Object.entries(strategy.parts).map(([key, words]) => {
            const v = shown[key] ?? 0;
            const commit = () => {
              if (sDraft[key] !== undefined) sendStrategy({ ...weights, [key]: sDraft[key] });
            };
            return (
              <label key={key} className="team-slider" title={words}>
                <span>{STRATEGY_LABELS[key] ?? key}</span>
                <input
                  type="range" min={0} max={strategy.max_weight} step={STRATEGY_STEP} value={v}
                  disabled={!editable || busy}
                  onChange={(e) => setSDraft({ ...sDraft, [key]: Number(e.target.value) })}
                  onPointerUp={commit}
                  onKeyUp={commit}
                  onBlur={commit}
                />
                <span className={`team-slider-value ${v > 0 ? "bias-high" : "bias-mid"}`}>{v.toFixed(1)}</span>
              </label>
            );
          })}
        </div>
      </div>
      <p className="muted small">
        {strategy.enabled ? (
          <>The minds learn from the result and, at {strategy.share}× its weight, from how well they
          play this strategy: each part is measured in every training and league game and compared
          with the league's usual figure, and the weights say which parts count and how much.
          With every weight at 0 the club learns from the result alone.
          {editable && <> A change applies from the next training and league games on and is saved
          with the game.</>}</>
        ) : (
          <>This game learns from the result alone, so the strategy weights are stored but not used.</>
        )}
        {" "}Hover a part for what it measures.
      </p>
    </>
  );

  return (
    <div className="team-page">
      <div className="team-head">
        <h2>
          <KitSwatch kit={team.kit} /><Club name={team.name} />
          {editable ? <span className="team-badge">your team</span>
            : <span className="team-badge readonly">view only</span>}
        </h2>
        <label className="team-pick">
          Team
          <select
            value={team.team_id}
            onChange={(e) => { setTeamId(Number(e.target.value)); setSelected(null); }}
          >
            {byLeague.map((t) => (
              <option key={t.team_id} value={t.team_id}>
                L{t.division} · {t.name}{t.is_user ? " (you)" : ""}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p className="muted">
        League {team.division}
        {row && <> · {row.position}. place, {row.points} pts ({row.won}-{row.drawn}-{row.lost})</>}
        {" "}· Path {team.division_history.join("→")}
      </p>

      <div className="team-body">
        <section>
          <div className="team-shape-row">
            <h3>Formation</h3>
            {editable ? (
              <select
                value={team.tactics.formation}
                disabled={busy}
                onChange={(e) => onTactics(team.team_id, { formation: e.target.value })}
              >
                {FORMATIONS.map((f) => <option key={f} value={f}>{f}</option>)}
              </select>
            ) : (
              <strong>{team.tactics.formation}</strong>
            )}
            {moved > 0 && <span className="team-badge">custom</span>}
            {editable && (
              <span className="pitch-mode" role="group" aria-label="What dragging does">
                <button className={mode === "move" ? "active" : ""} onClick={() => setMode("move")}>
                  Move players
                </button>
                <button className={mode === "runs" ? "active" : ""} onClick={() => setMode("runs")}>
                  Draw runs
                </button>
              </span>
            )}
          </div>
          <FormationPitch
            team={team}
            selected={selected}
            editable={editable}
            mode={mode}
            onSelect={(s) => setSelected(selected === s ? null : s)}
            onRun={(slot, x, y) => {
              setSelected(slot);
              onTactics(team.team_id, { set_run: { slot, x, y } });
            }}
            onMove={(slot, x, y) => {
              setSelected(slot);
              onTactics(team.team_id, { move_slot: { slot, x, y } });
            }}
          />
          <p className="muted small">
            Kick-off stations, with depth, breadth and compactness applied.
            Click a player for his details. * = has his own slider overrides.
            {editable && mode === "move" && <> Drag an outfielder to give him his
            own station: he keeps his role, and the sliders still move him with
            the team. A different shape starts from its own stations again.</>}
            {editable && mode === "runs" && <> Drag from an outfielder to draw his
            run. He will mostly run that way when your side has the ball and the
            run is on (he can win the race to it and be found by a pass);
            otherwise he picks his own run into space. Players without an arrow
            choose freely. Attack runs sets how many run at once. A new shape
            clears the runs with the stations.</>}
          </p>
          {editable && moved > 0 && (
            <button className="link-button"
              onClick={() => onTactics(team.team_id, { reset_slots: true })}>
              Reset {moved} moved player{moved === 1 ? "" : "s"} to {team.tactics.formation}
            </button>
          )}
          {editable && runs > 0 && (
            <button className="link-button"
              onClick={() => onTactics(team.team_id, { reset_runs: true })}>
              Remove all {runs} run{runs === 1 ? "" : "s"}
            </button>
          )}

          {player && (
            <div className="player-card">
              <h4>#{player.slot + 1} {player.name ? <><Player name={player.name} />, </> : ""}{player.position}
                {player.rating != null && <span className="muted"> (rating {player.rating >= 0 ? "+" : ""}{player.rating.toFixed(2)})</span>}
                {player.moved && <span className="team-badge">own station</span>}
                {hasRun(player) && <span className="team-badge">run</span>}</h4>
              {editable && hasRun(player) && (
                <button className="link-button"
                  onClick={() => onTactics(team.team_id, { clear_run: player.slot })}>
                  Remove his run
                </button>
              )}
              <div className="player-card-attrs">
                {ATTRS.map((a) => (
                  <div key={a.key} className="player-card-row">
                    <span>{a.title}</span>
                    <Bar value={player[a.key] as number} />
                  </div>
                ))}
              </div>
              <h4>Own sliders</h4>
              {Object.keys(player.overrides).length === 0 ? (
                <p className="muted small">None: follows the team sliders.</p>
              ) : (
                <ul className="override-list">
                  {Object.entries(player.overrides).map(([k, v]) => (
                    <li key={k}>
                      {sliderTitle(k)}{" "}
                      <span className={`bias-${tone(v)}`}>{v.toFixed(2)}×</span>
                      <span className="muted"> (team {(team.tactics[k as Action] as number)?.toFixed(2)})</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </section>

        <section>
          <h3>Tactics {editable ? "" : <span className="muted small">(view only)</span>}</h3>
          <div className="team-sliders">
            {sliderGroup("Shape", SHAPE)}
            {sliderGroup("Attacking", ATTACKING)}
            {sliderGroup("Defending", DEFENDING)}
          </div>
          {editable && (
            <p className="muted small">
              Changes are stored for the rest of the season and apply from your
              next match (or straight away if your match is live).
            </p>
          )}
          {strategySection}
        </section>
      </div>

      <h3>Players</h3>
      <div className="profile-scroll">
        <table className="squad-table">
          <thead>
            <tr>
              <th>#</th>
              <th>Pos</th>
              {squad.some((p) => p.name) && <th>Name</th>}
              {squad.some((p) => p.name) && <th title="Credits per match against his role, this season so far (else the last)">Rating</th>}
              {ATTRS.map((a) => <th key={a.key} title={a.title}>{a.label}</th>)}
              <th>Own sliders</th>
            </tr>
          </thead>
          <tbody>
            {squad.map((p) => (
              <tr
                key={p.slot}
                className={selected === p.slot ? "squad-selected" : ""}
                onClick={() => setSelected(selected === p.slot ? null : p.slot)}
              >
                <td className="muted">{p.slot + 1}</td>
                <td>{p.position}</td>
                {p.name !== undefined && p.name !== "" && <td><Player name={p.name} /></td>}
                {p.name !== undefined && p.name !== "" && (
                  <td>{p.rating == null ? "—" : `${p.rating >= 0 ? "+" : ""}${p.rating.toFixed(2)}`}</td>
                )}
                {ATTRS.map((a) => <td key={a.key}><Bar value={p[a.key] as number} /></td>)}
                <td className="muted small">
                  {Object.entries(p.overrides)
                    .map(([k, v]) => `${sliderTitle(k)} ${v.toFixed(2)}`).join(", ") || "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {tournament.personal && (
        <EvolutionTab season={tournament.season} teamId={team.team_id} compact />
      )}
    </div>
  );
}
