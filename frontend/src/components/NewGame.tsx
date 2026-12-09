import { useEffect, useState } from "react";
import { apiFetch } from "../api";

export type Mode = "ladder" | "league";

interface StartClub {
  name: string;
  league: number | null;
}

interface Props {
  busy: boolean;
  /** The first game (true) or one in place of the game kept (false). */
  first: boolean;
  onStart: (mode: Mode, club: string) => void;
  onCancel?: () => void;
}

const MODES: { mode: Mode; title: string; text: string }[] = [
  {
    mode: "ladder",
    title: "Ladder",
    text: "24 clubs in 4 leagues of 6, home and away. Two go up and two go down each season.",
  },
  {
    mode: "league",
    title: "League",
    text: "18 clubs in one league, home and away: 34 matchdays a season.",
  },
];

/** The browser game's new game (v0.1.0): the mode, then the club to manage. Every club starts with the minds of a
 *  game played over many seasons, in the league it reached there. */
export function NewGame({ busy, first, onStart, onCancel }: Props) {
  const [clubs, setClubs] = useState<Record<Mode, StartClub[]> | null>(null);
  const [mode, setMode] = useState<Mode>("ladder");
  const [club, setClub] = useState("Freiburg");
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    void apiFetch("/tournament/start-clubs")
      .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
      .then(setClubs)
      .catch(() => setFailed(true));
  }, []);

  const list = clubs?.[mode] ?? [];
  const inMode = list.some((c) => c.name === club);
  const leagues = [...new Set(list.map((c) => c.league))];

  return (
    <div className="new-game">
      {first ? (
        <>
          <h2>A new game</h2>
          <p className="muted">
            You manage one club: its tactics, its strategy and its transfers. Every club's players have minds of
            their own that learn from every match and every training game, so the clubs change as the seasons go
            by. Every club starts with the minds of a game played over many seasons, in the league it reached
            there.
          </p>
        </>
      ) : (
        <p className="muted">A new game replaces the one you have.</p>
      )}
      <div className="new-game-modes">
        {MODES.map((m) => (
          <button
            key={m.mode}
            type="button"
            className={`new-game-mode${mode === m.mode ? " chosen" : ""}`}
            aria-pressed={mode === m.mode}
            onClick={() => setMode(m.mode)}
          >
            <strong>{m.title}</strong>
            <span>{m.text}</span>
          </button>
        ))}
      </div>
      {failed && <div className="error">The clubs could not be loaded.</div>}
      {clubs && (
        <label className="new-game-club">
          Your club{" "}
          <select value={inMode ? club : ""} onChange={(e) => setClub(e.target.value)}>
            {!inMode && <option value="" disabled>Choose a club</option>}
            {leagues.map((lg) => (
              <optgroup key={String(lg)} label={lg === null || mode === "league" ? "Clubs" : `League ${lg}`}>
                {list.filter((c) => c.league === lg).sort((a, b) => a.name.localeCompare(b.name)).map((c) => (
                  <option key={c.name} value={c.name}>{c.name}</option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
      )}
      <div className="tournament-actions">
        <button
          type="button"
          className="primary"
          disabled={busy || !clubs || !inMode}
          onClick={() => onStart(mode, club)}
        >
          {busy ? "Starting…" : `Start: ${inMode ? club : "choose a club"}, ${mode === "ladder" ? "Ladder" : "League"}`}
        </button>
        {onCancel && (
          <button type="button" disabled={busy} onClick={onCancel}>Cancel</button>
        )}
      </div>
    </div>
  );
}
