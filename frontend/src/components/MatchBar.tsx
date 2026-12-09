import type { ReactNode } from "react";
import type { Tournament } from "../types/simulation";
import { Club } from "../links";

interface Props {
  tournament: Tournament;
  busy: boolean;
  /** A league match of the user's is on the page (live or over). */
  shown: boolean;
  /** The match on the page is over. */
  over: boolean;
  onNextMatch: () => void;
  onSeason: () => void;
  onTransfers: () => void;
  onNextDay: () => void;
}

/** The Match page's line about the season (task 6.20; the user: "During the seasons, we also need a next match
 *  button ... One should be able to do it directly from the match tab."): the fixture, the matchday's other games
 *  after full time, then the next match; the season end and the window lead to their pages. */
export function MatchBar({ tournament: t, busy, shown, over, onNextMatch, onSeason, onTransfers, onNextDay }: Props) {
  const name = (id: number) => { const n = t.teams.find((x) => x.team_id === id)?.name; return n ? <Club name={n} /> : "?"; };
  const next = t.fixtures.find((f) => f.involves_user && f.matchday === t.current_matchday && !f.played);
  const job = t.sim_job;
  const running = job?.running === true;
  // the last matchday still training behind the page (not this one's games, which wait for the user's match)
  const behind = running && job != null && job.matchday !== t.current_matchday;
  const md = behind && job ? job.matchday : Math.min(t.current_matchday, t.matchdays);
  const where = t.window_open ? `Season ${t.season - 1} is over · transfer window`
    : `Season ${t.season} · Matchday ${md} of ${t.matchdays}`;
  const progress = running && job ? `${job.done} of ${job.total} games done` : "";

  let text: ReactNode;
  let action: { label: string; go: () => void; primary?: boolean } | null = null;
  let second: { label: string; go: () => void } | null = null;
  if (t.window_open) {
    const days = t.window_days ?? 7;
    text = t.window_day == null ? "The season is over and the transfer window is open."
      : t.window_done ? `The transfer window's ${days} days are over: start the new season from the Season page.`
      : `The transfer window is open: day ${t.window_day} of ${days}.`;
    if (t.window_day != null && !t.window_done) {
      action = { label: t.window_day === days ? "End the last day" : "Next day", go: onNextDay, primary: true };
      second = { label: "Transfers", go: onTransfers };
    } else if (t.window_done) {
      action = { label: "To the Season page", go: onSeason, primary: true };
      second = { label: "Transfers", go: onTransfers };
    } else {
      action = { label: "Transfers", go: onTransfers, primary: true };
    }
  } else if (t.finished) {
    text = `Season ${t.season} is over.`;
    action = { label: "To the season end", go: onSeason, primary: true };
  } else if (shown && over) {
    if (running) {
      text = `Full time. The matchday's other games and the training: ${progress}.`;
    } else if (next) {
      text = <>Next: {name(next.home_id)} v {name(next.away_id)}.</>;
      action = { label: "Next match", go: onNextMatch, primary: true };
    } else {
      text = "Full time.";
      action = { label: "Season", go: onSeason };
    }
  } else if (!shown && behind) {
    text = `The clubs are still training: ${progress}. Your match loads when they are done.`;
  } else if (!shown && next) {
    text = <>Loading {name(next.home_id)} v {name(next.away_id)}…</>;
  } else {
    text = "";
  }

  return (
    <div className="match-bar" role="status">
      <span className="match-bar-where">{where}</span>
      <span className="match-bar-text">{text}</span>
      {running && job && job.total > 0 && (
        <span className="match-bar-meter" aria-hidden="true">
          <span style={{ width: `${Math.round((100 * job.done) / job.total)}%` }} />
        </span>
      )}
      {action && (
        <button type="button" className={`act${action.primary ? " primary" : ""}`} disabled={busy}
          onClick={action.go}>
          {action.label}
        </button>
      )}
      {second && (
        <button type="button" className="act" disabled={busy} onClick={second.go}>
          {second.label}
        </button>
      )}
    </div>
  );
}
