import { Fragment } from "react";
import type { KitDTO, TeamTacticsDTO, Tournament } from "../types/simulation";
import { Club } from "../links";

/** A team's colour as a small dot, as on the pitch. */
export function KitSwatch({ kit }: { kit?: KitDTO }) {
  if (!kit) return null;
  return <span className="kit-swatch" style={{ background: kit.shirt }} />;
}

/** Every numeric slider a team has, in sidebar order. All of them: a partial
 *  profile hides exactly the parameter you are trying to reason about, and the
 *  full header row is abbreviated so it still fits. */
export const PROFILE: { key: keyof TeamTacticsDTO; label: string; title: string }[] = [
  { key: "shoot", label: "Sht", title: "Shoot" },
  { key: "pass_", label: "Pas", title: "Pass" },
  { key: "dribble", label: "Drb", title: "Dribble" },
  { key: "direct", label: "Dir", title: "Direct pass" },
  { key: "one_two", label: "1-2", title: "One-two" },
  { key: "attack_call", label: "Atk", title: "Attack runs" },
  { key: "roaming", label: "Rom", title: "Roaming" },
  { key: "pass_range", label: "Rng", title: "Pass range" },
  { key: "possession", label: "Pos", title: "Possession" },
  { key: "wing_attacks", label: "Wng", title: "Wing attacks" },
  { key: "crossing", label: "Crs", title: "Crosses" },
  { key: "lofted", label: "Air", title: "Lofted balls" },
  { key: "risk", label: "Rsk", title: "Risk" },
  { key: "tempo", label: "Tmp", title: "Tempo" },
  { key: "press_aggression", label: "PrA", title: "Press aggression" },
  { key: "pressing", label: "Prs", title: "Press numbers" },
  { key: "man_marking", label: "Man", title: "Man marking" },
  { key: "defensive_depth", label: "DDp", title: "Defensive depth" },
  { key: "offensive_depth", label: "ADp", title: "Attacking depth" },
  { key: "breadth", label: "Brd", title: "Breadth" },
  { key: "compactness", label: "Cmp", title: "Compactness" },
];

export const sliderTitle = (key: string) =>
  PROFILE.find((p) => p.key === key)?.title ?? key;

export function tone(value: number): string {
  // Three buckets rather than a gradient: the point is to spot a team's
  // extremes at a glance, not to read the number off the colour.
  if (value >= 1.25) return "high";
  if (value <= 0.75) return "low";
  return "mid";
}

/** Every team's sliders, League 1 first, each league in table order. */
export function ProfilesTab({ tournament }: { tournament: Tournament | null }) {
  if (!tournament) {
    return <p className="muted">Create a tournament first (Tournament tab).</p>;
  }
  const tablePlace = new Map<number, number>();
  for (const d of tournament.divisions) {
    d.table.forEach((row, i) => tablePlace.set(row.team_id, i));
  }
  const teams = [...tournament.teams].sort(
    (a, b) => a.division - b.division
      || (tablePlace.get(a.team_id) ?? 0) - (tablePlace.get(b.team_id) ?? 0),
  );
  const columns = PROFILE.length + 3;

  return (
    <div className="profiles">
      <div className="page-sub">Tactical profiles, season {tournament.season}.</div>
      <p className="muted">
        1.00 is neutral. <span className="bias-high">Green</span> is 1.25 or
        more, <span className="bias-low">red</span> 0.75 or less. Path is the
        team's league each season, oldest first.
      </p>
      <div className="profile-scroll">
        <table className="profile-table">
          <thead>
            <tr>
              <th>Team</th>
              {PROFILE.map((p) => (
                <th key={p.key} title={p.title}>{p.label}</th>
              ))}
              <th>Shape</th>
              <th title="League each season, oldest first">Path</th>
            </tr>
          </thead>
          <tbody>
            {teams.map((t, i) => (
              <Fragment key={t.team_id}>
                {(i === 0 || teams[i - 1].division !== t.division) && (
                  <tr key={`league-${t.division}`} className="profile-league">
                    <td colSpan={columns}>League {t.division}</td>
                  </tr>
                )}
                <tr className={t.is_user ? "user-row" : ""}>
                  <td><KitSwatch kit={t.kit} /><Club name={t.name} /></td>
                  {PROFILE.map((p) => {
                    const v = t.tactics[p.key] as number;
                    return (
                      <td key={p.key} className={`bias-${tone(v)}`}>
                        {v.toFixed(2)}
                      </td>
                    );
                  })}
                  <td className="muted">{t.tactics.formation}</td>
                  <td className="muted">{t.division_history.join("→")}</td>
                </tr>
              </Fragment>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
