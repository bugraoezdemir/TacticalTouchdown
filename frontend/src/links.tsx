import { createContext, useContext, useEffect, useState } from "react";
import type { ReactNode } from "react";
import { apiFetch } from "./api";

/** Names are links everywhere (task 6.17; the user: "the more clickable teams and players across the interface, the
 *  better. Clicking can simply navigate to their own page."). The game's roster maps every player's and club's name
 *  to its page (#player/<club>/<id>, #club/<club>); <Player name> and <Club name> render a name as a link when it is
 *  known, as plain text otherwise. Names are unique in a game (ladder_live.name_for). */

export interface Roster {
  players: Map<string, [number, number]>;
  clubs: Map<string, number>;
}

const EMPTY: Roster = { players: new Map(), clubs: new Map() };
const RosterContext = createContext<Roster>(EMPTY);

export const playerHref = (club: number, id: number) => `#player/${club}/${id}`;
export const clubHref = (club: number) => `#club/${club}`;

/** Loads the roster whenever `version` changes (a new matchday, season or game: transfers and the draft change it). */
export function RosterProvider({ enabled, version, children }: { enabled: boolean; version: string; children: ReactNode }) {
  const [roster, setRoster] = useState<Roster>(EMPTY);
  useEffect(() => {
    if (!enabled) {
      setRoster(EMPTY);
      return;
    }
    let live = true;
    void apiFetch("/tournament/roster")
      .then((r) => (r.ok ? r.json() : null))
      .then((d: { players: [string, number, number][]; clubs: [string, number][] } | null) => {
        if (!live || !d) return;
        setRoster({
          players: new Map(d.players.map(([n, c, i]) => [n, [c, i]])),
          clubs: new Map(d.clubs.map(([n, c]) => [n, c])),
        });
      })
      .catch(() => undefined);
    return () => { live = false; };
  }, [enabled, version]);
  return <RosterContext.Provider value={roster}>{children}</RosterContext.Provider>;
}

export const useRoster = () => useContext(RosterContext);

/** A player's name; a link to his page when the game knows him. club/id: when the caller knows them already. */
export function Player({ name, club, id, children }: { name: string; club?: number; id?: number; children?: ReactNode }) {
  const r = useRoster();
  const key = club !== undefined && id !== undefined ? [club, id] as [number, number] : r.players.get(name);
  const text = children ?? name;
  if (!key) return <>{text}</>;
  return (
    <a className="name-link" href={playerHref(key[0], key[1])} onClick={(e) => e.stopPropagation()}>{text}</a>
  );
}

/** A club's name; a link to its page when the game knows it. */
export function Club({ name, club, children }: { name: string; club?: number; children?: ReactNode }) {
  const r = useRoster();
  const ci = club ?? r.clubs.get(name);
  const text = children ?? name;
  if (ci === undefined) return <>{text}</>;
  return <a className="name-link" href={clubHref(ci)} onClick={(e) => e.stopPropagation()}>{text}</a>;
}
