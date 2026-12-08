import { useCallback, useEffect, useMemo, useState } from "react";
import { apiFetch } from "../api";

/** Transfers (v0.1.0, 2026-12-07, Workplan task 6.11): the window at every season's end. Clubs get money, players are
 * sold for money (no swaps), every club buys and sells at most 5 a window, squads stay between 22 and 32. AI clubs
 * make offers for your players, you buy any other club's player, and you can offer one of yours to the AI clubs. */

interface ClubMoney { club: string; club_index: number; league: number; user: boolean; money: number; squad: number;
  reserve: number | null;
  bought: number; sold: number; money_before: number | null; income: number | null }
interface Move { season: number; name: string; position: string; frm: string; to: string; price: number; by: string }
interface Offer { index: number; club: string; name: string | null; id: number; position: string | null;
  money: number; asked: boolean; answer: string | null }
interface Mine { id: number; name: string; position: string; share: number; value: number;
  eleven: boolean; moved: boolean; can_leave: boolean }
interface Market { club: string; club_index: number; league: number; id: number; name: string; position: string;
  share: number; price: number; eleven: boolean; club_sold_out: boolean }
interface TransfersView { enabled: boolean; league_mode: boolean; open: boolean; season: number | null;
  bought: number; sold: number; max_buys: number; max_sells: number; squad_min: number; squad_max: number;
  clubs: ClubMoney[]; moves: Move[]; offers: Offer[]; mine: Mine[]; market: Market[] }

const POSITIONS: Record<string, string> = { G: "Keeper", D: "Defender", M: "Midfielder", F: "Forward" };
const words = (s: number) => (s >= 0.9 ? "outstanding" : s >= 0.7 ? "very good" : s >= 0.3 ? "steady"
  : s >= 0.1 ? "below his level" : "struggling");
const m = (v: number | null | undefined) => (v == null ? "—" : `${v.toFixed(1)} m`);
const top = (s: number) => `top ${Math.max(1, Math.round(100 * (1 - s)))}%`;

export function TransfersTab({ season, windowOpen, onChange }:
  { season: number; windowOpen: boolean; onChange: () => void }) {
  const [data, setData] = useState<TransfersView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [position, setPosition] = useState("F");
  const [league, setLeague] = useState("all");
  const [search, setSearch] = useState("");
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      const res = await apiFetch("/tournament/transfers");
      if (!res.ok) throw new Error((await res.json().catch(() => null))?.detail ?? `Request failed (${res.status})`);
      setData(await res.json());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);
  useEffect(() => { void load(); }, [load, season, windowOpen]);

  const post = async (path: string, body: object, done: string) => {
    setBusy(true);
    try {
      const res = await apiFetch(path, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body) });
      const out = await res.json().catch(() => null);
      if (!res.ok) throw new Error(out?.detail ?? `Request failed (${res.status})`);
      setData(out);
      setNote(done);
      setError(null);
      onChange();
    } catch (e) {
      setNote(null);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const me = data?.clubs.find((c) => c.user);
  const leagues = useMemo(() => [...new Set((data?.market ?? []).map((p) => p.league))].sort(), [data]);
  const mine = useMemo(() => (data?.mine ?? []).filter((p) => p.position === position)
    .sort((a, b) => b.share - a.share), [data, position]);
  const market = useMemo(() => {
    const q = search.trim().toLowerCase();
    return (data?.market ?? []).filter((p) => p.position === position && (league === "all" || String(p.league) === league)
      && (!q || p.name.toLowerCase().includes(q) || p.club.toLowerCase().includes(q)))
      .sort((a, b) => b.share - a.share);
  }, [data, position, league, search]);

  if (!data) return error ? <p className="error">{error}</p> : <p className="muted">Loading the transfers…</p>;
  if (!data.enabled) return <p className="muted">Transfers are switched off in this game (TL_TRANSFERS=0).</p>;

  const counts = (pos: string) => data.mine.filter((p) => p.position === pos).length;
  const openOffer = (id: number) => data.offers.some((o) => o.id === id && o.answer == null);
  const canBuy = me != null && data.bought < data.max_buys && me.squad < data.squad_max;
  const canSell = data.sold < data.max_sells;

  return (
    <div className="profiles">
      <div className="page-sub">
        {data.open ? `The window is open after season ${data.season}.` : data.season
          ? `The last window was after season ${data.season}.` : "No window yet."}{" "}
        <button className="link-button" onClick={() => void load()}>Refresh</button>
      </div>

      {me && (
        <div className="stat-tiles">
          <div className="stat-tile"><span className="stat-label">Money</span><span className="stat-value">{m(me.money)}</span>
            {me.reserve != null && <span className="stat-note">AI clubs keep {me.reserve.toFixed(1)} m in hand</span>}</div>
          <div className="stat-tile"><span className="stat-label">Squad</span><span className="stat-value">{me.squad}</span>
            <span className="stat-note">{Object.keys(POSITIONS).map((k) => `${counts(k)} ${k}`).join(" · ")}
              {" "}({data.squad_min} to {data.squad_max})</span></div>
          <div className="stat-tile"><span className="stat-label">Bought</span>
            <span className="stat-value">{data.bought}<small> / {data.max_buys}</small></span></div>
          <div className="stat-tile"><span className="stat-label">Sold</span>
            <span className="stat-value">{data.sold}<small> / {data.max_sells}</small></span></div>
        </div>
      )}

      <details className="explain">
        <summary>How the market works</summary>
        <p className="small muted">
          The window opens when you end a season and closes when you start the next one. Every club gets money
          {data.league_mode ? " by its place (1st 12 m down to last 5 m)"
            : " by the league it will play in (League 1 12 m, 2 9 m, 3 7 m, 4 5 m)"} and a prize for 1st (2 m) or 2nd
          (1 m). Players are sold for money and join the buyer with their minds. The AI clubs trade like a market: a
          buyer works out how much better a player would make its team (or the cover he adds where it is short) and
          bids at most three quarters of that, since one season's rating is half luck; a seller works out what it
          loses, and a starter goes for at least 0.65 of his value; both keep half a season's income in hand, so money
          below that counts double. A deal happens when the buyer's top price reaches the seller's lowest. Every club,
          yours too, buys at most {data.max_buys} and sells at most {data.max_sells} players a window, and a squad stays
          between {data.squad_min} and {data.squad_max} players, with at least 2 keepers, 6 defenders, 6 midfielders
          and 3 forwards. An AI club sells to you at its lowest price plus a fifth.
        </p>
      </details>
      {error && <p className="error">{error}</p>}
      {note && <p className="small">{note}</p>}

      {data.offers.length > 0 && <>
        <h3>Offers for your players</h3>
        <ul className="small">
          {data.offers.map((o) => (
            <li key={o.index}>
              <b>{o.club}</b> {o.asked ? "answers your offer for" : "wants"} {o.name ?? "your player"}
              {o.position ? ` (${o.position})` : ""} and pays {m(o.money)}. {o.answer ? <i>{o.answer}</i>
                : data.open && <>
                  <button className="act primary" disabled={busy || !canSell} onClick={() => void post("/tournament/transfers/offer",
                    { index: o.index, accept: true }, `You sold ${o.name ?? "him"} to ${o.club}.`)}>Accept</button>{" "}
                  <button className="act" disabled={busy} onClick={() => void post("/tournament/transfers/offer",
                    { index: o.index, accept: false }, "Offer declined.")}>Decline</button></>}
            </li>
          ))}
        </ul>
      </>}

      {data.open && me && <>
        <div className="tab-bar" style={{ flexWrap: "wrap", alignItems: "center", gap: 8 }}>
          {Object.entries(POSITIONS).map(([k, v]) => (
            <button key={k} className={position === k ? "tab active" : "tab"} onClick={() => setPosition(k)}>{v}s</button>
          ))}
        </div>

        <h3 className="section-title">Sell <span className="muted small">your {POSITIONS[position].toLowerCase()}s; the AI club that bids
          most for him makes an offer, which you can accept or decline</span></h3>
        <table className="league-table tx-table">
          <thead>
            <tr><th>Player</th><th>Rating</th><th title="In your league eleven">XI</th><th>Value</th><th></th></tr>
          </thead>
          <tbody>
            {mine.map((p) => (
              <tr key={p.id}>
                <td>{p.name}</td>
                <td className="small">{words(p.share)} ({top(p.share)})</td>
                <td>{p.eleven ? "yes" : ""}</td>
                <td>{m(p.value)}</td>
                <td>
                  {p.moved ? <i className="small">moved this window</i>
                    : !p.can_leave ? <i className="small">squad too small</i>
                    : openOffer(p.id) ? <i className="small">offer open</i>
                    : <button className="act" disabled={busy || !canSell} onClick={() => void post("/tournament/transfers/sell",
                        { id: p.id }, `You offered ${p.name} to the clubs; see the offers above.`)}>Offer to clubs</button>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        <h3 className="section-title">Buy <span className="muted small">other clubs' {POSITIONS[position].toLowerCase()}s, best first</span></h3>
        <div className="tab-bar" style={{ flexWrap: "wrap", alignItems: "center", gap: 8 }}>
          {leagues.length > 1 && <select value={league} onChange={(e) => setLeague(e.target.value)}>
            <option value="all">All leagues</option>
            {leagues.map((d) => <option key={d} value={String(d)}>League {d}</option>)}
          </select>}
          <input placeholder="Search a name or club" value={search} onChange={(e) => setSearch(e.target.value)} />
        </div>
        <table className="league-table tx-table">
          <thead>
            <tr><th>Player</th><th>Club</th>{leagues.length > 1 && <th>Lg</th>}<th>Rating</th>
              <th title="In his club's league eleven">XI</th><th>Price</th><th></th></tr>
          </thead>
          <tbody>
            {market.slice(0, 60).map((p) => (
              <tr key={`${p.club_index}-${p.id}`}>
                <td>{p.name}</td><td>{p.club}</td>{leagues.length > 1 && <td>{p.league}</td>}
                <td className="small">{words(p.share)} ({top(p.share)})</td>
                <td>{p.eleven ? "yes" : ""}</td>
                <td>{m(p.price)}</td>
                <td>
                  {p.club_sold_out ? <i className="small">club sold {data.max_sells}</i>
                    : <button className="act primary" disabled={busy || !canBuy || p.price > me.money}
                        onClick={() => void post("/tournament/transfers/buy", { club_index: p.club_index, id: p.id },
                          `You bought ${p.name} from ${p.club}.`)}>Buy</button>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {market.length > 60 && <p className="small muted">The 60 best of {market.length}; narrow the list to see more.</p>}
      </>}

      <h3>Moves {data.season ? `after season ${data.season}` : ""}</h3>
      {data.moves.length === 0 ? <p className="muted">No transfers yet.</p> : (
        <ul className="small">
          {data.moves.map((x, k) => (
            <li key={k}><b>{x.name}</b> ({x.position}) {x.frm} → {x.to} for {m(x.price)}
              {x.by !== "AI" ? ` (${x.by})` : ""}</li>
          ))}
        </ul>
      )}

      <h3>Clubs</h3>
      <table className="league-table tx-table">
        <thead><tr><th>Club</th>{!data.league_mode && <th>Lg</th>}<th>Squad</th><th>Bought</th><th>Sold</th>
          <th>Before</th><th>Income</th><th>Now</th></tr></thead>
        <tbody>
          {[...data.clubs].sort((a, b) => a.league - b.league || b.money - a.money).map((c) => (
            <tr key={c.club_index} className={c.user ? "user-row" : undefined}>
              <td>{c.club}{c.user ? " (you)" : ""}</td>{!data.league_mode && <td>{c.league}</td>}
              <td>{c.squad}</td><td>{c.bought || ""}</td><td>{c.sold || ""}</td>
              <td>{m(c.money_before)}</td><td>{m(c.income)}</td><td>{m(c.money)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
