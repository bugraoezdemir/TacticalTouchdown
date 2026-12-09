import { useCallback, useEffect, useMemo, useState } from "react";
import { apiFetch } from "../api";
import { Club, Player } from "../links";

/** Transfers (v0.1.0, 2026-12-07, Workplan task 6.11): the window at every season's end. Clubs get money, players are
 * sold for money (no swaps), every club buys and sells at most 5 a window, squads stay between 22 and 32. AI clubs
 * make offers for your players, you buy any other club's player, and you can offer one of yours to the AI clubs.
 * By days (task 6.18): the window lasts a week; each day the clubs make offers, a player's asking price moves with the
 * offers he draws (you see how many, not how much), and the first offer at the asking price buys. */

interface ClubMoney { club: string; club_index: number; league: number; user: boolean; money: number; squad: number;
  reserve: number | null;
  bought: number; sold: number; money_before: number | null; income: number | null }
interface Move { season: number; name: string; position: string; frm: string; to: string; price: number; by: string;
  day?: number | null }
interface Offer { index: number; club: string; name: string | null; id: number; position: string | null;
  money: number; asked: boolean; answer: string | null; day?: number | null }
interface Mine { id: number; name: string; position: string; share: number; value: number;
  eleven: boolean; moved: boolean; can_leave: boolean; offers?: number }
interface Market { club: string; club_index: number; league: number; id: number; name: string; position: string;
  share: number; price: number; eleven: boolean; club_sold_out: boolean; offers?: number; trend?: number;
  bid_today?: boolean }
interface Bid { club: string; club_index: number; id: number; name: string; money: number; day: number;
  answer: string | null }
interface TransfersView { enabled: boolean; league_mode: boolean; open: boolean; season: number | null;
  bought: number; sold: number; max_buys: number; max_sells: number; squad_min: number; squad_max: number;
  clubs: ClubMoney[]; moves: Move[]; offers: Offer[]; mine: Mine[]; market: Market[];
  day?: number | null; days?: number; done?: boolean; bids?: Bid[] }

const POSITIONS: Record<string, string> = { G: "Keeper", D: "Defender", M: "Midfielder", F: "Forward" };
const words = (s: number) => (s >= 0.9 ? "outstanding" : s >= 0.7 ? "very good" : s >= 0.3 ? "steady"
  : s >= 0.1 ? "below his level" : "struggling");
const m = (v: number | null | undefined) => (v == null ? "—" : `${v.toFixed(1)} m`);
const top = (s: number) => `top ${Math.max(1, Math.round(100 * (1 - s)))}%`;

export function TransfersTab({ season, windowOpen, day, onChange }:
  { season: number; windowOpen: boolean; day?: number | null; onChange: () => void }) {
  const [data, setData] = useState<TransfersView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [position, setPosition] = useState("F");
  const [league, setLeague] = useState("all");
  const [search, setSearch] = useState("");
  const [busy, setBusy] = useState(false);
  const [bidFor, setBidFor] = useState<string | null>(null);   // the market row with its offer box open
  const [amount, setAmount] = useState("");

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
  useEffect(() => { void load(); }, [load, season, windowOpen, day]);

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
  const days = data.days ?? 7;
  const trading = data.open && !data.done;
  const arrow = (t?: number) => (t === 1 ? <span className="trend up" title="Dearer than yesterday">▲</span>
    : t === -1 ? <span className="trend down" title="Cheaper than yesterday">▼</span> : null);

  return (
    <div className="profiles">
      <div className="page-sub">
        {data.open ? `The window is open after season ${data.season}.` : data.season
          ? `The last window was after season ${data.season}.` : "No window yet."}{" "}
        <button className="link-button" onClick={() => void load()}>Refresh</button>
      </div>

      {data.open && data.day != null && (
        <div className="window-day">
          <span className="window-day-count">Day {data.day} <small>of {days}</small></span>
          <span className="window-day-dots" aria-hidden="true">
            {Array.from({ length: days }, (_, i) => (
              <span key={i} className={i + 1 < data.day! || data.done ? "past" : i + 1 === data.day ? "now" : ""} />
            ))}
          </span>
          <span className="window-day-text small">
            {data.done ? `The window's days are over. Start season ${(data.season ?? 0) + 1} from the Season page.`
              : data.day === days ? "The last day: tonight each club takes the best offer that reaches its lowest price."
              : "Clubs make their offers each morning; offers below the asking price get their answer tonight."}
          </span>
          {trading && (
            <button className="act primary" disabled={busy}
              onClick={() => void post("/tournament/transfers/next-day", {},
                data.day === days ? "The window's last evening is over." : `Day ${(data.day ?? 0) + 1} begins.`)}>
              {data.day === days ? "End the last day" : "Next day"}
            </button>
          )}
        </div>
      )}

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
          and 3 forwards.
        </p>
        <p className="small muted">
          The window lasts {days} days; you move on with Next day. On the first day an AI club asks 1.3 times its
          lowest price for a player. Each morning every AI club makes an offer for the player who suits it best: at
          the asking price it buys him at once (the first offer buys; if several clubs offer the same morning, the one
          ready to pay most gets him and pays the next one's top price), below it the offer waits for the evening. In
          the evening the club takes the best offer that reaches what it would ask tomorrow and declines the others.
          Then the prices move: a player wanted by several clubs gets dearer, any other player cheaper, down to his
          club's lowest price on the last day, when the clubs take any offer that reaches it. You see how many offers
          a player drew today, not how much they were. You buy at the asking price at once, or offer less and get
          the answer in the evening. Offers for your players are open for the day. If you start the next season
          early, the clubs trade on through the days left.
        </p>
      </details>
      {error && <p className="error">{error}</p>}
      {note && <p className="small">{note}</p>}

      {data.offers.length > 0 && <>
        <h3>Offers for your players</h3>
        <ul className="small">
          {data.offers.map((o) => (
            <li key={o.index}>
              <b><Club name={o.club} /></b> {o.asked ? "answers your offer for" : "wants"} {o.name ? <Player name={o.name} /> : "your player"}
              {o.position ? ` (${o.position})` : ""} and pays {m(o.money)}{o.day ? <span className="muted"> (day {o.day})</span> : ""}. {o.answer ? <i>{o.answer}</i>
                : trading && <>
                  <button className="act primary" disabled={busy || !canSell} onClick={() => void post("/tournament/transfers/offer",
                    { index: o.index, accept: true }, `You sold ${o.name ?? "him"} to ${o.club}.`)}>Accept</button>{" "}
                  <button className="act" disabled={busy} onClick={() => void post("/tournament/transfers/offer",
                    { index: o.index, accept: false }, "Offer declined.")}>Decline</button></>}
            </li>
          ))}
        </ul>
      </>}

      {(data.bids ?? []).length > 0 && <>
        <h3>Your offers</h3>
        <ul className="small">
          {[...(data.bids ?? [])].reverse().map((b, k) => (
            <li key={k}>Day {b.day}: {m(b.money)} for <Player name={b.name} /> of <Club name={b.club} club={b.club_index} />:{" "}
              {b.answer ? <i>{b.answer}</i> : <i className="muted">waits for the evening</i>}</li>
          ))}
        </ul>
      </>}

      {trading && me && <>
        <div className="tab-bar" style={{ flexWrap: "wrap", alignItems: "center", gap: 8 }}>
          {Object.entries(POSITIONS).map(([k, v]) => (
            <button key={k} className={position === k ? "tab active" : "tab"} onClick={() => setPosition(k)}>{v}s</button>
          ))}
        </div>

        <h3 className="section-title">Sell <span className="muted small">your {POSITIONS[position].toLowerCase()}s; the AI club that bids
          most for him makes an offer, which you can accept or decline</span></h3>
        <table className="league-table tx-table">
          <thead>
            <tr><th>Player</th><th>Rating</th><th title="In your league eleven">XI</th><th>Value</th>
              <th title="Offers the clubs made for him today">Offers</th><th></th></tr>
          </thead>
          <tbody>
            {mine.map((p) => (
              <tr key={p.id}>
                <td><Player name={p.name} /></td>
                <td className="small">{words(p.share)} ({top(p.share)})</td>
                <td>{p.eleven ? "yes" : ""}</td>
                <td>{m(p.value)}</td>
                <td>{p.offers || ""}</td>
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
              <th title="In his club's league eleven">XI</th><th title="Today's asking price">Price</th>
              <th title="Offers the clubs made for him today (how many, not how much)">Offers</th><th></th></tr>
          </thead>
          <tbody>
            {market.slice(0, 60).map((p) => (
              <tr key={`${p.club_index}-${p.id}`}>
                <td><Player name={p.name} club={p.club_index} id={p.id} /></td><td><Club name={p.club} club={p.club_index} /></td>{leagues.length > 1 && <td>{p.league}</td>}
                <td className="small">{words(p.share)} ({top(p.share)})</td>
                <td>{p.eleven ? "yes" : ""}</td>
                <td>{m(p.price)} {arrow(p.trend)}</td>
                <td>{p.offers || ""}</td>
                <td className="tx-actions">
                  {p.club_sold_out ? <i className="small">club sold {data.max_sells}</i> : <>
                    <button className="act primary" disabled={busy || !canBuy || p.price > me.money}
                      onClick={() => void post("/tournament/transfers/buy", { club_index: p.club_index, id: p.id },
                        `You bought ${p.name} from ${p.club}.`)}>Buy</button>{" "}
                    {p.bid_today ? <i className="small">offer sent</i>
                      : bidFor === `${p.club_index}-${p.id}` ? (
                        <form className="tx-bid" onSubmit={(e) => {
                          e.preventDefault();
                          const v = Number(amount);
                          if (!(v > 0)) return;
                          setBidFor(null);
                          void post("/tournament/transfers/bid", { club_index: p.club_index, id: p.id, money: v },
                            v >= p.price ? `You bought ${p.name} from ${p.club}.`
                              : `You offered ${v.toFixed(2)} m for ${p.name}; ${p.club} answers tonight.`);
                        }}>
                          <input type="number" step="0.05" min="0.1" value={amount} autoFocus
                            onChange={(e) => setAmount(e.target.value)} aria-label="Your offer in millions" />
                          <button className="act" type="submit" disabled={busy}>Send</button>
                          <button className="link-button" type="button" onClick={() => setBidFor(null)}>cancel</button>
                        </form>)
                      : <button className="act" disabled={busy || !canBuy}
                          onClick={() => { setBidFor(`${p.club_index}-${p.id}`); setAmount((0.85 * p.price).toFixed(2)); }}>
                          Offer…</button>}
                  </>}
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
            <li key={k}>{x.day ? <span className="muted">Day {x.day}: </span> : null}<b><Player name={x.name} /></b> ({x.position}) <Club name={x.frm} /> → <Club name={x.to} /> for {m(x.price)}
              {x.by === "you (bought)" ? " (you bought him)" : x.by === "you (sold)" ? " (you sold him)"
                : x.by !== "AI" ? ` (${x.by})` : ""}</li>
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
              <td><Club name={c.club} club={c.club_index} />{c.user ? " (you)" : ""}</td>{!data.league_mode && <td>{c.league}</td>}
              <td>{c.squad}</td><td>{c.bought || ""}</td><td>{c.sold || ""}</td>
              <td>{m(c.money_before)}</td><td>{m(c.income)}</td><td>{m(c.money)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
