import { useEffect, useRef } from "react";
import type { MutableRefObject } from "react";
import { FRAME_HEAD } from "../hooks/useSimulation";
import type { Playback } from "../hooks/useSimulation";
import type { GameStateDTO, KitDTO } from "../types/simulation";

// Pitch dimensions in metres (engine coordinate system)
const PW = 105;
const PH = 68;
const SCALE = 7.2;
const PAD = 36;
const CANVAS_W = PW * SCALE + PAD * 2;
const CANVAS_H = PH * SCALE + PAD * 2;
const GOAL_HALF = 3.66;
const GOAL_DEPTH = 2.2;        // the net's depth behind the goal line
const BAR_H = 2.44;            // the crossbar's height (a ball above it is not in the goal)

function mx(x: number) { return PAD + x * SCALE; }
function my(y: number) { return PAD + y * SCALE; }

function drawPitch(ctx: CanvasRenderingContext2D) {
  // Background
  ctx.fillStyle = "#2d8a2d";
  ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

  // Alternating grass stripes
  for (let i = 0; i < 7; i++) {
    ctx.fillStyle = i % 2 === 0 ? "#2d8a2d" : "#319631";
    ctx.fillRect(mx(i * (PW / 7)), my(0), (PW / 7) * SCALE, PH * SCALE);
  }

  ctx.strokeStyle = "rgba(255,255,255,0.9)";
  ctx.lineWidth = 1.5;

  // Pitch boundary
  ctx.strokeRect(mx(0), my(0), PW * SCALE, PH * SCALE);

  // Halfway line
  ctx.beginPath(); ctx.moveTo(mx(52.5), my(0)); ctx.lineTo(mx(52.5), my(PH)); ctx.stroke();

  // Centre circle (r = 9.15 m)
  ctx.beginPath(); ctx.arc(mx(52.5), my(34), 9.15 * SCALE, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = "rgba(255,255,255,0.9)";
  ctx.beginPath(); ctx.arc(mx(52.5), my(34), 3, 0, Math.PI * 2); ctx.fill();

  // Penalty areas (16.5 m deep, 40.3 m wide)
  ctx.strokeRect(mx(0), my(34 - 20.15), 16.5 * SCALE, 40.3 * SCALE);
  ctx.strokeRect(mx(PW - 16.5), my(34 - 20.15), 16.5 * SCALE, 40.3 * SCALE);

  // Goal areas (5.5 m deep, 18.3 m wide)
  ctx.strokeRect(mx(0), my(34 - 9.15), 5.5 * SCALE, 18.3 * SCALE);
  ctx.strokeRect(mx(PW - 5.5), my(34 - 9.15), 5.5 * SCALE, 18.3 * SCALE);

  // The goals' floors in shade (the frames and nets are drawn over the players: drawGoals)
  ctx.fillStyle = "rgba(0,0,0,0.12)";
  ctx.fillRect(mx(-GOAL_DEPTH), my(34 - GOAL_HALF), GOAL_DEPTH * SCALE, GOAL_HALF * 2 * SCALE);
  ctx.fillRect(mx(PW), my(34 - GOAL_HALF), GOAL_DEPTH * SCALE, GOAL_HALF * 2 * SCALE);
}

// ---- The goals, seen from above like the rest of the pitch (2026-12-08; the user: "the net looks weird with the
// slanted fake 3d. Make it 2d. Add a shaking net effect when the ball hits."). Posts are dots on the goal line, the bar
// runs between them, the net is a mesh behind it: u runs across the mouth from post to post (0..1), w from the goal
// line (0) to the back of the net (1). A ball that reaches the back pushes it out where it struck and sets the mesh
// shaking: a bulge that springs back, and ripples that run out along the net from there, both dying away (NetFx).

/** A hit on one goal's net: side -1 = the left goal, +1 = the right; where across the mouth (u0); how hard; when. */
export interface NetFx { side: number; u0: number; amp: number; start: number }
const NET_OMEGA = 17;          // rad/s: the net's spring (about 2.7 swings a second)
const NET_DECAY = 2.6;         // 1/s: settles in about 1.5 s
const RIPPLE_K = 16;           // the ripples' wave number across the mouth
const RIPPLE_SPEED = 1.7;      // mouth widths a second: the ripples' front crosses the goal in about half a second
const NET_SHOW_MS = 2000;      // a hit is dropped after this

/** The bulge's depth at the point struck now (metres outward; 0 once it has died away). */
function bulgeNow(fx: NetFx, now: number): number {
  const t = (now - fx.start) / 1000;
  return t < 0 ? 0 : fx.amp * Math.sin(NET_OMEGA * t) * Math.exp(-NET_DECAY * t);
}

/** A mesh point of a goal's net, in pixels, shaken by a hit (fx) on that goal. */
function netPoint(side: number, u: number, w: number, fx: NetFx | null, now: number): [number, number] {
  const gx = side < 0 ? 0 : PW;
  let dx = 0, dy = 0;
  if (fx && fx.side === side) {
    const t = (now - fx.start) / 1000;
    if (t >= 0) {
      const d = Math.abs(u - fx.u0);
      const fade = fx.amp * Math.exp(-NET_DECAY * t);
      const pinned = Math.sqrt(Math.sin(Math.PI * u));          // the side frames hold the net's edges
      const bulge = Math.sin(NET_OMEGA * t) * Math.exp(-(d * d) / 0.02);
      const front = Math.min(Math.max((RIPPLE_SPEED * t - d) / 0.08, 0), 1);   // the ripples spread from the hit
      const ripple = 0.45 * front * Math.sin(NET_OMEGA * 1.6 * t - RIPPLE_K * d) * Math.exp(-2.5 * d);
      dx = fade * (bulge + ripple) * pinned * w * w;           // outward, most at the back, none at the line
      dy = 0.12 * fade * Math.sin(NET_OMEGA * 2.2 * t + 11 * u) * pinned * w;   // a little sideways shiver
    }
  }
  return [mx(gx + side * (w * GOAL_DEPTH + dx)), my(34 - GOAL_HALF + u * 2 * GOAL_HALF + dy)];
}

function drawGoal(ctx: CanvasRenderingContext2D, side: number, fx: NetFx | null, now: number) {
  const gx = side < 0 ? 0 : PW;
  const yT = 34 - GOAL_HALF, yB = 34 + GOAL_HALF;
  const NU = 14, NW = 5, STEPS = 28;
  const line = (pts: [number, number][]) => {
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (const p of pts.slice(1)) ctx.lineTo(p[0], p[1]);
    ctx.stroke();
  };
  const across = (w: number) => Array.from({ length: STEPS + 1 }, (_, k) => netPoint(side, k / STEPS, w, fx, now));
  const along = (u: number) => Array.from({ length: NW + 1 }, (_, k) => netPoint(side, u, k / NW, fx, now));
  // the net's body: a faint white over the area behind the line, its back edge shaken with the mesh
  const body = [...across(0), ...across(1).reverse()];
  ctx.beginPath();
  ctx.moveTo(body[0][0], body[0][1]);
  for (const q of body.slice(1)) ctx.lineTo(q[0], q[1]);
  ctx.closePath();
  ctx.fillStyle = "rgba(255,255,255,0.10)";
  ctx.fill();
  // the mesh
  ctx.lineWidth = 0.7;
  ctx.strokeStyle = "rgba(255,255,255,0.38)";
  for (let j = 1; j < NW; j++) line(across(j / NW));
  for (let i = 1; i < NU; i++) line(along(i / NU));
  // the back of the net and its side frames, firmer
  ctx.lineWidth = 1.4;
  ctx.strokeStyle = "rgba(255,255,255,0.75)";
  line(across(1));
  line(along(0));
  line(along(1));
  // the bar along the goal line, white with a dark edge
  ctx.lineCap = "round";
  ctx.strokeStyle = "rgba(0,0,0,0.45)";
  ctx.lineWidth = 5;
  line([[mx(gx), my(yT)], [mx(gx), my(yB)]]);
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 3;
  line([[mx(gx), my(yT)], [mx(gx), my(yB)]]);
  ctx.lineCap = "butt";
  // the posts: round, as the engine has them (FB_WOODWORK)
  for (const uy of [yT, yB]) {
    ctx.beginPath();
    ctx.arc(mx(gx), my(uy), 3.2, 0, Math.PI * 2);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.strokeStyle = "rgba(0,0,0,0.55)";
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

function drawGoals(ctx: CanvasRenderingContext2D, fx: NetFx | null, now: number) {
  drawGoal(ctx, -1, fx, now);
  drawGoal(ctx, 1, fx, now);
}

/** A ball in the goal, drawn on from where the engine stopped it (the engine stops it at the line for the goal's
 *  pause): it carries on at the pace it came in with to the back of the net, rides the net's give, then drops. */
interface GoalBall { side: number; x: number; y: number; h: number; vin: number; vy: number; vh: number; t: number;
  hit: number | null; hitH: number }

function ghostBall(gb: GoalBall, now: number, fx: NetFx | null): { pos: [number, number]; h: number; fx: NetFx | null } {
  const gx = gb.side < 0 ? 0 : PW;
  const tau = (now - gb.t) / 1000;
  const back = GOAL_DEPTH - 0.11;
  const y = Math.min(Math.max(gb.y + gb.vy * tau, 34 - GOAL_HALF + 0.2), 34 + GOAL_HALF - 0.2);
  if (gb.hit === null) {
    const dep = Math.abs(gb.x - gx) + gb.vin * tau;
    const h = Math.min(Math.max(gb.h + gb.vh * tau - 4.9 * tau * tau, 0), BAR_H - 0.15);
    if (dep < back) return { pos: [gx + gb.side * dep, y], h, fx };
    gb.hit = now;
    gb.hitH = h;
    const nfx: NetFx = { side: gb.side, u0: (y - (34 - GOAL_HALF)) / (2 * GOAL_HALF),
      amp: Math.min(Math.max(gb.vin * 0.05, 0.35), 1.0), start: now };
    return { pos: [gx + gb.side * back, y], h, fx: nfx };
  }
  const t = (now - gb.hit) / 1000;
  const ride = fx && fx.side === gb.side && t < Math.PI / NET_OMEGA ? Math.max(bulgeNow(fx, now), 0) : 0;
  const fall = Math.max(gb.hitH - 4.9 * Math.max(t - 0.05, 0) ** 2, 0);
  return { pos: [gx + gb.side * (back - 0.25 * Math.min(t * 3, 1) + ride), y], h: fall, fx };
}

const HOME_KIT: KitDTO = { shirt: "#42a5f5", trim: "#1565c0", pattern: "plain" };
const AWAY_KIT: KitDTO = { shirt: "#ef5350", trim: "#b71c1c", pattern: "plain" };

/** A player's disc: his side's shirt colour, one colour per side (the user,
 *  2026-11-06: stripes and rims were too busy to tell apart), with a thin dark
 *  edge so a light shirt still has an outline on the grass. */
function drawKit(
  ctx: CanvasRenderingContext2D, cx: number, cy: number, r: number, kit: KitDTO,
) {
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fillStyle = kit.shirt;
  ctx.fill();
  ctx.strokeStyle = "rgba(0,0,0,0.45)";
  ctx.lineWidth = 1;
  ctx.stroke();
}

/** Any CSS colour as [r, g, b]: the canvas normalises what it is given to
 *  "#rrggbb" (or "rgba(...)" when it has transparency). */
function toRgb(ctx: CanvasRenderingContext2D, colour: string): [number, number, number] {
  ctx.fillStyle = "#000000";
  ctx.fillStyle = colour;
  const s = String(ctx.fillStyle);
  if (s.startsWith("#") && s.length === 7) {
    return [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16)) as [number, number, number];
  }
  const m = s.match(/\d+(\.\d+)?/g);
  return m ? [Number(m[0]), Number(m[1]), Number(m[2])] : [128, 128, 128];
}

function mixColours(ctx: CanvasRenderingContext2D, a: string, b: string): string {
  const [r1, g1, b1] = toRgb(ctx, a);
  const [r2, g2, b2] = toRgb(ctx, b);
  return `rgb(${Math.round((r1 + r2) / 2)}, ${Math.round((g1 + g2) / 2)}, ${Math.round((b1 + b2) / 2)})`;
}

function drawEntities(ctx: CanvasRenderingContext2D, state: GameStateDTO) {
  const all = [...state.home_team.players, ...state.away_team.players];

  // Movement vectors
  for (const p of all) {
    const [vx, vy] = p.velocity;
    if (Math.hypot(vx, vy) > 0.02) {
      ctx.strokeStyle = "rgba(255,255,255,0.2)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(mx(p.pos[0]), my(p.pos[1]));
      ctx.lineTo(mx(p.pos[0] + vx * 10), my(p.pos[1] + vy * 10));
      ctx.stroke();
    }
  }

  // Players. Drawn in layers -- shadows, bodies, overlaps, outlines, rings --
  // so where two discs overlap the shared part shows the mix of both shirts
  // (the user, 2026-11-11) and every outline stays visible on top.
  const discs = all.map((p) => {
    const isHome = p.team_id === state.home_team.team_id;
    const kit = (isHome ? state.home_team.kit : state.away_team.kit)
      ?? (isHome ? HOME_KIT : AWAY_KIT);
    return { cx: mx(p.pos[0]), cy: my(p.pos[1]), r: p.has_ball ? 9 : 7, kit, hasBall: p.has_ball };
  });

  for (const d of discs) {
    ctx.beginPath();
    ctx.arc(d.cx + 1, d.cy + 2, d.r, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(0,0,0,0.25)";
    ctx.fill();
  }
  for (const d of discs) drawKit(ctx, d.cx, d.cy, d.r, d.kit);

  // Where two overlap: the lens between them in the average of the two shirts.
  for (let i = 0; i < discs.length; i++) {
    for (let j = i + 1; j < discs.length; j++) {
      const a = discs[i], b = discs[j];
      if (Math.hypot(a.cx - b.cx, a.cy - b.cy) >= a.r + b.r) continue;
      ctx.save();
      ctx.beginPath();
      ctx.arc(a.cx, a.cy, a.r, 0, Math.PI * 2);
      ctx.clip();
      ctx.beginPath();
      ctx.arc(b.cx, b.cy, b.r, 0, Math.PI * 2);
      ctx.fillStyle = mixColours(ctx, a.kit.shirt, b.kit.shirt);
      ctx.fill();
      ctx.restore();
    }
  }

  for (const d of discs) {
    ctx.beginPath();
    ctx.arc(d.cx, d.cy, d.r, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(0,0,0,0.45)";
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  // Gold ring for the ball carrier
  for (const d of discs) {
    if (!d.hasBall) continue;
    ctx.beginPath();
    ctx.arc(d.cx, d.cy, d.r + 3.5, 0, Math.PI * 2);
    ctx.strokeStyle = "#ffd700";
    ctx.lineWidth = 2.5;
    ctx.stroke();
  }
  // No position label: the shirt alone reads better (the user, 2026-11-06).

  // Ball
  const [bx, by] = state.ball.pos;
  const [bvx, bvy] = state.ball.velocity;
  const bspeed = Math.hypot(bvx, bvy);
  const gcx = mx(bx);
  const gcy = my(by);
  // In the air: a shadow on the ground, the ball drawn above it and larger.
  const bh = state.ball.height ?? 0;
  const bcx = gcx;
  const bcy = gcy - bh * SCALE * 0.8;
  const brad = 5 * (1 + Math.min(bh, 8) * 0.06);
  if (bh > 0.05) {
    ctx.beginPath();
    ctx.ellipse(gcx, gcy, 4.5, 2.5, 0, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(0,0,0,0.35)";
    ctx.fill();
  }

  // Glow when in flight
  if (state.ball.state !== "stationary" && bspeed > 0.1) {
    const grad = ctx.createRadialGradient(bcx, bcy, 0, bcx, bcy, 20);
    grad.addColorStop(0, "rgba(255,245,80,0.5)");
    grad.addColorStop(1, "rgba(255,245,80,0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(bcx, bcy, 20, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.beginPath();
  ctx.arc(bcx, bcy, brad, 0, Math.PI * 2);
  ctx.fillStyle = "#fff9c4";
  ctx.fill();
  ctx.strokeStyle = "#9e9e9e";
  ctx.lineWidth = 1;
  ctx.stroke();
}

/** Further than this in one step is a teleport (a restart, a kick-off), not
 *  movement: drawn where it ended, never slid across the pitch. */
const SNAP_PLAYER_M = 5;
const SNAP_BALL_M = 15;

function lerp(a: number, b: number, t: number) {
  return a + (b - a) * t;
}

/** a -> b, `t` of the way, unless the step is a teleport. */
function lerpAt(a: number[], b: number[], i: number, t: number, snap: number): [number, number] {
  const ax = a[i], ay = a[i + 1], bx = b[i], by = b[i + 1];
  if (Math.hypot(bx - ax, by - ay) > snap) return [bx, by];
  return [lerp(ax, bx, t), lerp(ay, by, t)];
}

/** The state the playhead has reached, with ball and players placed where it
 *  is: between the two received ticks around it. Who has the ball comes from
 *  the frame too; labels and velocities from the state. */
function placed(pb: Playback): GameStateDTO | null {
  const base = pb.shown ?? pb.latest;
  if (!base || pb.frames.length === 0) return base;
  const at = Math.min(Math.max(pb.display - pb.firstTick, 0), pb.frames.length - 1);
  const i = Math.floor(at);
  const t = at - i;
  const a = pb.frames[i];
  const b = pb.frames[Math.min(i + 1, pb.frames.length - 1)];
  const owner = a[3];
  const where = new Map<number, [number, number]>();
  pb.order.forEach((id, k) => where.set(id, lerpAt(a, b, FRAME_HEAD + 2 * k, t, SNAP_PLAYER_M)));
  const move = (team: GameStateDTO["home_team"]) => ({
    ...team,
    players: team.players.map((p) => {
      const pos = where.get(p.player_id);
      return { ...p, pos: pos ?? p.pos, has_ball: p.player_id === owner };
    }),
  });
  const latest = base;
  const ballSnap = Math.hypot(b[0] - a[0], b[1] - a[1]) > SNAP_BALL_M;
  return {
    ...latest,
    home_team: move(latest.home_team),
    away_team: move(latest.away_team),
    ball: {
      ...latest.ball,
      pos: lerpAt(a, b, 0, t, SNAP_BALL_M),
      height: ballSnap ? b[2] : lerp(a[2], b[2], t),
    },
  };
}

interface PitchProps {
  state: GameStateDTO | null;
  /** Every received tick and the playhead (useSimulation). When given, the
   *  pitch draws every display frame from it; otherwise it draws `state`. */
  playback?: MutableRefObject<Playback>;
}

export function Pitch({ state, playback }: PitchProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (playback?.current.latest) return;   // the frame loop below draws
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    drawPitch(ctx);
    if (state) drawEntities(ctx, state);
    drawGoals(ctx, null, 0);
  }, [state, playback]);

  useEffect(() => {
    if (!playback) return;
    let raf = 0;
    let fx: NetFx | null = null;
    let gb: GoalBall | null = null;
    let last: { x: number; y: number; h: number; t: number } | null = null;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const ctx = canvasRef.current?.getContext("2d");
      let shown = placed(playback.current);
      if (!ctx || !shown) return;
      const now = performance.now();
      const [x, y] = shown.ball.pos;
      const h = shown.ball.height ?? 0;
      const inGoal = (x < 0 || x > PW) && Math.abs(y - 34) <= GOAL_HALF + 0.2 && h <= BAR_H + 0.2;
      if (inGoal) {
        if (!gb) {
          const side = x < 0 ? -1 : 1;
          let vin = 0, vy = 0, vh = 0;
          if (last && now - last.t > 0 && now - last.t < 250) {
            const dt = (now - last.t) / 1000;
            vin = (side < 0 ? last.x - x : x - last.x) / dt;
            vy = (y - last.y) / dt;
            vh = (h - last.h) / dt;
          }
          gb = { side, x, y, h, vin: Math.min(Math.max(vin, 5), 30), vy: Math.max(Math.min(vy, 8), -8), vh,
            t: now, hit: null, hitH: 0 };
        }
        const g = ghostBall(gb, now, fx);
        fx = g.fx;
        shown = { ...shown, ball: { ...shown.ball, pos: g.pos, height: g.h } };
      } else {
        gb = null;
      }
      last = { x, y, h, t: now };
      if (fx && now - fx.start > NET_SHOW_MS) fx = null;
      drawPitch(ctx);
      drawEntities(ctx, shown);
      drawGoals(ctx, fx, now);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [playback]);

  return (
    <canvas
      ref={canvasRef}
      width={CANVAS_W}
      height={CANVAS_H}
      className="pitch-canvas"
      style={{
        borderRadius: 4,
        boxShadow: "0 4px 24px rgba(0,0,0,0.5)",
        // The drawing buffer stays at CANVAS_W x CANVAS_H so pitch geometry is
        // unaffected; only the displayed size adapts. Scaling via CSS keeps the
        // aspect ratio exact, so the pitch never distorts when the sidebars
        // change width.
        maxWidth: "100%",
        height: "auto",
        aspectRatio: `${CANVAS_W} / ${CANVAS_H}`,
      }}
    />
  );
}
