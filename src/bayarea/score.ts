import { thin } from '../analysis/graph';
import { networkMetrics } from '../analysis/metrics';
import type { FlowGraph } from '../analysis/flow';
import type { BayArea } from './data';

/**
 * One yardstick for every network drawn on the Bay Area grid (real rail, slime, Tero):
 * thin it to a 1-px skeleton, turn the skeleton into a pixel graph, and measure it against the
 * population hubs. Lengths are in km.
 */
export interface NetworkScore {
  lengthKm: number;
  /** Hubs within `accessKm` of the network. */
  hubsServed: number;
  hubs: number;
  /** Share of residents (2020 census) within `accessKm` of the network. */
  popCoverage: number;
  /** All served hubs are connected to each other. */
  connected: boolean;
  /** Share of served hub pairs joined by the network. */
  connectedPairs: number;
  /** Over connected served hub pairs: distance along the network / straight-line distance. */
  routeFactor: number;
  /** Share of the network whose single failure keeps every served hub connected. */
  faultTolerance: number;
  /** lengthKm / Euclidean minimum spanning tree over all hubs. */
  costVsMst: number;
}

export interface ScoreOptions {
  accessKm?: number;
}

/** Chamfer distance (px) from every cell to the nearest network pixel. */
export function distanceTo(mask: Uint8Array, w: number, h: number): Float32Array {
  const INF = 1e9;
  const d = new Float32Array(w * h).fill(INF);
  for (let i = 0; i < mask.length; i++) if (mask[i]) d[i] = 0;
  const D = Math.SQRT2;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (x > 0) d[i] = Math.min(d[i], d[i - 1] + 1);
      if (y > 0) {
        d[i] = Math.min(d[i], d[i - w] + 1);
        if (x > 0) d[i] = Math.min(d[i], d[i - w - 1] + D);
        if (x < w - 1) d[i] = Math.min(d[i], d[i - w + 1] + D);
      }
    }
  }
  for (let y = h - 1; y >= 0; y--) {
    for (let x = w - 1; x >= 0; x--) {
      const i = y * w + x;
      if (x < w - 1) d[i] = Math.min(d[i], d[i + 1] + 1);
      if (y < h - 1) {
        d[i] = Math.min(d[i], d[i + w] + 1);
        if (x < w - 1) d[i] = Math.min(d[i], d[i + w + 1] + D);
        if (x > 0) d[i] = Math.min(d[i], d[i + w - 1] + D);
      }
    }
  }
  return d;
}

/**
 * Pixel graph of a 1-px skeleton: 4-neighbours, plus diagonals only where no 4-neighbour already
 * joins the two pixels (that would make spurious 3-pixel loops and inflate fault tolerance).
 */
export function skeletonGraph(sk: Uint8Array, w: number, h: number): { graph: FlowGraph; pixel: Int32Array; nodeAt: Int32Array } {
  const nodeAt = new Int32Array(w * h).fill(-1);
  const pixel: number[] = [];
  for (let i = 0; i < sk.length; i++) if (sk[i]) (nodeAt[i] = pixel.length), pixel.push(i);
  const ea: number[] = [];
  const eb: number[] = [];
  const el: number[] = [];
  const on = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && sk[y * w + x] === 1;
  for (const i of pixel) {
    const x = i % w;
    const y = (i / w) | 0;
    if (on(x + 1, y)) ea.push(nodeAt[i]), eb.push(nodeAt[i + 1]), el.push(1);
    if (on(x, y + 1)) ea.push(nodeAt[i]), eb.push(nodeAt[i + w]), el.push(1);
    if (on(x + 1, y + 1) && !on(x + 1, y) && !on(x, y + 1)) ea.push(nodeAt[i]), eb.push(nodeAt[i + w + 1]), el.push(Math.SQRT2);
    if (on(x - 1, y + 1) && !on(x - 1, y) && !on(x, y + 1)) ea.push(nodeAt[i]), eb.push(nodeAt[i + w - 1]), el.push(Math.SQRT2);
  }
  return {
    graph: {
      n: pixel.length,
      a: Int32Array.from(ea),
      b: Int32Array.from(eb),
      length: Float64Array.from(el),
      x: Float64Array.from(pixel, (p) => (p % w) + 0.5),
      y: Float64Array.from(pixel, (p) => ((p / w) | 0) + 0.5),
    },
    pixel: Int32Array.from(pixel),
    nodeAt,
  };
}

function euclidMst(pts: { x: number; y: number }[]): number {
  const n = pts.length;
  const best = new Float64Array(n).fill(Infinity);
  const used = new Uint8Array(n);
  best[0] = 0;
  let total = 0;
  for (let k = 0; k < n; k++) {
    let u = -1;
    for (let i = 0; i < n; i++) if (!used[i] && (u < 0 || best[i] < best[u])) u = i;
    used[u] = 1;
    total += best[u];
    for (let v = 0; v < n; v++) if (!used[v]) best[v] = Math.min(best[v], Math.hypot(pts[u].x - pts[v].x, pts[u].y - pts[v].y));
  }
  return total;
}

/** Score a network given as a W*H mask (non-zero = network). */
export function scoreNetwork(b: BayArea, mask: Uint8Array, opts: ScoreOptions = {}): NetworkScore & { skeleton: Uint8Array } {
  const { width: w, height: h, kmPerPx: km } = b;
  const access = (opts.accessKm ?? 2) / km;
  const sk = thin(mask.map((v) => (v ? 1 : 0)), w, h);
  const { graph, nodeAt } = skeletonGraph(sk, w, h);
  let length = 0;
  for (let e = 0; e < graph.a.length; e++) length += graph.length[e];

  const dist = distanceTo(sk, w, h);
  let popIn = 0;
  let popAll = 0;
  for (const [x, y, p] of b.tracts) {
    popAll += p;
    if (dist[Math.floor(y) * w + Math.floor(x)] <= access) popIn += p;
  }

  // Snap each served hub to its nearest skeleton pixel.
  const terminals: number[] = [];
  const served: { x: number; y: number }[] = [];
  for (const hub of b.hubs) {
    const hx = Math.floor(hub.x);
    const hy = Math.floor(hub.y);
    if (dist[hy * w + hx] > access) continue;
    const r = Math.ceil(access) + 1;
    let best = -1;
    let bestD = Infinity;
    for (let y = Math.max(0, hy - r); y <= Math.min(h - 1, hy + r); y++) {
      for (let x = Math.max(0, hx - r); x <= Math.min(w - 1, hx + r); x++) {
        const n = nodeAt[y * w + x];
        if (n < 0) continue;
        const d = (x - hx) ** 2 + (y - hy) ** 2;
        if (d < bestD) (bestD = d), (best = n);
      }
    }
    if (best >= 0 && !terminals.includes(best)) {
      terminals.push(best);
      served.push(hub);
    }
  }

  const m = terminals.length >= 2 ? networkMetrics(graph, null, terminals) : null;
  return {
    lengthKm: length * km,
    hubsServed: served.length,
    hubs: b.hubs.length,
    popCoverage: popAll ? popIn / popAll : 0,
    connected: m?.connected ?? false,
    connectedPairs: m?.connectedPairs ?? 0,
    routeFactor: m ? m.routeFactorConnected : Infinity,
    faultTolerance: m ? m.faultTolerance : 0,
    costVsMst: (length * km) / (euclidMst(b.hubs) * km),
    skeleton: sk,
  };
}
