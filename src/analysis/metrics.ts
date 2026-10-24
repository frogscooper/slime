import { incidence, type FlowGraph } from './flow';

/**
 * Network metrics in the spirit of Tero et al. 2010 (Science 327:439): cost (total length,
 * also relative to the terminals' minimum spanning tree), transport performance (graph distance
 * between terminals vs straight-line distance) and fault tolerance (share of links whose single
 * failure leaves every terminal connected).
 */
export interface NetworkMetrics {
  /** Edges included in the evaluation. */
  edgeCount: number;
  totalLength: number;
  /** Euclidean MST over the terminal positions. */
  mstLength: number;
  /** totalLength / mstLength (Tero's "cost" normalisation; MST = 1). */
  relativeCost: number;
  /** Every terminal reachable from every other. */
  connected: boolean;
  /** Mean shortest-path length over terminal pairs (Infinity if disconnected). */
  meanPath: number;
  /** Mean straight-line distance over terminal pairs. */
  meanEuclid: number;
  /** meanPath / meanEuclid (>= 1; lower is more direct). */
  routeFactor: number;
  /** Share of terminal pairs joined by the network. */
  connectedPairs: number;
  /** Route factor over the connected pairs only (finite whenever any pair is connected). */
  routeFactorConnected: number;
  /** Fraction of edges whose removal leaves all terminals connected (MST = 0, a ring = 1). */
  faultTolerance: number;
}

export function networkMetrics(g: FlowGraph, keep: ArrayLike<boolean> | null, terminals: number[]): NetworkMetrics {
  const m = g.a.length;
  const on = (e: number) => !keep || keep[e];
  const inc = incidence(g);

  let edgeCount = 0;
  let totalLength = 0;
  for (let e = 0; e < m; e++) {
    if (!on(e)) continue;
    edgeCount++;
    totalLength += g.length[e];
  }

  const mstLength = euclidMst(terminals.map((t) => [g.x[t], g.y[t]]));

  // Pairwise shortest paths (Dijkstra from each terminal).
  let pathSum = 0;
  let euclidSum = 0;
  let pairs = 0;
  let connected = true;
  let linked = 0;
  let pathLinked = 0;
  let euclidLinked = 0;
  for (let i = 0; i < terminals.length; i++) {
    const dist = dijkstra(g, inc, on, terminals[i]);
    for (let j = i + 1; j < terminals.length; j++) {
      const d = dist[terminals[j]];
      const e = Math.hypot(g.x[terminals[i]] - g.x[terminals[j]], g.y[terminals[i]] - g.y[terminals[j]]);
      if (!Number.isFinite(d)) connected = false;
      else {
        linked++;
        pathLinked += d;
        euclidLinked += e;
      }
      pathSum += d;
      euclidSum += e;
      pairs++;
    }
  }

  const separating = separatingBridges(g, inc, on, terminals);
  return {
    edgeCount,
    totalLength,
    mstLength,
    relativeCost: mstLength > 0 ? totalLength / mstLength : Infinity,
    connected,
    meanPath: pairs ? pathSum / pairs : 0,
    meanEuclid: pairs ? euclidSum / pairs : 0,
    routeFactor: pairs && euclidSum > 0 ? pathSum / euclidSum : Infinity,
    connectedPairs: pairs ? linked / pairs : 0,
    routeFactorConnected: linked && euclidLinked > 0 ? pathLinked / euclidLinked : Infinity,
    faultTolerance: edgeCount ? 1 - separating / edgeCount : 0,
  };
}

function euclidMst(pts: number[][]): number {
  const n = pts.length;
  if (n < 2) return 0;
  const best = new Float64Array(n).fill(Infinity);
  const inTree = new Uint8Array(n);
  best[0] = 0;
  let total = 0;
  for (let k = 0; k < n; k++) {
    let u = -1;
    for (let i = 0; i < n; i++) if (!inTree[i] && (u < 0 || best[i] < best[u])) u = i;
    inTree[u] = 1;
    total += best[u];
    for (let v = 0; v < n; v++) {
      if (inTree[v]) continue;
      const d = Math.hypot(pts[u][0] - pts[v][0], pts[u][1] - pts[v][1]);
      if (d < best[v]) best[v] = d;
    }
  }
  return total;
}

function dijkstra(g: FlowGraph, inc: Int32Array[], on: (e: number) => boolean, src: number): Float64Array {
  const dist = new Float64Array(g.n).fill(Infinity);
  dist[src] = 0;
  // Binary heap of [dist, node].
  const hd: number[] = [0];
  const hn: number[] = [src];
  const push = (d: number, n: number) => {
    let i = hd.length;
    hd.push(d);
    hn.push(n);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (hd[p] <= hd[i]) break;
      [hd[p], hd[i]] = [hd[i], hd[p]];
      [hn[p], hn[i]] = [hn[i], hn[p]];
      i = p;
    }
  };
  const pop = () => {
    const d = hd[0];
    const n = hn[0];
    const ld = hd.pop()!;
    const ln = hn.pop()!;
    if (hd.length) {
      hd[0] = ld;
      hn[0] = ln;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let s = i;
        if (l < hd.length && hd[l] < hd[s]) s = l;
        if (r < hd.length && hd[r] < hd[s]) s = r;
        if (s === i) break;
        [hd[s], hd[i]] = [hd[i], hd[s]];
        [hn[s], hn[i]] = [hn[i], hn[s]];
        i = s;
      }
    }
    return [d, n];
  };
  while (hd.length) {
    const [d, u] = pop();
    if (d > dist[u]) continue;
    for (const e of inc[u]) {
      if (!on(e)) continue;
      const v = g.a[e] === u ? g.b[e] : g.a[e];
      const nd = d + g.length[e];
      if (nd < dist[v]) {
        dist[v] = nd;
        push(nd, v);
      }
    }
  }
  return dist;
}

/** Count bridges whose removal splits the terminals of their component (iterative Tarjan). */
function separatingBridges(g: FlowGraph, inc: Int32Array[], on: (e: number) => boolean, terminals: number[]): number {
  const n = g.n;
  const isT = new Uint8Array(n);
  for (const t of terminals) isT[t] = 1;
  const disc = new Int32Array(n).fill(-1);
  const low = new Int32Array(n);
  const tcount = new Int32Array(n);
  const parentEdge = new Int32Array(n).fill(-1);
  const iter = new Int32Array(n);
  let time = 0;
  let count = 0;

  for (let root = 0; root < n; root++) {
    if (disc[root] >= 0) continue;
    const bridgesHere: number[] = []; // child node of each bridge's tree edge
    const stack = [root];
    disc[root] = low[root] = time++;
    tcount[root] = isT[root];
    while (stack.length) {
      const u = stack[stack.length - 1];
      if (iter[u] < inc[u].length) {
        const e = inc[u][iter[u]++];
        if (!on(e) || e === parentEdge[u]) continue;
        const v = g.a[e] === u ? g.b[e] : g.a[e];
        if (disc[v] < 0) {
          disc[v] = low[v] = time++;
          tcount[v] = isT[v];
          parentEdge[v] = e;
          stack.push(v);
        } else {
          low[u] = Math.min(low[u], disc[v]);
        }
      } else {
        stack.pop();
        if (stack.length) {
          const p = stack[stack.length - 1];
          low[p] = Math.min(low[p], low[u]);
          tcount[p] += tcount[u];
          if (low[u] > disc[p]) bridgesHere.push(u);
        }
      }
    }
    const compT = tcount[root];
    for (const v of bridgesHere) if (tcount[v] > 0 && tcount[v] < compT) count++;
  }
  return count;
}
