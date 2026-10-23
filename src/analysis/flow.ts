import type { TrailGraph } from './graph';

/** Undirected graph with edge lengths and node positions, the substrate for flow models. */
export interface FlowGraph {
  n: number;
  a: Int32Array;
  b: Int32Array;
  length: Float64Array;
  x: Float64Array;
  y: Float64Array;
}

function build(nx: number[], ny: number[], ea: number[], eb: number[], el: number[]): FlowGraph {
  return {
    n: nx.length,
    a: Int32Array.from(ea),
    b: Int32Array.from(eb),
    length: Float64Array.from(el),
    x: Float64Array.from(nx),
    y: Float64Array.from(ny),
  };
}

/**
 * 4-connected lattice over the free cells of a W*H map, sampled every `stride` pixels.
 * An edge is added only when every cell along it is free. Useful for Tero's maze experiment.
 */
export function gridGraph(w: number, h: number, walls?: Uint8Array | null, stride = 1): FlowGraph {
  const free = (x: number, y: number) => !walls || walls[y * w + x] === 0;
  const gw = Math.floor((w - 1) / stride) + 1;
  const gh = Math.floor((h - 1) / stride) + 1;
  const id = new Int32Array(gw * gh).fill(-1);
  const nx: number[] = [];
  const ny: number[] = [];
  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      if (!free(gx * stride, gy * stride)) continue;
      id[gy * gw + gx] = nx.length;
      nx.push(gx * stride + 0.5);
      ny.push(gy * stride + 0.5);
    }
  }
  const ea: number[] = [];
  const eb: number[] = [];
  const el: number[] = [];
  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      const i = id[gy * gw + gx];
      if (i < 0) continue;
      if (gx + 1 < gw && id[gy * gw + gx + 1] >= 0) {
        let ok = true;
        for (let k = 1; k < stride && ok; k++) ok = free(gx * stride + k, gy * stride);
        if (ok) ea.push(i), eb.push(id[gy * gw + gx + 1]), el.push(stride);
      }
      if (gy + 1 < gh && id[(gy + 1) * gw + gx] >= 0) {
        let ok = true;
        for (let k = 1; k < stride && ok; k++) ok = free(gx * stride, gy * stride + k);
        if (ok) ea.push(i), eb.push(id[(gy + 1) * gw + gx]), el.push(stride);
      }
    }
  }
  return build(nx, ny, ea, eb, el);
}

/** Use a graph extracted from a trail map as a flow substrate. */
export function fromTrailGraph(g: TrailGraph): FlowGraph {
  return build(
    g.nodes.map((n) => n.x),
    g.nodes.map((n) => n.y),
    g.edges.map((e) => e.a),
    g.edges.map((e) => e.b),
    g.edges.map((e) => e.length),
  );
}

export function nearestNode(g: FlowGraph, x: number, y: number): number {
  let best = -1;
  let bestD = Infinity;
  for (let i = 0; i < g.n; i++) {
    const d = (g.x[i] - x) ** 2 + (g.y[i] - y) ** 2;
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  }
  return best;
}

/** Per-node list of incident edge ids. */
export function incidence(g: FlowGraph): Int32Array[] {
  const deg = new Int32Array(g.n);
  for (let e = 0; e < g.a.length; e++) {
    deg[g.a[e]]++;
    deg[g.b[e]]++;
  }
  const inc = Array.from(deg, (d) => new Int32Array(d));
  deg.fill(0);
  for (let e = 0; e < g.a.length; e++) {
    inc[g.a[e]][deg[g.a[e]]++] = e;
    inc[g.b[e]][deg[g.b[e]]++] = e;
  }
  return inc;
}
