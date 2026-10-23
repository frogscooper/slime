import { describe, expect, it } from 'vitest';
import { extractGraph, gridGraph, nearestNode, networkMetrics, TeroSolver, type FlowGraph } from '../src/analysis';
import { CpuEngine } from '../src/engine/cpu';
import { makeMaze } from '../src/engine/obstacles';

/** Trail map with thick strokes drawn between points. */
function drawTrail(w: number, h: number, segs: [number, number, number, number][], r = 2): Float32Array {
  const t = new Float32Array(w * h);
  for (const [x0, y0, x1, y1] of segs) {
    const n = Math.ceil(Math.hypot(x1 - x0, y1 - y0)) * 2;
    for (let k = 0; k <= n; k++) {
      const cx = x0 + ((x1 - x0) * k) / n;
      const cy = y0 + ((y1 - y0) * k) / n;
      for (let y = Math.floor(cy - r); y <= cy + r; y++)
        for (let x = Math.floor(cx - r); x <= cx + r; x++)
          if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r && x >= 0 && y >= 0 && x < w && y < h) t[y * w + x] = 10;
    }
  }
  return t;
}

function flow(nodes: [number, number][], edges: [number, number, number][]): FlowGraph {
  return {
    n: nodes.length,
    x: Float64Array.from(nodes.map((p) => p[0])),
    y: Float64Array.from(nodes.map((p) => p[1])),
    a: Int32Array.from(edges.map((e) => e[0])),
    b: Int32Array.from(edges.map((e) => e[1])),
    length: Float64Array.from(edges.map((e) => e[2])),
  };
}

describe('extractGraph', () => {
  it('turns a plus sign into one junction, four ends and four edges', () => {
    const t = drawTrail(80, 80, [[10, 40, 70, 40], [40, 10, 40, 70]]);
    const g = extractGraph(t, 80, 80);
    expect(g.edges.length).toBe(4);
    expect(g.nodes.filter((n) => n.kind === 'junction').length).toBe(1);
    expect(g.nodes.filter((n) => n.kind === 'end').length).toBe(4);
    const j = g.nodes.find((n) => n.kind === 'junction')!;
    expect(j.x).toBeCloseTo(40.5, -1);
    expect(j.y).toBeCloseTo(40.5, -1);
    for (const e of g.edges) expect(e.length).toBeGreaterThan(20);
  });

  it('turns a ring into a single self-loop', () => {
    const segs: [number, number, number, number][] = [];
    for (let k = 0; k < 32; k++) {
      const a0 = (k / 32) * Math.PI * 2;
      const a1 = ((k + 1) / 32) * Math.PI * 2;
      segs.push([50 + 30 * Math.cos(a0), 50 + 30 * Math.sin(a0), 50 + 30 * Math.cos(a1), 50 + 30 * Math.sin(a1)]);
    }
    const g = extractGraph(drawTrail(100, 100, segs), 100, 100);
    expect(g.edges.length).toBe(1);
    expect(g.edges[0].a).toBe(g.edges[0].b);
    expect(g.edges[0].length).toBeGreaterThan(2 * Math.PI * 30 * 0.85);
  });

  it('extracts a connected network from a real simulation', () => {
    // Jones-style density with exclusion forms a cellular network of loops and junctions.
    const e = new CpuEngine({ width: 160, height: 120, agents: 2000, seed: 2, spawn: 'random', exclusion: true });
    e.step(500);
    const g = extractGraph(e.readTrailSync(), 160, 120);
    expect(g.nodes.filter((n) => n.kind === 'junction').length).toBeGreaterThan(10);
    expect(g.edges.length).toBeGreaterThan(15);
    for (const ed of g.edges) {
      expect(ed.a).toBeLessThan(g.nodes.length);
      expect(ed.b).toBeLessThan(g.nodes.length);
    }
  });
});

describe('TeroSolver', () => {
  it('keeps the shorter of two parallel routes and drops the longer', () => {
    // 0 -> 2 -> 1 (length 2) and 0 -> 3 -> 4 -> 1 (length 3)
    const g = flow(
      [[0, 0], [3, 0], [1, 1], [1, -1], [2, -1]],
      [[0, 2, 1], [2, 1, 1], [0, 3, 1], [3, 4, 1], [4, 1, 1]],
    );
    const s = new TeroSolver(g, { terminals: [0, 1] });
    s.step(200);
    expect(s.D[0]).toBeCloseTo(1, 3);
    expect(s.D[1]).toBeCloseTo(1, 3);
    for (const e of [2, 3, 4]) expect(s.D[e]).toBeLessThan(1e-3);
  });

  describe('maze', () => {
    const W = 64;
    const maze = makeMaze(W, W, 4, 9);
    const g = gridGraph(W, W, maze.mask, 2);
    const a = nearestNode(g, maze.start.x, maze.start.y);
    const b = nearestNode(g, maze.end.x, maze.end.y);
    const shortest = networkMetrics(g, null, [a, b]).meanPath;

    it('mu = 1 keeps only shortest routes', () => {
      const s = new TeroSolver(g, { terminals: [a, b] });
      s.step(300);
      const m = networkMetrics(g, s.kept(0.05), [a, b]);
      expect(m.connected).toBe(true);
      expect(m.meanPath).toBeCloseTo(shortest, 5);
      // Dead ends are gone; what is left is the band of equal-length lattice paths.
      expect(m.edgeCount).toBeLessThan(g.a.length / 4);
    });

    it('mu > 1 collapses to a single shortest path', () => {
      const s = new TeroSolver(g, { terminals: [a, b], mu: 1.5 });
      s.step(300);
      const m = networkMetrics(g, s.kept(0.05), [a, b]);
      expect(m.connected).toBe(true);
      expect(m.totalLength).toBeCloseTo(shortest, 5);
      expect(m.faultTolerance).toBe(0);
    });
  });

  it('is deterministic for a seed', () => {
    const g = gridGraph(20, 20, null, 1);
    const run = () => {
      const s = new TeroSolver(g, { terminals: [0, 399, 19, 380], mode: 'random-source', response: 'sigmoid', seed: 4 });
      s.step(50);
      return Array.from(s.D);
    };
    expect(run()).toEqual(run());
  });
});

describe('networkMetrics', () => {
  const square = flow(
    [[0, 0], [1, 0], [1, 1], [0, 1]],
    [[0, 1, 1], [1, 2, 1], [2, 3, 1], [3, 0, 1]],
  );

  it('rates a ring as fully fault tolerant', () => {
    const m = networkMetrics(square, null, [0, 2]);
    expect(m.faultTolerance).toBe(1);
    expect(m.totalLength).toBe(4);
    expect(m.meanPath).toBe(2);
    expect(m.routeFactor).toBeCloseTo(2 / Math.SQRT2, 6);
  });

  it('rates a path as not fault tolerant', () => {
    const m = networkMetrics(square, [true, true, false, false], [0, 2]);
    expect(m.faultTolerance).toBe(0);
    expect(m.connected).toBe(true);
  });

  it('only counts bridges that separate terminals', () => {
    // Ring 0-1-2-3 plus a dangling spur 2-4 with no terminal on it.
    const g = flow(
      [[0, 0], [1, 0], [1, 1], [0, 1], [2, 2]],
      [[0, 1, 1], [1, 2, 1], [2, 3, 1], [3, 0, 1], [2, 4, 1]],
    );
    expect(networkMetrics(g, null, [0, 2]).faultTolerance).toBe(1);
    expect(networkMetrics(g, null, [0, 4]).faultTolerance).toBeCloseTo(4 / 5, 6);
  });

  it('reports disconnection', () => {
    const m = networkMetrics(square, [true, false, false, false], [0, 2]);
    expect(m.connected).toBe(false);
    expect(m.meanPath).toBe(Infinity);
  });
});
