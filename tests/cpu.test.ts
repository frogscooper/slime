import { describe, expect, it } from 'vitest';
import { CpuEngine } from '../src/engine/cpu';
import { makeMaze } from '../src/engine/obstacles';
import { hash3, pcg, rand01, STREAM, streamKey } from '../src/engine/rng';
import { spawnAgents } from '../src/engine/spawn';

function hash(a: Uint32Array | Float32Array): number {
  const u = new Uint32Array(a.buffer, a.byteOffset, a.length);
  let h = 2166136261;
  for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i], 16777619) >>> 0;
  return h;
}

describe('pcg', () => {
  it('is a deterministic u32 hash with uniform-ish output', () => {
    expect(pcg(0)).toBe(pcg(0));
    expect(pcg(1)).not.toBe(pcg(2));
    let sum = 0;
    for (let i = 0; i < 100_000; i++) {
      const v = pcg(i);
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThan(2 ** 32);
      sum += rand01(v);
    }
    expect(sum / 100_000).toBeCloseTo(0.5, 2);
  });
});

describe('hash3 and random streams', () => {
  it('does not collide on swapped (seed, frame) pairs like the old XOR mixing did', () => {
    // Old scheme: pcg(frame ^ seed) gave seed 1 / frame 2 the same numbers as seed 2 / frame 1.
    const k1 = streamKey(1, STREAM.move);
    const k2 = streamKey(2, STREAM.move);
    let same = 0;
    for (let i = 0; i < 1000; i++) if (hash3(i, 2, k1) === hash3(i, 1, k2)) same++;
    expect(same).toBe(0);
  });

  it('gives uncorrelated draws for different seeds, even with a frame shift', () => {
    const corr = (shift: number) => {
      const k1 = streamKey(1, STREAM.move);
      const k2 = streamKey(2, STREAM.move);
      let sxy = 0, sx = 0, sy = 0, sxx = 0, syy = 0;
      const n = 50_000;
      for (let t = 0; t < n; t++) {
        const i = t % 500;
        const f = Math.floor(t / 500);
        const x = rand01(hash3(i, f + shift, k1));
        const y = rand01(hash3(i, f, k2));
        sxy += x * y; sx += x; sy += y; sxx += x * x; syy += y * y;
      }
      const cov = sxy / n - (sx / n) * (sy / n);
      return cov / Math.sqrt((sxx / n - (sx / n) ** 2) * (syy / n - (sy / n) ** 2));
    };
    for (const shift of [0, 1, 3]) expect(Math.abs(corr(shift))).toBeLessThan(0.02);
  });

  it('keeps streams of one seed apart', () => {
    const keys = Object.values(STREAM).map((s) => streamKey(1, s));
    expect(new Set(keys).size).toBe(keys.length);
  });

  it('is roughly uniform', () => {
    const bins = new Array(16).fill(0);
    for (let i = 0; i < 64_000; i++) bins[Math.floor(rand01(hash3(i, i >> 7, 99)) * 16)]++;
    for (const b of bins) expect(Math.abs(b - 4000)).toBeLessThan(300);
  });
});

describe('CpuEngine', () => {
  const opts = { width: 96, height: 64, agents: 3000, seed: 7 };

  it('is bit-identical across runs with the same seed', () => {
    const a = new CpuEngine(opts);
    const b = new CpuEngine(opts);
    a.step(60);
    b.step(60);
    expect(hash(a.rawTrail())).toBe(hash(b.rawTrail()));
    expect(hash(a.agents)).toBe(hash(b.agents));
  });

  it('diverges with a different seed', () => {
    const a = new CpuEngine(opts);
    const b = new CpuEngine({ ...opts, seed: 8 });
    a.step(10);
    b.step(10);
    expect(hash(a.rawTrail())).not.toBe(hash(b.rawTrail()));
  });

  it('reaches the analytic steady-state mass on an open torus', () => {
    // Diffusion conserves mass, so M = (M + N*dep)(1-d)  =>  M* = N*dep*(1-d)/d.
    const dep = 5;
    const d = 0.1;
    const e = new CpuEngine({ ...opts, params: { deposit: dep, decay: d } });
    e.step(200);
    const expected = (opts.agents * dep * (1 - d)) / d;
    expect(e.readMassSync().total / expected).toBeCloseTo(1, 2);
  });

  it('keeps agents out of walls and walls free of trail', () => {
    const maze = makeMaze(opts.width, opts.height, 6, 3);
    const e = new CpuEngine({ ...opts, spawn: 'random', wrap: false });
    e.setObstacles(maze.mask);
    e.reset();
    e.step(100);
    for (let i = 0; i < e.agentCount; i++) {
      const x = Math.floor(e.agents[i * 4]);
      const y = Math.floor(e.agents[i * 4 + 1]);
      expect(maze.mask[y * opts.width + x]).toBe(0);
    }
    const t = e.rawTrail();
    for (let i = 0; i < t.length; i++) if (maze.mask[i]) expect(t[i]).toBe(0);
  });

  it('reports per-row mass that sums to the total', () => {
    const e = new CpuEngine(opts);
    e.step(30);
    const all = e.readMassSync();
    const rows = Array.from(all.rows).reduce((s, v) => s + v, 0);
    expect(rows).toBeCloseTo(all.total, 0);
    const strip = e.readMassSync({ x: 80, y: 10, w: 16, h: 20 });
    expect(strip.rows.length).toBe(20);
    expect(strip.total).toBeLessThan(all.total);
  });

  it('food adds mass even with no agents', () => {
    const e = new CpuEngine({ ...opts, agents: 0 });
    e.addFood(48, 32, 2, 0);
    e.step(1);
    expect(e.readMassSync().total).toBeCloseTo(2, 3);
  });

  it('spawns away from walls', () => {
    const maze = makeMaze(64, 64, 4, 1);
    const f = new Float32Array(spawnAgents(500, 64, 64, 'random', 1, maze.mask));
    for (let i = 0; i < 500; i++) {
      expect(maze.mask[Math.floor(f[i * 4 + 1]) * 64 + Math.floor(f[i * 4])]).toBe(0);
    }
  });
});

describe('CpuEngine exclusion', () => {
  const opts = { width: 96, height: 64, agents: 3000, seed: 7, exclusion: true, spawn: 'random' as const };

  const counts = (e: CpuEngine) => {
    const c = new Uint32Array(opts.width * opts.height);
    for (let i = 0; i < e.agentCount; i++) {
      c[Math.floor(e.agents[i * 4 + 1]) * opts.width + Math.floor(e.agents[i * 4])]++;
    }
    return c;
  };

  it('never puts two agents in one cell', () => {
    const e = new CpuEngine(opts);
    expect(Math.max(...counts(e))).toBe(1);
    e.step(100);
    expect(Math.max(...counts(e))).toBe(1);
  });

  it('stays deterministic', () => {
    const a = new CpuEngine(opts);
    const b = new CpuEngine(opts);
    a.step(50);
    b.step(50);
    expect(hash(a.rawTrail())).toBe(hash(b.rawTrail()));
  });

  it('prevents the pile-up that happens without it', () => {
    const free = new CpuEngine({ ...opts, exclusion: false });
    const excl = new CpuEngine(opts);
    free.step(200);
    excl.step(200);
    expect(Math.max(...counts(free))).toBeGreaterThan(3);
    expect(Math.max(...counts(excl))).toBe(1);
  });
});

describe('CpuEngine adaptive population', () => {
  const base = { width: 64, height: 64, agents: 60, seed: 5, spawn: 'center' as const, exclusion: true, population: true };

  /** Live agents per cell, recounted from scratch. */
  const recount = (e: CpuEngine) => {
    const words = new Uint32Array(e.agents.buffer);
    const c = new Uint32Array(e.width * e.height);
    let live = 0;
    for (let i = 0; i < e.capacity; i++) {
      if (words[i * 4 + 3] & 0x80000000) continue;
      live++;
      c[Math.floor(e.agents[i * 4 + 1]) * e.width + Math.floor(e.agents[i * 4])]++;
    }
    return { c, live };
  };

  it('grows from a small seed and keeps its bookkeeping consistent', () => {
    const e = new CpuEngine(base);
    expect(e.capacity).toBe(Math.floor(64 * 64 * 0.3));
    e.step(300);
    const { c, live } = recount(e);
    expect(live).toBe(e.population);
    expect(live).toBeGreaterThan(base.agents * 5);
    expect(live).toBeLessThanOrEqual(e.capacity);
    // The engine's occupancy map matches a fresh count, and exclusion still holds.
    expect(Array.from((e as unknown as { occ: Uint32Array }).occ)).toEqual(Array.from(c));
    expect(Math.max(...c)).toBe(1);
  });

  it('stops growing at the local density limit', () => {
    const e = new CpuEngine(base);
    e.step(1500);
    // Growth needs <= gmax (15) agents in a 9x9 window, so density settles not far above 15/81.
    expect(e.population / (64 * 64)).toBeLessThan(0.3);
  });

  it('keeps occupancy exact over long runs (float32 wrap rounding regression)', () => {
    // With deaths disabled the population can only grow. A desynced occupancy map shows up as
    // a cell whose count wrapped below zero, which the death rule reads as overcrowding.
    const e = new CpuEngine({ ...base, width: 128, height: 128, spawn: 'random', population: { smax: 1e6 } });
    let prev = e.population;
    for (let k = 0; k < 60; k++) {
      e.step(10);
      expect(e.population).toBeGreaterThanOrEqual(prev);
      prev = e.population;
    }
    expect(Array.from((e as unknown as { occ: Uint32Array }).occ)).toEqual(Array.from(recount(e).c));
  });

  it('never exceeds capacity', () => {
    const e = new CpuEngine({ ...base, capacity: 150 });
    e.step(300);
    expect(e.population).toBe(150);
    expect(recount(e).live).toBe(150);
  });

  it('removes agents outside the survival band', () => {
    // Dense random start; agents with more than 3 others in their 5x5 window die.
    const e = new CpuEngine({
      ...base,
      agents: 1500,
      spawn: 'random',
      population: { smax: 4, gmax: -1 },
    });
    e.step(5);
    expect(e.population).toBeLessThan(1500);
    for (let k = 0; k < 20; k++) {
      e.step(5);
      expect(recount(e).live).toBe(e.population);
    }
  });

  it('is deterministic', () => {
    const a = new CpuEngine(base);
    const b = new CpuEngine(base);
    a.step(200);
    b.step(200);
    expect(a.population).toBe(b.population);
    expect(hash(a.rawTrail())).toBe(hash(b.rawTrail()));
    expect(hash(a.agents)).toBe(hash(b.agents));
  });

  it('respects walls when placing children', () => {
    const maze = makeMaze(64, 64, 4, 2);
    const e = new CpuEngine({ ...base, spawn: 'random', wrap: false });
    e.setObstacles(maze.mask);
    e.reset();
    e.step(200);
    const { c } = recount(e);
    for (let i = 0; i < c.length; i++) if (maze.mask[i]) expect(c[i]).toBe(0);
  });
});

describe('Jones fidelity rules', () => {
  it('lets only agents that just moved divide', () => {
    // Dense packing with exclusion blocks many moves, so the condition actually bites.
    const e = new CpuEngine({
      width: 64, height: 64, agents: 2000, seed: 3, spawn: 'random', exclusion: true,
      population: { gf: 1, gmax: 1e6, sf: 0 },
    });
    for (let k = 0; k < 5; k++) {
      const before = e.population;
      e.step(1);
      const words = new Uint32Array(e.agents.buffer);
      let moved = 0;
      for (let i = 0; i < e.capacity; i++) if (!(words[i * 4 + 3] & 0x80000000) && words[i * 4 + 3] & 0x40000000) moved++;
      const births = e.population - before;
      expect(births).toBeLessThanOrEqual(moved);
      expect(moved).toBeLessThan(before);
    }
  });

  it('does not favour low agent indices when resolving exclusion conflicts', () => {
    const N = 2500;
    const e = new CpuEngine({ width: 64, height: 64, agents: N, seed: 8, spawn: 'random', exclusion: true });
    const moves = new Float64Array(N);
    for (let k = 0; k < 150; k++) {
      e.step(1);
      const words = new Uint32Array(e.agents.buffer);
      for (let i = 0; i < N; i++) if (words[i * 4 + 3] & 0x40000000) moves[i]++;
    }
    let lo = 0, hi = 0;
    for (let i = 0; i < N / 2; i++) lo += moves[i];
    for (let i = N / 2; i < N; i++) hi += moves[i];
    expect(Math.abs(lo - hi) / (lo + hi)).toBeLessThan(0.02);
  });

  it('absorbs trail at fixed edges and conserves it on a torus', () => {
    const run = (wrap: boolean, window: number) => {
      const e = new CpuEngine({ width: 32, height: 32, agents: 0, wrap, params: { decay: 0, diffuseWindow: window } });
      e.addFood(1, 1, 100, 0);
      e.step(1);
      e.clearFood();
      const start = e.readMassSync().total;
      e.step(30);
      return e.readMassSync().total / start;
    };
    // Fixed-point rounding as the blob thins out costs a fraction of a percent.
    expect(run(true, 3)).toBeCloseTo(1, 2);
    expect(run(true, 5)).toBeCloseTo(1, 2);
    expect(run(false, 3)).toBeLessThan(0.95);
  });

  it('spreads faster with a wider diffusion window', () => {
    const spread = (window: number) => {
      const e = new CpuEngine({ width: 41, height: 41, agents: 0, params: { decay: 0, diffuseWindow: window } });
      e.addFood(20.5, 20.5, 100, 0);
      e.step(1);
      e.clearFood();
      e.step(3);
      return e.readMassSync({ x: 20, y: 20, w: 1, h: 1 }).total;
    };
    expect(spread(5)).toBeLessThan(spread(3));
  });

  it('clamps repellent (negative) food at zero instead of wrapping', () => {
    const e = new CpuEngine({ width: 32, height: 32, agents: 200, seed: 1, spawn: 'random' });
    e.addFood(16, 16, -50, 3);
    e.step(20);
    const t = e.readTrailSync();
    expect(Math.max(...t)).toBeLessThan(1e4);
    expect(t[16 * 32 + 16]).toBe(0);
  });
});
