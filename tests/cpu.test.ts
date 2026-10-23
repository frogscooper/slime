import { describe, expect, it } from 'vitest';
import { CpuEngine } from '../src/engine/cpu';
import { makeMaze } from '../src/engine/obstacles';
import { pcg, rand01 } from '../src/engine/rng';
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
    // Growth needs <= gmax (10) agents in a 9x9 window, so density settles near 10/81.
    expect(e.population / (64 * 64)).toBeLessThan(0.2);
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
