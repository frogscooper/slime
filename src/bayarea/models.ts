import { gridGraph, nearestNode } from '../analysis/flow';
import { otsuThreshold } from '../analysis/graph';
import { TeroSolver } from '../analysis/tero';
import { CpuEngine } from '../engine/cpu';
import type { PopulationParams, SlimeParams } from '../engine/types';
import { wallsOf, type BayArea } from './data';

export interface AgentModelOptions {
  seed?: number;
  steps?: number;
  /** Agents as a fraction of land cells. */
  density?: number;
  params?: Partial<SlimeParams>;
  /** Food strength for the most populous hub; others scale by (pop / max) ^ foodExponent. */
  foodStrength?: number;
  foodExponent?: number;
  foodRadius?: number;
  population?: Partial<PopulationParams> | boolean;
  /** Called every `snapshotEvery` steps with the engine (for time-lapses). */
  snapshotEvery?: number;
  onSnapshot?: (step: number, engine: CpuEngine) => void;
}

export const AGENT_DEFAULTS: Required<Omit<AgentModelOptions, 'onSnapshot' | 'population'>> = {
  seed: 1,
  steps: 4000,
  density: 0.05,
  params: { SA: 45, RA: 45, SD: 9, step: 1, deposit: 5, decay: 0.1, diffuse: 1, diffuseWindow: 3 },
  foodStrength: 20,
  foodExponent: 0.5,
  foodRadius: 2,
  snapshotEvery: 0,
};

/** Jones's agent model on the Bay: walls are water, food sits on the population hubs. */
export function makeAgentEngine(b: BayArea, o: AgentModelOptions = {}): CpuEngine {
  const c = { ...AGENT_DEFAULTS, ...o, params: { ...AGENT_DEFAULTS.params, ...o.params } };
  let landCells = 0;
  for (const v of b.land) landCells += v;
  const e = new CpuEngine({
    width: b.width,
    height: b.height,
    agents: Math.round(landCells * c.density),
    seed: c.seed,
    spawn: 'random',
    wrap: false,
    exclusion: true,
    population: o.population ?? false,
    params: c.params,
  });
  e.setObstacles(wallsOf(b));
  e.reset();
  const maxPop = Math.max(...b.hubs.map((h) => h.pop));
  for (const h of b.hubs) e.addFood(h.x, h.y, c.foodStrength * (h.pop / maxPop) ** c.foodExponent, c.foodRadius);
  return e;
}

export function agentModel(b: BayArea, o: AgentModelOptions = {}) {
  const c = { ...AGENT_DEFAULTS, ...o };
  const e = makeAgentEngine(b, o);
  if (c.snapshotEvery && o.onSnapshot) {
    for (let s = 0; s < c.steps; s += c.snapshotEvery) {
      e.step(Math.min(c.snapshotEvery, c.steps - s));
      o.onSnapshot(e.frame, e);
    }
  } else {
    e.step(c.steps);
  }
  const trail = e.readTrailSync();
  const thr = otsuThreshold(trail);
  const mask = new Uint8Array(trail.length);
  for (let i = 0; i < trail.length; i++) mask[i] = b.land[i] && trail[i] >= thr ? 1 : 0;
  return { engine: e, trail, threshold: thr, mask };
}

export interface TeroModelOptions {
  /** Lattice spacing in pixels. */
  stride?: number;
  steps?: number;
  mu?: number;
  I0?: number;
  dt?: number;
  seed?: number;
  /** Tubes kept: conductivity above this fraction of the maximum. */
  keep?: number;
}

export const TERO_DEFAULTS: Required<TeroModelOptions> = { stride: 2, steps: 800, mu: 1.8, I0: 2, dt: 0.5, seed: 1, keep: 0.05 };

/** Tero's flow model on a land lattice, with the hubs as terminals (random source each step, as in Tero 2010). */
export function teroModel(b: BayArea, o: TeroModelOptions = {}) {
  const c = { ...TERO_DEFAULTS, ...o };
  const g = gridGraph(b.width, b.height, wallsOf(b), c.stride);
  const terminals = [...new Set(b.hubs.map((h) => nearestNode(g, h.x, h.y)))];
  const solver = new TeroSolver(g, {
    terminals,
    response: 'sigmoid',
    mu: c.mu,
    I0: c.I0,
    dt: c.dt,
    mode: 'random-source',
    seed: c.seed,
  });
  solver.step(c.steps);
  let maxD = 0;
  for (const d of solver.D) maxD = Math.max(maxD, d);
  const mask = new Uint8Array(b.width * b.height);
  for (let e = 0; e < g.a.length; e++) {
    if (solver.D[e] <= c.keep * maxD) continue;
    // Edges are axis-aligned and `stride` long: fill every pixel along them.
    const x0 = Math.floor(g.x[g.a[e]]);
    const y0 = Math.floor(g.y[g.a[e]]);
    const x1 = Math.floor(g.x[g.b[e]]);
    const y1 = Math.floor(g.y[g.b[e]]);
    const n = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0));
    for (let k = 0; k <= n; k++) {
      const x = x0 + Math.round(((x1 - x0) * k) / n);
      const y = y0 + Math.round(((y1 - y0) * k) / n);
      mask[y * b.width + x] = 1;
    }
  }
  return { solver, graph: g, terminals, mask };
}
