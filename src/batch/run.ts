import { networkStats, thresholdSensitivity, type NetworkStats, type StatName } from '../analysis';
import { CpuEngine } from '../engine/cpu';
import { makeMaze } from '../engine/obstacles';
import {
  DEFAULT_PARAMS,
  DEFAULT_POPULATION,
  type EngineOptions,
  type PopulationParams,
  type SlimeParams,
  type Spawn,
} from '../engine/types';

/** One simulation setting. Every field can also be swept (see BatchConfig). */
export interface RunSettings {
  width: number;
  height: number;
  /** Agents as a fraction of cells. Ignored when `agents` is set. */
  density?: number;
  agents?: number;
  steps: number;
  spawn?: Spawn;
  wrap?: boolean;
  exclusion?: boolean;
  /** Adaptive population: true for defaults, or rule overrides. */
  population?: boolean | Partial<PopulationParams>;
  capacity?: number;
  params?: Partial<SlimeParams>;
  /** Generated maze walls (wrap is forced off). */
  maze?: { cols: number; seed?: number };
  /** Food sources in pixels. */
  food?: { x: number; y: number; strength: number; radius?: number }[];
  /** Steps at which to record statistics (default: only `steps`). */
  snapshots?: number[];
  /** Graph extraction settings for the statistics. */
  stats?: { minSpur?: number; minArea?: number; threshold?: number; sensitivity?: number[] };
}

/** A setting plus overrides for one point of a sweep. Keys may name params, population rules or settings. */
export type Point = Record<string, number | boolean | string>;

export interface Job {
  id: string;
  seed: number;
  point: Point;
  settings: RunSettings;
}

export interface Snapshot {
  step: number;
  population: number;
  /** Total trail mass. */
  mass: number;
  stats: NetworkStats;
  /** Relative spread of each statistic across sensitivity thresholds, when requested. */
  spread?: Partial<Record<StatName, number>>;
}

export interface RunResult {
  id: string;
  seed: number;
  point: Point;
  snapshots: Snapshot[];
  elapsedMs: number;
  /** Final trail map, only when asked for (it is large). */
  trail?: Float32Array;
}

const PARAM_KEYS = new Set(Object.keys(DEFAULT_PARAMS));
const POP_KEYS = new Set(Object.keys(DEFAULT_POPULATION));

/** Apply a sweep point to base settings: param names go to params, rule names to population. */
export function applyPoint(base: RunSettings, point: Point): RunSettings {
  const s: RunSettings = { ...base, params: { ...base.params } };
  for (const [k, v] of Object.entries(point)) {
    if (PARAM_KEYS.has(k)) {
      (s.params as Record<string, unknown>)[k] = v;
    } else if (POP_KEYS.has(k)) {
      const pop = typeof s.population === 'object' ? { ...s.population } : {};
      (pop as Record<string, unknown>)[k] = v;
      s.population = pop;
    } else {
      (s as unknown as Record<string, unknown>)[k] = v;
    }
  }
  return s;
}

export function engineOptions(s: RunSettings, seed: number): EngineOptions {
  const agents = s.agents ?? Math.round(s.width * s.height * (s.density ?? 0.15));
  return {
    width: s.width,
    height: s.height,
    agents,
    seed,
    spawn: s.spawn ?? 'random',
    wrap: s.maze ? false : (s.wrap ?? true),
    exclusion: s.exclusion ?? false,
    population: s.population ?? false,
    capacity: s.capacity,
    params: s.params,
  };
}

/** Run one job on the deterministic CPU engine and summarise it. */
export function runJob(job: Job, keepTrail = false): RunResult {
  const t0 = performance.now();
  const s = job.settings;
  const e = new CpuEngine(engineOptions(s, job.seed));
  let walls: Uint8Array | null = null;
  if (s.maze) {
    walls = makeMaze(s.width, s.height, s.maze.cols, s.maze.seed ?? 1).mask;
    e.setObstacles(walls);
    e.reset(); // respawn outside the walls
  }
  for (const f of s.food ?? []) e.addFood(f.x, f.y, f.strength, f.radius);

  const marks = [...new Set([...(s.snapshots ?? []), s.steps])].filter((n) => n > 0 && n <= s.steps).sort((a, b) => a - b);
  const extract = { minSpur: s.stats?.minSpur, minArea: s.stats?.minArea, threshold: s.stats?.threshold, walls };
  const snapshots: Snapshot[] = [];
  for (const mark of marks) {
    e.step(mark - e.frame);
    const trail = e.readTrailSync();
    const snap: Snapshot = {
      step: mark,
      population: e.population,
      mass: e.readMassSync().total,
      stats: networkStats(trail, s.width, s.height, extract).stats,
    };
    if (s.stats?.sensitivity?.length) {
      snap.spread = thresholdSensitivity(trail, s.width, s.height, extract, s.stats.sensitivity).spread;
    }
    snapshots.push(snap);
  }
  return {
    id: job.id,
    seed: job.seed,
    point: job.point,
    snapshots,
    elapsedMs: performance.now() - t0,
    trail: keepTrail ? e.readTrailSync() : undefined,
  };
}

export interface BatchConfig {
  name: string;
  base: RunSettings;
  /** Cartesian product of these values (keys as in Point). */
  sweep?: Record<string, (number | boolean | string)[]>;
  /** Explicit points, run in addition to the sweep (e.g. proposals from an optimiser). */
  points?: Point[];
  /** Number of seeds (1..n) or an explicit list. */
  seeds?: number | number[];
  /** Write each final trail map as a Float32 .bin file. */
  saveTrail?: boolean;
}

/** Expand a config into jobs. Ids are stable for a given config, so interrupted batches can resume. */
export function expandJobs(cfg: BatchConfig): Job[] {
  const seeds = Array.isArray(cfg.seeds) ? cfg.seeds : Array.from({ length: cfg.seeds ?? 1 }, (_, i) => i + 1);
  let points: Point[] = [{}];
  for (const [k, values] of Object.entries(cfg.sweep ?? {})) {
    points = points.flatMap((p) => values.map((v) => ({ ...p, [k]: v })));
  }
  if (cfg.points?.length) points = cfg.sweep ? [...points, ...cfg.points] : cfg.points;
  const jobs: Job[] = [];
  points.forEach((point, pi) => {
    for (const seed of seeds) {
      jobs.push({ id: `p${pi}-s${seed}`, seed, point, settings: applyPoint(cfg.base, point) });
    }
  });
  return jobs;
}
