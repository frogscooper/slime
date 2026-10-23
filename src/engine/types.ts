/** Model parameters. Angles are in degrees, distances in trail-map pixels. */
export interface SlimeParams {
  /** Sensor angle: offset of the left/right sensors from the heading. */
  SA: number;
  /** Sensor distance. */
  SD: number;
  /** Rotation angle applied when turning. */
  RA: number;
  /** Distance moved per step. */
  step: number;
  /** Trail added at the agent's new cell after a successful move. */
  deposit: number;
  /** Fraction of trail removed per step (trail *= 1 - decay). */
  decay: number;
  /** Blend between the cell and its 3x3 mean (0 = no diffusion, 1 = full mean filter). */
  diffuse: number;
  /** Render only: brightness = 1 - exp(-trail * gain). */
  gain: number;
}

export const DEFAULT_PARAMS: SlimeParams = {
  SA: 45,
  SD: 9,
  RA: 45,
  step: 1,
  deposit: 5,
  decay: 0.1,
  diffuse: 1,
  gain: 0.06,
};

/**
 * Adaptive population (Jones's growth and shrinkage rules). Every `gf` steps, each live agent counts
 * the agents in the gw x gw window around it (itself included). If the count is within [gmin, gmax]
 * and one of its 8 neighbouring cells is empty, a child is created there with a random heading.
 * Every `sf` steps, an agent whose count in the sw x sw window is outside [smin, smax] is removed.
 * Defaults are the values commonly quoted from Jones's papers; check them against the paper you cite.
 */
export interface PopulationParams {
  gw: number;
  gmin: number;
  gmax: number;
  gf: number;
  sw: number;
  smin: number;
  smax: number;
  sf: number;
}

export const DEFAULT_POPULATION: PopulationParams = {
  gw: 9,
  gmin: 0,
  gmax: 10,
  gf: 5,
  sw: 5,
  smin: 0,
  smax: 24,
  sf: 5,
};

export type Spawn = 'random' | 'disc' | 'center';
export type Backend = 'webgpu' | 'webgl2' | 'cpu';

export interface EngineOptions {
  width: number;
  height: number;
  agents: number;
  params?: Partial<SlimeParams>;
  /** Seed for spawning and the per-step hash. Same seed + params gives identical CPU runs. */
  seed?: number;
  spawn?: Spawn;
  /** Toroidal world. When false, the map edges behave like walls. Default true. */
  wrap?: boolean;
  /**
   * Jones's one-agent-per-cell rule: a move into an occupied cell fails and the agent picks a
   * random heading instead. Prevents collapse into dense blobs. Default false.
   * Exact on CPU and WebGPU; approximate on WebGL2 (see README).
   */
  exclusion?: boolean;
  /**
   * Enable birth and death with these rules (`true` = defaults). The population then varies
   * between 0 and `capacity`. CPU and WebGPU only.
   */
  population?: Partial<PopulationParams> | boolean;
  /** Agent slots. Default: `agents` without population, otherwise max(agents, 30% of cells). */
  capacity?: number;
}

/** Bit set in an agent's species word when its slot is empty. */
export const DEAD = 0x80000000;

export function resolveCapacity(opts: EngineOptions): number {
  if (!opts.population) return opts.agents | 0;
  const c = opts.capacity ?? Math.max(opts.agents, Math.floor(opts.width * opts.height * 0.3));
  return Math.max(opts.agents | 0, c | 0);
}

export function resolvePopulation(opts: EngineOptions): PopulationParams | null {
  if (!opts.population) return null;
  return mergeParams(DEFAULT_POPULATION, opts.population === true ? {} : opts.population);
}

export interface Region {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface MassReading {
  /** Trail mass summed over each row of the region, top to bottom. */
  rows: Float32Array;
  total: number;
}

/**
 * Obstacle input: a W*H mask (non-zero = wall), or an image where opaque dark pixels are walls.
 * Images are scaled to the trail-map size with nearest-neighbour sampling.
 */
export type ObstacleSource = Uint8Array | ImageData | CanvasImageSource;

export interface SlimeEngine {
  readonly backend: Backend;
  readonly width: number;
  readonly height: number;
  /** Agents at spawn. With adaptive population, the live count changes; see readPopulation(). */
  readonly agentCount: number;
  /** Agent slots (= agentCount unless adaptive population is on). */
  readonly capacity: number;
  /** Number of steps simulated since the last reset. */
  readonly frame: number;
  readonly params: Readonly<SlimeParams>;

  setParams(p: Partial<SlimeParams>): void;
  /** Replace the wall map. `null` clears it. Agents already inside walls are allowed to walk out. */
  setObstacles(src: ObstacleSource | null): void;
  /** Mark a disc of cells as a food source that adds `strength` trail per step. 0 removes food. */
  addFood(x: number, y: number, strength: number, radius?: number): void;
  clearFood(): void;
  /** Respawn agents and clear the trail. Walls and food are kept. */
  reset(spawn?: Spawn, seed?: number): void;
  step(n?: number): void;
  render(): void;
  /** Async readback of per-row trail mass in a region (default: whole map). */
  readMass(region?: Region): Promise<MassReading>;
  /** Async readback of the whole trail map in trail units, row-major. */
  readTrail(): Promise<Float32Array>;
  /** Live agent count (async readback on GPU). */
  readPopulation(): Promise<number>;
  /** Change the birth/death rules. No effect unless the engine was created with `population`. */
  setPopulation(p: Partial<PopulationParams>): void;
  destroy(): void;
}

/** Trail is stored as fixed-point u32 on WebGPU and CPU so deposits can use atomic adds. */
export const FIXED_SCALE = 1024;
/** Trail values are clamped to this many units during diffusion. */
export const MAX_TRAIL = 1_000_000;
export const DEG = Math.PI / 180;
export const TAU = Math.PI * 2;

export function mergeParams<T extends object>(base: T, p: Partial<T>): T {
  const out = { ...base };
  for (const k of Object.keys(p) as (keyof T)[]) {
    const v = p[k];
    if (typeof v === 'number' && Number.isFinite(v)) out[k] = v as T[keyof T];
  }
  return out;
}

export function clampRegion(r: Region | undefined, w: number, h: number): Region {
  if (!r) return { x: 0, y: 0, w, h };
  const x = Math.max(0, Math.min(w, Math.floor(r.x)));
  const y = Math.max(0, Math.min(h, Math.floor(r.y)));
  return {
    x,
    y,
    w: Math.max(0, Math.min(w - x, Math.floor(r.w))),
    h: Math.max(0, Math.min(h - y, Math.floor(r.h))),
  };
}
