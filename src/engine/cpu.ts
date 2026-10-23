import { toMask } from './obstacles';
import { FOOD_RGB, ramp, WALL_RGB } from './ramp';
import { hash3, pcg, rand01, STREAM, streamKey } from './rng';
import { initialFreeList, occupancyCounts, padAgents, spawnAgents } from './spawn';
import {
  clampRegion,
  DEAD,
  DEFAULT_PARAMS,
  MOVED,
  DEG,
  FIXED_SCALE,
  MAX_TRAIL,
  mergeParams,
  resolveCapacity,
  resolvePopulation,
  TAU,
  type EngineOptions,
  type PopulationParams,
  type MassReading,
  type ObstacleSource,
  type Region,
  type SlimeEngine,
  type SlimeParams,
  type Spawn,
} from './types';

type Ctx2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

/** Moore neighbourhood, in the order births scan it. Shared with the WGSL population pass. */
export const DIRS8: readonly [number, number][] = [
  [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1],
];

/**
 * Deterministic reference implementation. Same seed and params give bit-identical results on
 * any JS engine, so use it to validate results and as the last-resort fallback.
 *
 * Each step follows Jones's scheduler: every agent senses the trail as it was at the start of the
 * step and moves, then all deposits are applied, then diffuse + decay. With exclusion, agents move
 * in a fresh random order each step (as in Jones 2011), so no agent index is favoured in conflicts.
 * The trail uses the same u32 fixed-point representation as the WebGPU backend. Runs headless
 * when no canvas is given.
 *
 * Map edges (when not wrapping) absorb trail during diffusion, as in Jones's fixed boundaries:
 * off-map neighbours count as zero. Walls reflect: they are left out of the mean.
 *
 * With adaptive population, deaths then births run after diffusion on the steps the rules say.
 * Each is synchronous like movement: window counts are taken for every agent first, then acted on.
 * Birth-cell conflicts go to the lower agent index; children then take the lowest free slots.
 */
export class CpuEngine implements SlimeEngine {
  readonly backend = 'cpu' as const;
  readonly width: number;
  readonly height: number;
  readonly agentCount: number;
  readonly capacity: number;
  /** Agent state, 4 floats per slot: x, y, angle, species (bit pattern of a u32; DEAD = empty). */
  agents: Float32Array;
  /** The same memory as `agents`, viewed as u32 words. */
  private words: Uint32Array;

  private _frame = 0;
  private _params: SlimeParams;
  private seed: number;
  private wrap: boolean;
  private spawn: Spawn;
  private exclusion: boolean;
  private pop: PopulationParams | null;
  /** Agents per cell; maintained when exclusion or adaptive population is on. */
  private occ: Uint32Array;
  private trackOcc: boolean;
  private free: Uint32Array;
  private freeCount = 0;
  private live = 0;
  private mark: Uint8Array;
  /** Per-step random update order (exclusion only). */
  private order: Uint32Array;
  private trail: Uint32Array;
  private scratch: Uint32Array;
  private depositCell: Int32Array;
  private walls: Uint8Array;
  private food: Float32Array;
  private ctx: Ctx2D | null = null;
  private image: ImageData | null = null;
  private stage: OffscreenCanvas | null = null;

  constructor(opts: EngineOptions, canvas?: HTMLCanvasElement | OffscreenCanvas | null) {
    this.width = opts.width | 0;
    this.height = opts.height | 0;
    this.agentCount = opts.agents | 0;
    this._params = mergeParams(DEFAULT_PARAMS, opts.params ?? {});
    this.seed = (opts.seed ?? 1) >>> 0;
    this.wrap = opts.wrap ?? true;
    this.spawn = opts.spawn ?? 'disc';
    this.exclusion = opts.exclusion ?? false;
    this.pop = resolvePopulation(opts);
    this.capacity = resolveCapacity(opts);
    this.trackOcc = this.exclusion || this.pop !== null;
    const cells = this.width * this.height;
    this.trail = new Uint32Array(cells);
    this.scratch = new Uint32Array(cells);
    this.walls = new Uint8Array(cells);
    this.food = new Float32Array(cells);
    this.depositCell = new Int32Array(this.capacity);
    this.agents = new Float32Array(0);
    this.words = new Uint32Array(0);
    this.occ = new Uint32Array(0);
    this.free = new Uint32Array(0);
    this.mark = new Uint8Array(this.pop ? this.capacity : 0);
    this.order = new Uint32Array(this.exclusion ? this.capacity : 0);
    this.respawn();
    if (canvas) {
      this.ctx = canvas.getContext('2d') as Ctx2D | null;
      if (!this.ctx) throw new Error('2D canvas context unavailable');
    }
  }

  get frame() {
    return this._frame;
  }
  get params(): Readonly<SlimeParams> {
    return this._params;
  }

  setParams(p: Partial<SlimeParams>) {
    this._params = mergeParams(this._params, p);
  }

  setObstacles(src: ObstacleSource | null) {
    this.walls = src ? toMask(src, this.width, this.height) : new Uint8Array(this.width * this.height);
  }

  addFood(x: number, y: number, strength: number, radius = 2) {
    paintDisc(this.food, this.width, this.height, x, y, radius, strength);
  }

  clearFood() {
    this.food.fill(0);
  }

  reset(spawn?: Spawn, seed?: number) {
    if (spawn) this.spawn = spawn;
    if (seed !== undefined) this.seed = seed >>> 0;
    this.respawn();
    this.trail.fill(0);
    this._frame = 0;
  }

  private respawn() {
    const { agentCount: n, capacity: cap, width: w, height: h } = this;
    const buf = padAgents(spawnAgents(n, w, h, this.spawn, this.seed, this.walls, this.exclusion), n, cap);
    this.agents = new Float32Array(buf);
    this.words = new Uint32Array(buf);
    this.occ = this.trackOcc ? occupancyCounts(buf, cap, w, h) : new Uint32Array(0);
    this.free = initialFreeList(n, cap);
    this.freeCount = cap - n;
    this.live = n;
  }

  setPopulation(p: Partial<PopulationParams>) {
    if (this.pop) this.pop = mergeParams(this.pop, p);
  }

  /** Live agent count. */
  get population() {
    return this.live;
  }

  readPopulation() {
    return Promise.resolve(this.live);
  }

  step(n = 1) {
    for (let k = 0; k < n; k++) {
      this.agentPass();
      this.diffusePass();
      if (this.pop) this.populationPass(this.pop);
      this._frame++;
    }
  }

  /** Agents in the (2r+1)^2 window around cell c, c included. */
  private windowCount(c: number, r: number): number {
    const { width: W, height: H, occ, wrap } = this;
    const cx = c % W;
    const cy = (c / W) | 0;
    let n = 0;
    for (let dy = -r; dy <= r; dy++) {
      let y = cy + dy;
      if (wrap) y = (y + H) % H;
      else if (y < 0 || y >= H) continue;
      for (let dx = -r; dx <= r; dx++) {
        let x = cx + dx;
        if (wrap) x = (x + W) % W;
        else if (x < 0 || x >= W) continue;
        n += occ[y * W + x];
      }
    }
    return n;
  }

  /** Neighbour k of cell c (DIRS8 order), or -1 if off-map or a wall. */
  private neighbourCell(c: number, k: number): number {
    const { width: W, height: H } = this;
    let x = (c % W) + DIRS8[k][0];
    let y = ((c / W) | 0) + DIRS8[k][1];
    if (this.wrap) {
      x = (x + W) % W;
      y = (y + H) % H;
    } else if (x < 0 || y < 0 || x >= W || y >= H) {
      return -1;
    }
    const j = y * W + x;
    return this.walls[j] ? -1 : j;
  }

  private populationPass(pop: PopulationParams) {
    const { capacity: cap, agents: f, words: u, occ, width: W, mark } = this;
    const next = this._frame + 1;
    // Snapshot: flag every live agent whose window count is inside (or outside) [lo, hi].
    const markWindow = (r: number, lo: number, hi: number, inside: boolean, needMoved: boolean) => {
      for (let i = 0; i < cap; i++) {
        const o = i * 4;
        mark[i] = 0;
        if (u[o + 3] & DEAD) continue;
        if (needMoved && !(u[o + 3] & MOVED)) continue;
        const n = this.windowCount(this.cellOf(f[o], f[o + 1]), r);
        if ((n >= lo && n <= hi) === inside) mark[i] = 1;
      }
    };

    if (pop.sf > 0 && next % pop.sf === 0) {
      markWindow(pop.sw >> 1, pop.smin, pop.smax, false, false);
      for (let i = 0; i < cap; i++) {
        if (!mark[i]) continue;
        const o = i * 4;
        u[o + 3] |= DEAD;
        occ[this.cellOf(f[o], f[o + 1])]--;
        this.free[this.freeCount++] = i;
        this.live--;
      }
    }

    if (pop.gf > 0 && next % pop.gf === 0) {
      // Only agents that moved forward successfully on this step may divide.
      markWindow(pop.gw >> 1, pop.gmin, pop.gmax, true, true);
      const key = streamKey(this.seed, STREAM.birth);
      const childCell: number[] = [];
      const childAngle: number[] = [];
      for (let i = 0; i < cap; i++) {
        if (!mark[i]) continue;
        const o = i * 4;
        const c = this.cellOf(f[o], f[o + 1]);
        let h = hash3(i, this._frame, key);
        const start = h % 8;
        for (let k = 0; k < 8; k++) {
          const nc = this.neighbourCell(c, (start + k) % 8);
          if (nc < 0 || occ[nc] !== 0) continue;
          occ[nc] = 1;
          h = pcg(h);
          childCell.push(nc);
          childAngle.push(rand01(h) * TAU);
          break;
        }
      }
      // Commit: children take free slots from the top of the stack; the rest are dropped.
      const used = Math.min(childCell.length, this.freeCount);
      for (let q = 0; q < childCell.length; q++) {
        const nc = childCell[q];
        if (q >= used) {
          occ[nc]--;
          continue;
        }
        const o = this.free[this.freeCount - 1 - q] * 4;
        f[o] = (nc % W) + 0.5;
        f[o + 1] = ((nc / W) | 0) + 0.5;
        f[o + 2] = childAngle[q];
        u[o + 3] = 0;
      }
      this.freeCount -= used;
      this.live += used;
    }
  }

  /** Cell index for a position, or -1 when off-map and not wrapping. */
  private cellOf(x: number, y: number): number {
    const W = this.width;
    const H = this.height;
    if (this.wrap) {
      x -= W * Math.floor(x / W);
      y -= H * Math.floor(y / H);
    } else if (x < 0 || y < 0 || x >= W || y >= H) {
      return -1;
    }
    return Math.min(Math.floor(y), H - 1) * W + Math.min(Math.floor(x), W - 1);
  }

  private sense(x: number, y: number, a: number, sd: number): number {
    const c = this.cellOf(x + sd * Math.cos(a), y + sd * Math.sin(a));
    return c < 0 || this.walls[c] !== 0 ? 0 : this.trail[c];
  }

  private agentPass() {
    const { width: W, height: H, capacity: N, walls, trail, agents: f, words: u, depositCell, occ, exclusion, trackOcc } = this;
    const p = this._params;
    const sa = p.SA * DEG;
    const ra = p.RA * DEG;
    const sd = p.SD;
    const st = p.step;
    const dep = Math.round(p.deposit * FIXED_SCALE) >>> 0;
    const key = streamKey(this.seed, STREAM.move);

    // Movement only interacts through exclusion, so only then does the update order matter.
    // Fisher-Yates shuffle keyed on (frame, seed), so it stays deterministic.
    const order = exclusion ? this.order : null;
    if (order) {
      const okey = streamKey(this.seed, STREAM.order);
      for (let k = 0; k < N; k++) order[k] = k;
      for (let k = N - 1; k > 0; k--) {
        const j = Math.floor(rand01(hash3(k, this._frame, okey)) * (k + 1));
        const t = order[k];
        order[k] = order[j];
        order[j] = t;
      }
    }

    for (let t = 0; t < N; t++) {
      const i = order ? order[t] : t;
      const o = i * 4;
      if (u[o + 3] & DEAD) {
        depositCell[i] = -1;
        continue;
      }
      const x = f[o];
      const y = f[o + 1];
      let ang = f[o + 2];
      let h = hash3(i, this._frame, key);

      const F = this.sense(x, y, ang, sd);
      const L = this.sense(x, y, ang + sa, sd);
      const R = this.sense(x, y, ang - sa, sd);
      if (F > L && F > R) {
        // keep heading
      } else if (F < L && F < R) {
        ang += rand01(h) < 0.5 ? ra : -ra;
      } else if (L > R) {
        ang += ra;
      } else if (R > L) {
        ang -= ra;
      }

      h = pcg(h);
      let nx = x + st * Math.cos(ang);
      let ny = y + st * Math.sin(ang);
      if (this.wrap) {
        nx -= W * Math.floor(nx / W);
        ny -= H * Math.floor(ny / H);
      }
      // Take the cell from the exact float32 value that gets stored. Rounding can turn 255.99999
      // into 256, which wraps to cell 0 next time; the occupancy map must agree with that.
      nx = Math.fround(nx);
      ny = Math.fround(ny);
      const here = this.cellOf(x, y);
      const c = this.cellOf(nx, ny);
      const inWall = here >= 0 && walls[here] !== 0;
      const blocked =
        c < 0 || (walls[c] !== 0 && !inWall) || (exclusion && c !== here && occ[c] !== 0);
      if (blocked) {
        ang = rand01(h) * TAU;
        depositCell[i] = -1;
        u[o + 3] &= ~MOVED;
      } else {
        u[o + 3] |= MOVED;
        if (trackOcc && c !== here) {
          occ[c]++;
          occ[here]--;
        }
        f[o] = nx;
        f[o + 1] = ny;
        depositCell[i] = c;
      }
      f[o + 2] = ang - TAU * Math.floor(ang / TAU);
    }

    for (let i = 0; i < N; i++) {
      const c = depositCell[i];
      if (c >= 0) trail[c] = (trail[c] + dep) >>> 0;
    }
  }

  private diffusePass() {
    const { width: W, height: H, walls, food, wrap } = this;
    const src = this.trail;
    const dst = this.scratch;
    const keep = 1 - this._params.decay;
    const mixK = this._params.diffuse;
    const r = Math.max(0, Math.floor(this._params.diffuseWindow / 2));
    const maxT = MAX_TRAIL * FIXED_SCALE;

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        if (walls[idx] !== 0) {
          dst[idx] = 0;
          continue;
        }
        let sum = 0;
        let n = 0;
        for (let dy = -r; dy <= r; dy++) {
          let yy = y + dy;
          if (wrap) yy = (((yy % H) + H) % H);
          else if (yy < 0 || yy >= H) {
            n += 2 * r + 1; // absorbing edge: off-map cells count as zero
            continue;
          }
          for (let dx = -r; dx <= r; dx++) {
            let xx = x + dx;
            if (wrap) xx = (((xx % W) + W) % W);
            else if (xx < 0 || xx >= W) {
              n++;
              continue;
            }
            const j = yy * W + xx;
            if (walls[j] !== 0) continue;
            sum += src[j];
            n++;
          }
        }
        const c = src[idx];
        const v = (c + (sum / n - c) * mixK) * keep + food[idx] * FIXED_SCALE;
        // Clamped at 0: the unsigned trail can't hold negative (repellent) values.
        dst[idx] = Math.floor(Math.min(Math.max(v, 0), maxT) + 0.5);
      }
    }
    this.trail = dst;
    this.scratch = src;
  }

  render() {
    const ctx = this.ctx;
    if (!ctx) return;
    const W = this.width;
    const H = this.height;
    if (!this.image) this.image = new ImageData(W, H);
    const px = this.image.data;
    const gain = this._params.gain;
    for (let i = 0; i < W * H; i++) {
      let r: number, g: number, b: number;
      if (this.walls[i]) {
        [r, g, b] = WALL_RGB;
      } else {
        [r, g, b] = ramp(1 - Math.exp(-(this.trail[i] / FIXED_SCALE) * gain));
        if (this.food[i] > 0) {
          r += (FOOD_RGB[0] - r) * 0.7;
          g += (FOOD_RGB[1] - g) * 0.7;
          b += (FOOD_RGB[2] - b) * 0.7;
        }
      }
      px[i * 4] = r * 255;
      px[i * 4 + 1] = g * 255;
      px[i * 4 + 2] = b * 255;
      px[i * 4 + 3] = 255;
    }
    const cv = ctx.canvas;
    if (cv.width === W && cv.height === H) {
      ctx.putImageData(this.image, 0, 0);
    } else {
      this.stage ??= new OffscreenCanvas(W, H);
      this.stage.getContext('2d')!.putImageData(this.image, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(this.stage, 0, 0, cv.width, cv.height);
    }
  }

  readMassSync(region?: Region): MassReading {
    const r = clampRegion(region, this.width, this.height);
    const rows = new Float32Array(r.h);
    let total = 0;
    for (let y = 0; y < r.h; y++) {
      let s = 0;
      const base = (r.y + y) * this.width + r.x;
      for (let x = 0; x < r.w; x++) s += this.trail[base + x];
      rows[y] = s / FIXED_SCALE;
      total += rows[y];
    }
    return { rows, total };
  }

  readMass(region?: Region) {
    return Promise.resolve(this.readMassSync(region));
  }

  /**
   * Live agents per row of a region (default: whole map). Unlike readMass, this measures the
   * organism itself rather than the chemoattractant, which also includes projected food.
   */
  readAgentRowsSync(region?: Region): MassReading {
    const r = clampRegion(region, this.width, this.height);
    const rows = new Float32Array(r.h);
    const { agents: f, words: u } = this;
    let total = 0;
    for (let i = 0; i < this.capacity; i++) {
      if (u[i * 4 + 3] & DEAD) continue;
      const x = Math.floor(f[i * 4]);
      const y = Math.floor(f[i * 4 + 1]);
      if (x < r.x || x >= r.x + r.w || y < r.y || y >= r.y + r.h) continue;
      rows[y - r.y]++;
      total++;
    }
    return { rows, total };
  }

  readTrailSync(): Float32Array {
    const out = new Float32Array(this.trail.length);
    for (let i = 0; i < out.length; i++) out[i] = this.trail[i] / FIXED_SCALE;
    return out;
  }

  readTrail() {
    return Promise.resolve(this.readTrailSync());
  }

  /** Raw fixed-point trail, for exact comparisons. */
  rawTrail(): Uint32Array {
    return this.trail;
  }

  destroy() {
    this.ctx = null;
  }
}

/** Set a disc of cells to `value`. Shared by all backends for food painting. */
export function paintDisc(
  arr: Float32Array,
  w: number,
  h: number,
  cx: number,
  cy: number,
  radius: number,
  value: number,
) {
  const r = Math.max(0, radius);
  const x0 = Math.max(0, Math.floor(cx - r));
  const x1 = Math.min(w - 1, Math.floor(cx + r));
  const y0 = Math.max(0, Math.floor(cy - r));
  const y1 = Math.min(h - 1, Math.floor(cy + r));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const dx = x + 0.5 - cx;
      const dy = y + 0.5 - cy;
      if (dx * dx + dy * dy <= r * r + 0.5) arr[y * w + x] = value;
    }
  }
}
