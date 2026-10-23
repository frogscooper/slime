import { paintDisc } from './cpu';
import { STREAM, streamKey } from './rng';
import { toMask } from './obstacles';
import { AGENT_BYTES, initialFreeList, occupancyCounts, padAgents, spawnAgents } from './spawn';
import {
  clampRegion,
  DEFAULT_PARAMS,
  DEG,
  FIXED_SCALE,
  MAX_TRAIL,
  mergeParams,
  resolveCapacity,
  resolvePopulation,
  type EngineOptions,
  type PopulationParams,
  type MassReading,
  type ObstacleSource,
  type Region,
  type SlimeEngine,
  type SlimeParams,
  type Spawn,
} from './types';
import { AGENT_WGSL, DIFFUSE_WGSL, MASS_WGSL, POPULATION_WGSL, RENDER_WGSL } from './wgsl';

const AGENT_WG = 256;
const TILE = 16;

let devicePromise: Promise<GPUDevice> | null = null;

/** One GPU device shared by every engine on the page. */
export function getSharedDevice(): Promise<GPUDevice> {
  devicePromise ??= (async () => {
    if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('WebGPU is not available');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter');
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
    });
    device.lost.then(() => {
      devicePromise = null;
    });
    return device;
  })().catch((e) => {
    devicePromise = null;
    throw e;
  });
  return devicePromise;
}

interface Pipelines {
  agent: GPUComputePipeline;
  diffuse: GPUComputePipeline;
  mass: GPUComputePipeline;
  render: Map<GPUTextureFormat, GPURenderPipeline>;
  pop: {
    layout: GPUBindGroupLayout;
    deathMark: GPUComputePipeline;
    deathApply: GPUComputePipeline;
    birthMark: GPUComputePipeline;
    birthClaim: GPUComputePipeline;
    commit: GPUComputePipeline;
    finalize: GPUComputePipeline;
  } | null;
}

const pipelineCache = new WeakMap<GPUDevice, Pipelines>();

function pipelinesFor(device: GPUDevice): Pipelines {
  let p = pipelineCache.get(device);
  if (!p) {
    const compute = (code: string) =>
      device.createComputePipeline({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
      });
    p = { agent: compute(AGENT_WGSL), diffuse: compute(DIFFUSE_WGSL), mass: compute(MASS_WGSL), render: new Map(), pop: null };
    pipelineCache.set(device, p);
  }
  return p;
}

/** The population entry points share one explicit layout, so one bind group serves them all. */
function populationPipelines(device: GPUDevice) {
  const p = pipelinesFor(device);
  if (!p.pop) {
    const storage = (binding: number, type: GPUBufferBindingType = 'storage'): GPUBindGroupLayoutEntry => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type },
    });
    const layout = device.createBindGroupLayout({
      entries: [
        storage(0, 'uniform'),
        storage(1),
        storage(2),
        storage(3, 'read-only-storage'),
        storage(4),
        storage(5),
        storage(6),
        storage(7),
      ],
    });
    const pl = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const module = device.createShaderModule({ code: POPULATION_WGSL });
    const make = (entryPoint: string) => device.createComputePipeline({ layout: pl, compute: { module, entryPoint } });
    p.pop = {
      layout,
      deathMark: make('deathMark'),
      deathApply: make('deathApply'),
      birthMark: make('birthMark'),
      birthClaim: make('birthClaim'),
      commit: make('commit'),
      finalize: make('finalize'),
    };
  }
  return p.pop;
}

function renderPipeline(device: GPUDevice, format: GPUTextureFormat): GPURenderPipeline {
  const p = pipelinesFor(device);
  let rp = p.render.get(format);
  if (!rp) {
    const module = device.createShaderModule({ code: RENDER_WGSL });
    rp = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });
    p.render.set(format, rp);
  }
  return rp;
}

/**
 * WebGPU backend. Per step: agent pass (sense the current trail, turn, move, atomic deposit into
 * a per-step deposit buffer), then diffuse (trail + deposits) + decay + food into the other trail
 * buffer, then swap. Same step semantics as the CPU; runs still differ slightly from it because
 * of f32 maths and the order in which exclusion and birth conflicts resolve. Use CpuEngine for
 * exact reproduction.
 * With adaptive population, the death/birth/commit/finalize passes follow on the steps the rules say.
 */
export class WebGpuEngine implements SlimeEngine {
  readonly backend = 'webgpu' as const;
  readonly width: number;
  readonly height: number;
  readonly agentCount: number;
  readonly capacity: number;

  private _frame = 0;
  private _params: SlimeParams;
  private seed: number;
  private wrap: boolean;
  private spawn: Spawn;
  private exclusion: boolean;
  private pop: PopulationParams | null;
  private trackOcc: boolean;
  private walls: Uint8Array;
  private food: Float32Array;
  private foodDirty = false;
  private cur = 0;
  private destroyed = false;

  private ctx: GPUCanvasContext | null;
  private format: GPUTextureFormat;
  private pipes: Pipelines;
  private paramBuf: GPUBuffer;
  private agentBuf: GPUBuffer;
  private trailBufs: [GPUBuffer, GPUBuffer];
  private wallBuf: GPUBuffer;
  private foodBuf: GPUBuffer;
  private occBuf: GPUBuffer;
  /** This step's deposits, cleared before every agent pass. */
  private depBuf: GPUBuffer;
  private agentBG: GPUBindGroup[];
  private diffuseBG: GPUBindGroup[];
  private renderBG: GPUBindGroup[] = [];
  private paramData = new ArrayBuffer(80);
  private popBuf: GPUBuffer | null = null;
  private countersBuf: GPUBuffer | null = null;
  private freeBuf: GPUBuffer | null = null;
  private queueBuf: GPUBuffer | null = null;
  private markBuf: GPUBuffer | null = null;
  private popBG: GPUBindGroup | null = null;

  static async create(canvas: HTMLCanvasElement | OffscreenCanvas | null, opts: EngineOptions) {
    return new WebGpuEngine(await getSharedDevice(), canvas, opts);
  }

  constructor(
    readonly device: GPUDevice,
    canvas: HTMLCanvasElement | OffscreenCanvas | null,
    opts: EngineOptions,
  ) {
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
    const maxBind = device.limits.maxStorageBufferBindingSize;
    if (this.capacity * AGENT_BYTES > maxBind || cells * 4 > maxBind) {
      throw new Error(`Simulation exceeds maxStorageBufferBindingSize (${maxBind} bytes)`);
    }
    if (Math.ceil(this.capacity / AGENT_WG) > device.limits.maxComputeWorkgroupsPerDimension) {
      throw new Error('Too many agents for a 1D dispatch');
    }

    this.walls = new Uint8Array(cells);
    this.food = new Float32Array(cells);
    this.pipes = pipelinesFor(device);

    this.ctx = canvas ? (canvas.getContext('webgpu') as GPUCanvasContext | null) : null;
    if (canvas && !this.ctx) throw new Error('WebGPU canvas context unavailable');
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx?.configure({ device, format: this.format, alphaMode: 'opaque' });

    const S = GPUBufferUsage;
    const buf = (label: string, size: number, usage: number) =>
      device.createBuffer({ label, size: Math.max(16, size), usage });
    this.paramBuf = buf('params', 80, S.UNIFORM | S.COPY_DST);
    this.agentBuf = buf('agents', this.capacity * AGENT_BYTES, S.STORAGE | S.COPY_DST | S.COPY_SRC);
    this.trailBufs = [
      buf('trailA', cells * 4, S.STORAGE | S.COPY_DST | S.COPY_SRC),
      buf('trailB', cells * 4, S.STORAGE | S.COPY_DST | S.COPY_SRC),
    ];
    this.wallBuf = buf('walls', cells * 4, S.STORAGE | S.COPY_DST);
    this.foodBuf = buf('food', cells * 4, S.STORAGE | S.COPY_DST);
    // Always allocated: the agent shader binds it even when occupancy isn't tracked.
    this.occBuf = buf('occupancy', this.trackOcc ? cells * 4 : 16, S.STORAGE | S.COPY_DST);
    this.depBuf = buf('deposits', cells * 4, S.STORAGE | S.COPY_DST);
    if (this.pop) {
      this.popBuf = buf('population', 48, S.UNIFORM | S.COPY_DST);
      this.countersBuf = buf('counters', 16, S.STORAGE | S.COPY_DST | S.COPY_SRC);
      this.freeBuf = buf('freeList', this.capacity * 4, S.STORAGE | S.COPY_DST);
      this.queueBuf = buf('birthQueue', this.capacity * 16, S.STORAGE);
      this.markBuf = buf('populationMarks', this.capacity * 4, S.STORAGE);
      const pp = populationPipelines(device);
      this.popBG = device.createBindGroup({
        layout: pp.layout,
        entries: [this.popBuf, this.agentBuf, this.occBuf, this.wallBuf, this.countersBuf, this.freeBuf, this.queueBuf, this.markBuf].map(
          (b, i) => ({ binding: i, resource: { buffer: b } }),
        ),
      });
    }

    const bg = (pipe: GPUComputePipeline | GPURenderPipeline, bufs: GPUBuffer[]) =>
      device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })),
      });
    const [A, B] = this.trailBufs;
    this.agentBG = [A, B].map((t) =>
      bg(this.pipes.agent, [this.paramBuf, this.agentBuf, t, this.wallBuf, this.occBuf, this.depBuf]),
    );
    this.diffuseBG = [
      bg(this.pipes.diffuse, [this.paramBuf, A, B, this.wallBuf, this.foodBuf, this.depBuf]),
      bg(this.pipes.diffuse, [this.paramBuf, B, A, this.wallBuf, this.foodBuf, this.depBuf]),
    ];
    if (this.ctx) {
      const rp = renderPipeline(device, this.format);
      this.renderBG = [A, B].map((t) => bg(rp, [this.paramBuf, t, this.wallBuf, this.foodBuf]));
    }

    this.reset();
  }

  get frame() {
    return this._frame;
  }
  get params(): Readonly<SlimeParams> {
    return this._params;
  }

  private writeParams() {
    const u = new Uint32Array(this.paramData);
    const f = new Float32Array(this.paramData);
    const p = this._params;
    u[0] = this.width;
    u[1] = this.height;
    u[2] = this.capacity;
    u[3] = this._frame;
    f[4] = p.SA * DEG;
    f[5] = p.SD;
    f[6] = p.RA * DEG;
    f[7] = p.step;
    u[8] = Math.round(p.deposit * FIXED_SCALE) >>> 0;
    f[9] = 1 - p.decay;
    f[10] = p.diffuse;
    u[11] = this.wrap ? 1 : 0;
    u[12] = streamKey(this.seed, STREAM.move);
    f[13] = p.gain;
    u[14] = MAX_TRAIL * FIXED_SCALE;
    u[15] = (this.exclusion ? 1 : 0) | (this.trackOcc ? 2 : 0);
    u[16] = Math.max(0, Math.floor(p.diffuseWindow / 2));
    this.device.queue.writeBuffer(this.paramBuf, 0, this.paramData);
  }

  setParams(p: Partial<SlimeParams>) {
    this._params = mergeParams(this._params, p);
    this.writeParams();
  }

  setPopulation(p: Partial<PopulationParams>) {
    if (this.pop) this.pop = mergeParams(this.pop, p);
  }

  private writePopulation() {
    const pop = this.pop!;
    const b = new ArrayBuffer(48);
    const u = new Uint32Array(b);
    const i = new Int32Array(b);
    u[0] = this.width;
    u[1] = this.height;
    u[2] = this.wrap ? 1 : 0;
    u[3] = this.capacity;
    u[4] = this._frame;
    u[5] = streamKey(this.seed, STREAM.birth);
    u[6] = pop.gw >> 1;
    i[7] = pop.gmin;
    i[8] = pop.gmax;
    u[9] = pop.sw >> 1;
    i[10] = pop.smin;
    i[11] = pop.smax;
    this.device.queue.writeBuffer(this.popBuf!, 0, b);
  }

  async readPopulation(): Promise<number> {
    if (!this.countersBuf || this.destroyed) return this.agentCount;
    const stage = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.countersBuf, 0, stage, 0, 16);
    this.device.queue.submit([enc.finish()]);
    try {
      await stage.mapAsync(GPUMapMode.READ);
      const free = new Int32Array(stage.getMappedRange())[0];
      stage.unmap();
      return this.capacity - free;
    } finally {
      stage.destroy();
    }
  }

  setObstacles(src: ObstacleSource | null) {
    this.walls = src ? toMask(src, this.width, this.height) : new Uint8Array(this.width * this.height);
    this.device.queue.writeBuffer(this.wallBuf, 0, Uint32Array.from(this.walls));
  }

  addFood(x: number, y: number, strength: number, radius = 2) {
    paintDisc(this.food, this.width, this.height, x, y, radius, strength);
    this.foodDirty = true;
  }

  clearFood() {
    this.food.fill(0);
    this.foodDirty = true;
  }

  reset(spawn?: Spawn, seed?: number) {
    if (spawn) this.spawn = spawn;
    if (seed !== undefined) this.seed = seed >>> 0;
    const { agentCount: n, capacity: cap, width: w, height: h } = this;
    const agents = padAgents(spawnAgents(n, w, h, this.spawn, this.seed, this.walls, this.exclusion), n, cap);
    this.device.queue.writeBuffer(this.agentBuf, 0, agents);
    if (this.trackOcc) this.device.queue.writeBuffer(this.occBuf, 0, occupancyCounts(agents, cap, w, h));
    if (this.pop) {
      this.device.queue.writeBuffer(this.freeBuf!, 0, initialFreeList(n, cap));
      this.device.queue.writeBuffer(this.countersBuf!, 0, new Int32Array([cap - n, 0, 0, 0]));
    }
    const enc = this.device.createCommandEncoder();
    for (const t of this.trailBufs) enc.clearBuffer(t);
    this.device.queue.submit([enc.finish()]);
    this.cur = 0;
    this._frame = 0;
    this.writeParams();
  }

  step(n = 1) {
    if (this.destroyed) return;
    if (this.foodDirty) {
      this.device.queue.writeBuffer(this.foodBuf, 0, this.food);
      this.foodDirty = false;
    }
    const agentGroups = Math.ceil(this.capacity / AGENT_WG);
    for (let k = 0; k < n; k++) {
      // Each step gets its own submit so the frame counter in the uniform buffer advances.
      this.writeParams();
      const enc = this.device.createCommandEncoder();
      enc.clearBuffer(this.depBuf);
      const pass = enc.beginComputePass();
      if (agentGroups > 0) {
        pass.setPipeline(this.pipes.agent);
        pass.setBindGroup(0, this.agentBG[this.cur]);
        pass.dispatchWorkgroups(agentGroups);
      }
      pass.setPipeline(this.pipes.diffuse);
      pass.setBindGroup(0, this.diffuseBG[this.cur]);
      pass.dispatchWorkgroups(Math.ceil(this.width / TILE), Math.ceil(this.height / TILE));
      if (this.pop && agentGroups > 0) this.encodePopulation(pass, this.pop, agentGroups);
      pass.end();
      this.device.queue.submit([enc.finish()]);
      this.cur ^= 1;
      this._frame++;
    }
  }

  private encodePopulation(pass: GPUComputePassEncoder, pop: PopulationParams, groups: number) {
    const next = this._frame + 1;
    const doDeath = pop.sf > 0 && next % pop.sf === 0;
    const doBirth = pop.gf > 0 && next % pop.gf === 0;
    if (!doDeath && !doBirth) return;
    this.writePopulation();
    const pp = populationPipelines(this.device);
    pass.setBindGroup(0, this.popBG!);
    if (doDeath) {
      pass.setPipeline(pp.deathMark);
      pass.dispatchWorkgroups(groups);
      pass.setPipeline(pp.deathApply);
      pass.dispatchWorkgroups(groups);
    }
    if (doBirth) {
      pass.setPipeline(pp.birthMark);
      pass.dispatchWorkgroups(groups);
      pass.setPipeline(pp.birthClaim);
      pass.dispatchWorkgroups(groups);
      pass.setPipeline(pp.commit);
      pass.dispatchWorkgroups(groups);
      pass.setPipeline(pp.finalize);
      pass.dispatchWorkgroups(1);
    }
  }

  render() {
    if (!this.ctx || this.destroyed) return;
    if (this.foodDirty) {
      this.device.queue.writeBuffer(this.foodBuf, 0, this.food);
      this.foodDirty = false;
    }
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: this.ctx.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    pass.setPipeline(renderPipeline(this.device, this.format));
    pass.setBindGroup(0, this.renderBG[this.cur]);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  async readMass(region?: Region): Promise<MassReading> {
    const r = clampRegion(region, this.width, this.height);
    if (r.h === 0 || r.w === 0 || this.destroyed) return { rows: new Float32Array(r.h), total: 0 };
    const d = this.device;
    const S = GPUBufferUsage;
    const uni = d.createBuffer({ size: 32, usage: S.UNIFORM | S.COPY_DST });
    d.queue.writeBuffer(uni, 0, new Uint32Array([r.x, r.y, r.w, r.h, this.width, 0, 0, 0]));
    const out = d.createBuffer({ size: Math.max(16, r.h * 4), usage: S.STORAGE | S.COPY_SRC });
    const stage = d.createBuffer({ size: Math.max(16, r.h * 4), usage: S.MAP_READ | S.COPY_DST });
    const bg = d.createBindGroup({
      layout: this.pipes.mass.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uni } },
        { binding: 1, resource: { buffer: this.trailBufs[this.cur] } },
        { binding: 2, resource: { buffer: out } },
      ],
    });
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipes.mass);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(r.h / 64));
    pass.end();
    enc.copyBufferToBuffer(out, 0, stage, 0, r.h * 4);
    d.queue.submit([enc.finish()]);
    try {
      await stage.mapAsync(GPUMapMode.READ);
      const rows = new Float32Array(stage.getMappedRange(0, r.h * 4).slice(0));
      stage.unmap();
      let total = 0;
      for (const v of rows) total += v;
      return { rows, total };
    } finally {
      uni.destroy();
      out.destroy();
      stage.destroy();
    }
  }

  async readTrail(): Promise<Float32Array> {
    const size = this.width * this.height * 4;
    const stage = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.trailBufs[this.cur], 0, stage, 0, size);
    this.device.queue.submit([enc.finish()]);
    try {
      await stage.mapAsync(GPUMapMode.READ);
      const raw = new Uint32Array(stage.getMappedRange());
      const out = new Float32Array(raw.length);
      for (let i = 0; i < raw.length; i++) out[i] = raw[i] / FIXED_SCALE;
      stage.unmap();
      return out;
    } finally {
      stage.destroy();
    }
  }

  destroy() {
    if (this.destroyed) return;
    this.destroyed = true;
    this.ctx?.unconfigure();
    for (const b of [this.paramBuf, this.agentBuf, ...this.trailBufs, this.wallBuf, this.foodBuf, this.occBuf, this.depBuf]) b.destroy();
    for (const b of [this.popBuf, this.countersBuf, this.freeBuf, this.queueBuf, this.markBuf]) b?.destroy();
  }
}
