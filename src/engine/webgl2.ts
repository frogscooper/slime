import { paintDisc } from './cpu';
import { toMask } from './obstacles';
import { rampShader } from './ramp';
import { PCG_GLSL, STREAM, streamKey } from './rng';
import { spawnAgents } from './spawn';
import {
  clampRegion,
  DEFAULT_PARAMS,
  DEG,
  MAX_TRAIL,
  mergeParams,
  type EngineOptions,
  type MassReading,
  type ObstacleSource,
  type Region,
  type SlimeEngine,
  type SlimeParams,
  type Spawn,
} from './types';

const HEADER = `#version 300 es
precision highp float;
precision highp int;
`;

const FULLSCREEN_VS = `${HEADER}
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const CELL_GLSL = `
uniform ivec2 uSize;
uniform bool uWrap;
uniform sampler2D uWalls;
vec2 wrapPos(vec2 p) { vec2 s = vec2(uSize); return p - s * floor(p / s); }
bool cellOf(vec2 p, out ivec2 c) {
  vec2 q = p;
  if (uWrap) q = wrapPos(q);
  else if (q.x < 0.0 || q.y < 0.0 || q.x >= float(uSize.x) || q.y >= float(uSize.y)) return false;
  c = min(ivec2(q), uSize - 1);
  return true;
}
bool isWall(ivec2 c) { return texelFetch(uWalls, c, 0).r > 0.5; }
`;

/** Agent update: one texel per agent, RGBA32F = (x, y, angle, species). Blocked agents store -(species+1). */
const UPDATE_FS = `${HEADER}
${PCG_GLSL}
${CELL_GLSL}
uniform sampler2D uAgents;
uniform sampler2D uTrail;
uniform int uAgentW;
uniform int uCount;
uniform uint uFrame;
uniform uint uSeed;
uniform float uSA, uSD, uRA, uStep;
uniform sampler2D uOcc;
uniform bool uExclusion;
out vec4 o;
const float TAU = 6.283185307179586;

float sense(vec2 p, float a) {
  ivec2 c;
  if (!cellOf(p + uSD * vec2(cos(a), sin(a)), c) || isWall(c)) return 0.0;
  return texelFetch(uTrail, c, 0).r;
}

void main() {
  ivec2 t = ivec2(gl_FragCoord.xy);
  int i = t.y * uAgentW + t.x;
  vec4 a = texelFetch(uAgents, t, 0);
  if (i >= uCount) { o = a; return; }
  float species = a.w < 0.0 ? -a.w - 1.0 : a.w;
  // uSeed holds the movement stream key (streamKey(seed, STREAM.move)), computed on the host.
  uint h = hash3(uint(i), uFrame, uSeed);

  float f = sense(a.xy, a.z);
  float l = sense(a.xy, a.z + uSA);
  float r = sense(a.xy, a.z - uSA);
  float ang = a.z;
  if (f > l && f > r) {
  } else if (f < l && f < r) {
    ang += rand01(h) < 0.5 ? uRA : -uRA;
  } else if (l > r) {
    ang += uRA;
  } else if (r > l) {
    ang -= uRA;
  }

  h = pcg(h);
  vec2 np = a.xy + uStep * vec2(cos(ang), sin(ang));
  ivec2 here, c;
  bool inWall = cellOf(a.xy, here) && isWall(here);
  vec2 pos = a.xy;
  bool moved = false;
  // Exclusion here only sees occupancy at the start of the step: two agents can still move into
  // the same empty cell in one step. Exact exclusion needs atomics (CPU / WebGPU).
  if (!cellOf(np, c) || (isWall(c) && !inWall) ||
      (uExclusion && c != here && texelFetch(uOcc, c, 0).r > 0.5)) {
    ang = rand01(h) * TAU;
  } else {
    pos = uWrap ? wrapPos(np) : np;
    moved = true;
  }
  ang = ang - TAU * floor(ang / TAU);
  o = vec4(pos, ang, moved ? species : -species - 1.0);
}`;

/** Deposit: one point per agent, additively blended into the trail (or occupancy) texture. */
const DEPOSIT_VS = `${HEADER}
uniform sampler2D uAgents;
uniform int uAgentW;
uniform ivec2 uSize;
uniform bool uAll;
void main() {
  vec4 a = texelFetch(uAgents, ivec2(gl_VertexID % uAgentW, gl_VertexID / uAgentW), 0);
  gl_PointSize = 1.0;
  if (a.w < 0.0 && !uAll) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec2 c = (floor(a.xy) + 0.5) / vec2(uSize);
  gl_Position = vec4(c * 2.0 - 1.0, 0.0, 1.0);
}`;

const DEPOSIT_FS = `${HEADER}
uniform float uDeposit;
out vec4 o;
void main() { o = vec4(uDeposit, 0.0, 0.0, 0.0); }`;

const DIFFUSE_FS = `${HEADER}
${CELL_GLSL}
uniform sampler2D uTrail;
uniform sampler2D uFood;
uniform float uKeep, uDiffuse, uMax;
uniform int uRadius;
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  if (isWall(p)) { o = vec4(0.0); return; }
  float sum = 0.0;
  float n = 0.0;
  for (int dy = -uRadius; dy <= uRadius; dy++) {
    for (int dx = -uRadius; dx <= uRadius; dx++) {
      ivec2 q = p + ivec2(dx, dy);
      if (uWrap) q = ((q % uSize) + uSize) % uSize;
      else if (q.x < 0 || q.y < 0 || q.x >= uSize.x || q.y >= uSize.y) {
        n += 1.0; // absorbing edge: off-map cells count as zero
        continue;
      }
      if (isWall(q)) continue;
      sum += texelFetch(uTrail, q, 0).r;
      n += 1.0;
    }
  }
  float c = texelFetch(uTrail, p, 0).r;
  float v = mix(c, sum / n, uDiffuse) * uKeep + texelFetch(uFood, p, 0).r;
  o = vec4(clamp(v, 0.0, uMax), 0.0, 0.0, 1.0);
}`;

const RENDER_FS = `${HEADER}
${rampShader('glsl')}
uniform ivec2 uSize;
uniform vec2 uCanvas;
uniform sampler2D uTrail;
uniform sampler2D uWalls;
uniform sampler2D uFood;
uniform float uGain;
out vec4 o;
void main() {
  vec2 uv = gl_FragCoord.xy / uCanvas;
  ivec2 p = min(ivec2(uv.x * float(uSize.x), (1.0 - uv.y) * float(uSize.y)), uSize - 1);
  if (texelFetch(uWalls, p, 0).r > 0.5) { o = vec4(WALL_RGB, 1.0); return; }
  float v = texelFetch(uTrail, p, 0).r;
  vec3 col = ramp(1.0 - exp(-v * uGain));
  if (texelFetch(uFood, p, 0).r > 0.0) col = mix(col, FOOD_RGB, 0.7);
  o = vec4(col, 1.0);
}`;

class Program {
  readonly prog: WebGLProgram;
  private locs = new Map<string, WebGLUniformLocation | null>();
  constructor(
    private gl: WebGL2RenderingContext,
    vs: string,
    fs: string,
  ) {
    const sh = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(`GLSL: ${gl.getShaderInfoLog(s)}`);
      return s;
    };
    this.prog = gl.createProgram()!;
    gl.attachShader(this.prog, sh(gl.VERTEX_SHADER, vs));
    gl.attachShader(this.prog, sh(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(this.prog);
    if (!gl.getProgramParameter(this.prog, gl.LINK_STATUS)) throw new Error(`GLSL link: ${gl.getProgramInfoLog(this.prog)}`);
  }
  u(name: string) {
    if (!this.locs.has(name)) this.locs.set(name, this.gl.getUniformLocation(this.prog, name));
    return this.locs.get(name)!;
  }
  use() {
    this.gl.useProgram(this.prog);
    return this;
  }
}

/**
 * WebGL2 backend. Agent state lives in float textures (ping-pong); deposits are gl.POINTS with
 * additive blending into the trail texture. Needs EXT_color_buffer_float; uses an R32F trail when
 * EXT_float_blend is available and R16F otherwise. Trail is plain float here, not fixed point.
 */
export class WebGl2Engine implements SlimeEngine {
  readonly backend = 'webgl2' as const;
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
  private walls: Uint8Array;
  private food: Float32Array;
  private foodDirty = false;
  private destroyed = false;

  private gl: WebGL2RenderingContext;
  private vao: WebGLVertexArrayObject;
  private agentW: number;
  private agentH: number;
  private agentTex: WebGLTexture[];
  private agentFB: WebGLFramebuffer[];
  private trailTex: WebGLTexture[];
  private trailFB: WebGLFramebuffer[];
  private wallTex: WebGLTexture;
  private foodTex: WebGLTexture;
  private occTex: WebGLTexture | null = null;
  private occFB: WebGLFramebuffer | null = null;
  private ac = 0;
  private tc = 0;
  private pUpdate: Program;
  private pDeposit: Program;
  private pDiffuse: Program;
  private pRender: Program;

  constructor(
    private canvas: HTMLCanvasElement | OffscreenCanvas,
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
    // Birth needs a scatter into free slots, which WebGL2 can't do without atomics.
    if (opts.population) throw new Error('Adaptive population needs WebGPU or the CPU engine');
    this.capacity = this.agentCount;
    this.walls = new Uint8Array(this.width * this.height);
    this.food = new Float32Array(this.width * this.height);

    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, depth: false }) as WebGL2RenderingContext | null;
    if (!gl) throw new Error('WebGL2 unavailable');
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('EXT_color_buffer_float unavailable');
    const floatBlend = !!gl.getExtension('EXT_float_blend');
    this.gl = gl;
    this.vao = gl.createVertexArray()!;

    const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
    this.agentW = Math.max(1, Math.min(this.agentCount, maxTex));
    this.agentH = Math.max(1, Math.ceil(this.agentCount / this.agentW));
    if (this.agentH > maxTex || this.width > maxTex || this.height > maxTex) throw new Error('Simulation exceeds MAX_TEXTURE_SIZE');

    const trailFmt = floatBlend ? gl.R32F : gl.R16F;
    this.agentTex = [0, 1].map(() => this.tex(gl.RGBA32F, this.agentW, this.agentH, gl.RGBA, gl.FLOAT, null));
    this.agentFB = this.agentTex.map((t) => this.fb(t));
    this.trailTex = [0, 1].map(() => this.tex(trailFmt, this.width, this.height, gl.RED, gl.FLOAT, null));
    this.trailFB = this.trailTex.map((t) => this.fb(t));
    this.wallTex = this.tex(gl.R8, this.width, this.height, gl.RED, gl.UNSIGNED_BYTE, null);
    this.foodTex = this.tex(gl.R32F, this.width, this.height, gl.RED, gl.FLOAT, null);
    if (this.exclusion) {
      this.occTex = this.tex(trailFmt, this.width, this.height, gl.RED, gl.FLOAT, null);
      this.occFB = this.fb(this.occTex);
    }

    this.pUpdate = new Program(gl, FULLSCREEN_VS, UPDATE_FS);
    this.pDeposit = new Program(gl, DEPOSIT_VS, DEPOSIT_FS);
    this.pDiffuse = new Program(gl, FULLSCREEN_VS, DIFFUSE_FS);
    this.pRender = new Program(gl, FULLSCREEN_VS, RENDER_FS);

    this.setObstacles(null);
    this.uploadFood();
    this.reset();
  }

  get frame() {
    return this._frame;
  }
  get params(): Readonly<SlimeParams> {
    return this._params;
  }

  private tex(internal: number, w: number, h: number, format: number, type: number, data: ArrayBufferView | null) {
    const gl = this.gl;
    const t = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  private fb(t: WebGLTexture) {
    const gl = this.gl;
    const f = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('Float framebuffer incomplete');
    return f;
  }

  private bindTex(unit: number, t: WebGLTexture, prog: Program, name: string) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.uniform1i(prog.u(name), unit);
  }

  private cellUniforms(p: Program) {
    const gl = this.gl;
    gl.uniform2i(p.u('uSize'), this.width, this.height);
    gl.uniform1i(p.u('uWrap'), this.wrap ? 1 : 0);
  }

  private uploadFood() {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.foodTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.width, this.height, gl.RED, gl.FLOAT, this.food);
    this.foodDirty = false;
  }

  setParams(p: Partial<SlimeParams>) {
    this._params = mergeParams(this._params, p);
  }

  setObstacles(src: ObstacleSource | null) {
    this.walls = src ? toMask(src, this.width, this.height) : new Uint8Array(this.width * this.height);
    const gl = this.gl;
    const bytes = this.walls.map((v) => (v ? 255 : 0));
    gl.bindTexture(gl.TEXTURE_2D, this.wallTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.width, this.height, gl.RED, gl.UNSIGNED_BYTE, bytes);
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
    const gl = this.gl;
    const src = new Float32Array(
      spawnAgents(this.agentCount, this.width, this.height, this.spawn, this.seed, this.walls, this.exclusion),
    );
    const data = new Float32Array(this.agentW * this.agentH * 4);
    for (let i = 0; i < this.agentCount; i++) {
      data[i * 4] = src[i * 4];
      data[i * 4 + 1] = src[i * 4 + 1];
      data[i * 4 + 2] = src[i * 4 + 2];
      data[i * 4 + 3] = 0; // species 0
    }
    this.ac = 0;
    this.tc = 0;
    gl.bindTexture(gl.TEXTURE_2D, this.agentTex[0]);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.agentW, this.agentH, gl.RGBA, gl.FLOAT, data);
    gl.clearColor(0, 0, 0, 0);
    for (const f of this.trailFB) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, f);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    this._frame = 0;
  }

  step(n = 1) {
    if (this.destroyed) return;
    const gl = this.gl;
    const p = this._params;
    if (this.foodDirty) this.uploadFood();
    gl.bindVertexArray(this.vao);
    gl.disable(gl.BLEND);

    for (let k = 0; k < n; k++) {
      // 0. Exclusion: count agents per cell at the start of the step.
      if (this.occFB && this.occTex) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.occFB);
        gl.viewport(0, 0, this.width, this.height);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        const d = this.pDeposit.use();
        this.bindTex(0, this.agentTex[this.ac], d, 'uAgents');
        gl.uniform1i(d.u('uAgentW'), this.agentW);
        gl.uniform2i(d.u('uSize'), this.width, this.height);
        gl.uniform1i(d.u('uAll'), 1);
        gl.uniform1f(d.u('uDeposit'), 1);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE);
        if (this.agentCount > 0) gl.drawArrays(gl.POINTS, 0, this.agentCount);
        gl.disable(gl.BLEND);
      }

      // 1. Agents: sense trail[tc], write agents[1 - ac].
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.agentFB[1 - this.ac]);
      gl.viewport(0, 0, this.agentW, this.agentH);
      const u = this.pUpdate.use();
      this.cellUniforms(u);
      this.bindTex(0, this.agentTex[this.ac], u, 'uAgents');
      this.bindTex(1, this.trailTex[this.tc], u, 'uTrail');
      this.bindTex(2, this.wallTex, u, 'uWalls');
      this.bindTex(3, this.occTex ?? this.foodTex, u, 'uOcc');
      gl.uniform1i(u.u('uExclusion'), this.occTex ? 1 : 0);
      gl.uniform1i(u.u('uAgentW'), this.agentW);
      gl.uniform1i(u.u('uCount'), this.agentCount);
      gl.uniform1ui(u.u('uFrame'), this._frame >>> 0);
      gl.uniform1ui(u.u('uSeed'), streamKey(this.seed, STREAM.move));
      gl.uniform1f(u.u('uSA'), p.SA * DEG);
      gl.uniform1f(u.u('uSD'), p.SD);
      gl.uniform1f(u.u('uRA'), p.RA * DEG);
      gl.uniform1f(u.u('uStep'), p.step);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      this.ac ^= 1;

      // 2. Deposit: points into trail[tc], additive.
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.trailFB[this.tc]);
      gl.viewport(0, 0, this.width, this.height);
      const d = this.pDeposit.use();
      this.bindTex(0, this.agentTex[this.ac], d, 'uAgents');
      gl.uniform1i(d.u('uAgentW'), this.agentW);
      gl.uniform2i(d.u('uSize'), this.width, this.height);
      gl.uniform1i(d.u('uAll'), 0);
      gl.uniform1f(d.u('uDeposit'), p.deposit);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      if (this.agentCount > 0) gl.drawArrays(gl.POINTS, 0, this.agentCount);
      gl.disable(gl.BLEND);

      // 3. Diffuse + decay + food: trail[tc] -> trail[1 - tc].
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.trailFB[1 - this.tc]);
      const f = this.pDiffuse.use();
      this.cellUniforms(f);
      this.bindTex(0, this.trailTex[this.tc], f, 'uTrail');
      this.bindTex(2, this.wallTex, f, 'uWalls');
      this.bindTex(3, this.foodTex, f, 'uFood');
      gl.uniform1f(f.u('uKeep'), 1 - p.decay);
      gl.uniform1f(f.u('uDiffuse'), p.diffuse);
      gl.uniform1f(f.u('uMax'), MAX_TRAIL);
      gl.uniform1i(f.u('uRadius'), Math.max(0, Math.floor(p.diffuseWindow / 2)));
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      this.tc ^= 1;
      this._frame++;
    }
  }

  render() {
    if (this.destroyed) return;
    const gl = this.gl;
    if (this.foodDirty) this.uploadFood();
    gl.bindVertexArray(this.vao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    const r = this.pRender.use();
    gl.uniform2i(r.u('uSize'), this.width, this.height);
    gl.uniform2f(r.u('uCanvas'), this.canvas.width, this.canvas.height);
    gl.uniform1f(r.u('uGain'), this._params.gain);
    this.bindTex(0, this.trailTex[this.tc], r, 'uTrail');
    this.bindTex(2, this.wallTex, r, 'uWalls');
    this.bindTex(3, this.foodTex, r, 'uFood');
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private readRect(x: number, y: number, w: number, h: number): Float32Array {
    const gl = this.gl;
    const buf = new Float32Array(w * h * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.trailFB[this.tc]);
    gl.readPixels(x, y, w, h, gl.RGBA, gl.FLOAT, buf);
    const out = new Float32Array(w * h);
    for (let i = 0; i < out.length; i++) out[i] = buf[i * 4];
    return out;
  }

  async readMass(region?: Region): Promise<MassReading> {
    const r = clampRegion(region, this.width, this.height);
    const rows = new Float32Array(r.h);
    if (r.w === 0 || r.h === 0 || this.destroyed) return { rows, total: 0 };
    // Texture row y is trail row y (gl_FragCoord.y), so no flip is needed.
    const px = this.readRect(r.x, r.y, r.w, r.h);
    let total = 0;
    for (let y = 0; y < r.h; y++) {
      let s = 0;
      for (let x = 0; x < r.w; x++) s += px[y * r.w + x];
      rows[y] = s;
      total += s;
    }
    return { rows, total };
  }

  async readTrail(): Promise<Float32Array> {
    return this.readRect(0, 0, this.width, this.height);
  }

  readPopulation() {
    return Promise.resolve(this.agentCount);
  }

  setPopulation() {}

  destroy() {
    if (this.destroyed) return;
    this.destroyed = true;
    const gl = this.gl;
    for (const t of [...this.agentTex, ...this.trailTex, this.wallTex, this.foodTex, this.occTex]) gl.deleteTexture(t);
    for (const f of [...this.agentFB, ...this.trailFB, this.occFB]) gl.deleteFramebuffer(f);
    for (const p of [this.pUpdate, this.pDeposit, this.pDiffuse, this.pRender]) gl.deleteProgram(p.prog);
    gl.deleteVertexArray(this.vao);
  }
}
