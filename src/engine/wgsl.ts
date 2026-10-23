import { rampShader } from './ramp';
import { PCG_WGSL } from './rng';
import { DEAD, FIXED_SCALE, MOVED } from './types';

/** 80-byte uniform block shared by every pass. Keep in sync with WebGpuEngine.writeParams. */
const PARAMS = /* wgsl */ `
struct Params {
  width: u32, height: u32, agentCount: u32, frame: u32,
  sa: f32, sd: f32, ra: f32, stepLen: f32,
  deposit: u32, keep: f32, diffuse: f32, wrap: u32,
  seed: u32, gain: f32, maxTrail: u32, flags: u32,
  diffuseR: u32, _p0: u32, _p1: u32, _p2: u32,
};
// flags: bit 0 = exclusion, bit 1 = keep occupancy counts (exclusion or adaptive population).
const DEAD: u32 = ${DEAD}u;
const MOVED: u32 = ${MOVED}u;
const SCALE: f32 = ${FIXED_SCALE}.0;
const TAU: f32 = 6.283185307179586;
`;

export const AGENT_WGSL = /* wgsl */ `
${PARAMS}
${PCG_WGSL}
struct Agent { pos: vec2<f32>, angle: f32, species: u32 };

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> agents: array<Agent>;
// Agents sense the trail as it was at the start of the step and deposit into a separate,
// per-step buffer that the diffuse pass adds in. That matches the CPU (and Jones's scheduler):
// no agent sees a deposit from the same step, and integer atomic adds don't depend on order.
@group(0) @binding(2) var<storage, read> trail: array<u32>;
@group(0) @binding(3) var<storage, read> walls: array<u32>;
@group(0) @binding(4) var<storage, read_write> occ: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> dep: array<atomic<u32>>;

fn wrapPos(p: vec2<f32>) -> vec2<f32> {
  let size = vec2<f32>(f32(P.width), f32(P.height));
  return p - size * floor(p / size);
}

fn cellOf(p: vec2<f32>) -> i32 {
  var q = p;
  if (P.wrap != 0u) {
    q = wrapPos(q);
  } else if (q.x < 0.0 || q.y < 0.0 || q.x >= f32(P.width) || q.y >= f32(P.height)) {
    return -1;
  }
  let ix = min(u32(q.x), P.width - 1u);
  let iy = min(u32(q.y), P.height - 1u);
  return i32(iy * P.width + ix);
}

fn sense(p: vec2<f32>, a: f32) -> u32 {
  let c = cellOf(p + P.sd * vec2<f32>(cos(a), sin(a)));
  if (c < 0 || walls[c] != 0u) { return 0u; }
  return trail[c];
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.agentCount) { return; }
  var a = agents[i];
  if ((a.species & DEAD) != 0u) { return; }
  // P.seed holds the movement stream key (streamKey(seed, STREAM.move)), computed on the host.
  var h = hash3(i, P.frame, P.seed);

  // Sense and turn.
  let f = sense(a.pos, a.angle);
  let l = sense(a.pos, a.angle + P.sa);
  let r = sense(a.pos, a.angle - P.sa);
  var ang = a.angle;
  if (f > l && f > r) {
  } else if (f < l && f < r) {
    if (rand01(h) < 0.5) { ang += P.ra; } else { ang -= P.ra; }
  } else if (l > r) {
    ang += P.ra;
  } else if (r > l) {
    ang -= P.ra;
  }

  // Move, bounce off walls with a random heading, deposit.
  h = pcg(h);
  // Wrap first and take the cell from the stored value: wrapPos can round up to exactly W, which
  // cellOf maps to cell 0, and occupancy has to agree with every later cellOf(a.pos).
  var np = a.pos + P.stepLen * vec2<f32>(cos(ang), sin(ang));
  if (P.wrap != 0u) { np = wrapPos(np); }
  let here = cellOf(a.pos);
  let c = cellOf(np);
  let inWall = here >= 0 && walls[here] != 0u;
  var moved = false;
  if (c >= 0 && (walls[c] == 0u || inWall)) {
    moved = true;
    if (c != here && here >= 0) {
      if ((P.flags & 1u) != 0u) {
        // Exclusion: claim the target cell; first agent to get there wins.
        moved = atomicCompareExchangeWeak(&occ[c], 0u, 1u).exchanged;
        if (moved) { atomicSub(&occ[here], 1u); }
      } else if ((P.flags & 2u) != 0u) {
        atomicAdd(&occ[c], 1u);
        atomicSub(&occ[here], 1u);
      }
    }
  }
  if (moved) {
    a.pos = np;
    a.species = a.species | MOVED;
    atomicAdd(&dep[c], P.deposit);
  } else {
    a.species = a.species & ~MOVED;
    ang = rand01(h) * TAU;
  }
  a.angle = ang - TAU * floor(ang / TAU);
  agents[i] = a;
}
`;

export const DIFFUSE_WGSL = /* wgsl */ `
${PARAMS}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<storage, read> walls: array<u32>;
@group(0) @binding(4) var<storage, read> food: array<f32>;
@group(0) @binding(5) var<storage, read> dep: array<u32>;

// Trail plus this step's deposits: the value the CPU has after applying deposits.
fn value(j: u32) -> f32 { return f32(src[j] + dep[j]); }

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= P.width || gid.y >= P.height) { return; }
  let idx = gid.y * P.width + gid.x;
  if (walls[idx] != 0u) { dst[idx] = 0u; return; }
  let W = i32(P.width);
  let H = i32(P.height);
  let r = i32(P.diffuseR);
  var sum = 0.0;
  var n = 0.0;
  for (var dy = -r; dy <= r; dy++) {
    for (var dx = -r; dx <= r; dx++) {
      var x = i32(gid.x) + dx;
      var y = i32(gid.y) + dy;
      if (P.wrap != 0u) {
        x = ((x % W) + W) % W;
        y = ((y % H) + H) % H;
      } else if (x < 0 || y < 0 || x >= W || y >= H) {
        n += 1.0; // absorbing edge: off-map cells count as zero
        continue;
      }
      let j = u32(y) * P.width + u32(x);
      if (walls[j] != 0u) { continue; }
      sum += value(j);
      n += 1.0;
    }
  }
  let c = value(idx);
  let v = mix(c, sum / n, P.diffuse) * P.keep + food[idx] * SCALE;
  dst[idx] = u32(clamp(v, 0.0, f32(P.maxTrail)) + 0.5);
}
`;

export const MASS_WGSL = /* wgsl */ `
${PARAMS}
struct Region { x: u32, y: u32, w: u32, h: u32, width: u32 };
@group(0) @binding(0) var<uniform> R: Region;
@group(0) @binding(1) var<storage, read> trail: array<u32>;
@group(0) @binding(2) var<storage, read_write> rows: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= R.h) { return; }
  let base = (R.y + gid.x) * R.width + R.x;
  var s = 0.0;
  for (var x = 0u; x < R.w; x++) { s += f32(trail[base + x]); }
  rows[gid.x] = s / SCALE;
}
`;

export const RENDER_WGSL = /* wgsl */ `
${PARAMS}
${rampShader('wgsl')}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> trail: array<u32>;
@group(0) @binding(2) var<storage, read> walls: array<u32>;
@group(0) @binding(3) var<storage, read> food: array<f32>;

struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
  var o: VOut;
  o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2<f32>(p.x, 1.0 - p.y);
  return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
  let ix = min(u32(max(i.uv.x, 0.0) * f32(P.width)), P.width - 1u);
  let iy = min(u32(max(i.uv.y, 0.0) * f32(P.height)), P.height - 1u);
  let idx = iy * P.width + ix;
  if (walls[idx] != 0u) { return vec4<f32>(WALL_RGB, 1.0); }
  let v = f32(trail[idx]) / SCALE;
  var col = ramp(1.0 - exp(-v * P.gain));
  if (food[idx] > 0.0) { col = mix(col, FOOD_RGB, 0.7); }
  return vec4<f32>(col, 1.0);
}
`;

/**
 * Adaptive population (birth and death). Entry points run in this order on the steps the rules
 * say: deathMark, deathApply, birthMark, birthClaim, commit, finalize. The mark passes snapshot
 * every agent's window count before anything changes, matching the CPU's synchronous rule.
 * Deaths push their slot onto a free-slot stack. Births claim an empty neighbouring cell and
 * queue a child; commit moves queued children into free slots (popping from the top of the stack)
 * and releases the cells of children that found no slot; finalize (one thread) shrinks the stack
 * and clears the queue.
 */
export const POPULATION_WGSL = /* wgsl */ `
${PCG_WGSL}
const DEAD: u32 = ${DEAD}u;
const MOVED: u32 = ${MOVED}u;
const TAU: f32 = 6.283185307179586;

struct Pop {
  width: u32, height: u32, wrap: u32, capacity: u32,
  frame: u32, seed: u32, gr: u32, gmin: i32,
  gmax: i32, sr: u32, smin: i32, smax: i32,
};
struct Agent { pos: vec2<f32>, angle: f32, species: u32 };
struct Counters { freeCount: atomic<i32>, queueCount: atomic<u32>, _a: u32, _b: u32 };
struct Child { pos: vec2<f32>, angle: f32, cell: u32 };

@group(0) @binding(0) var<uniform> Q: Pop;
@group(0) @binding(1) var<storage, read_write> agents: array<Agent>;
@group(0) @binding(2) var<storage, read_write> occ: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> walls: array<u32>;
@group(0) @binding(4) var<storage, read_write> C: Counters;
@group(0) @binding(5) var<storage, read_write> freeList: array<u32>;
@group(0) @binding(6) var<storage, read_write> queue: array<Child>;
@group(0) @binding(7) var<storage, read_write> mark: array<u32>;

fn cellOf(p: vec2<f32>) -> i32 {
  let size = vec2<f32>(f32(Q.width), f32(Q.height));
  var q = p;
  if (Q.wrap != 0u) {
    q = q - size * floor(q / size);
  } else if (q.x < 0.0 || q.y < 0.0 || q.x >= size.x || q.y >= size.y) {
    return -1;
  }
  return i32(min(u32(q.y), Q.height - 1u) * Q.width + min(u32(q.x), Q.width - 1u));
}

/** Cell at offset d from c, or -1 when off-map (non-wrapping). */
fn offsetCell(c: i32, d: vec2<i32>) -> i32 {
  let W = i32(Q.width);
  let H = i32(Q.height);
  var x = c % W + d.x;
  var y = c / W + d.y;
  if (Q.wrap != 0u) {
    x = (x + W) % W;
    y = (y + H) % H;
  } else if (x < 0 || y < 0 || x >= W || y >= H) {
    return -1;
  }
  return y * W + x;
}

fn windowCount(c: i32, r: u32) -> i32 {
  let ri = i32(r);
  var n = 0;
  for (var dy = -ri; dy <= ri; dy++) {
    for (var dx = -ri; dx <= ri; dx++) {
      let j = offsetCell(c, vec2<i32>(dx, dy));
      if (j >= 0) { n += i32(atomicLoad(&occ[j])); }
    }
  }
  return n;
}

// 1 if agent i is alive and its window count is inside [lo, hi] (or outside it, when inside is false).
fn markWindow(i: u32, r: u32, lo: i32, hi: i32, inside: bool) -> u32 {
  let a = agents[i];
  if ((a.species & DEAD) != 0u) { return 0u; }
  let c = cellOf(a.pos);
  if (c < 0) { return 0u; }
  let n = windowCount(c, r);
  return select(0u, 1u, (n >= lo && n <= hi) == inside);
}

@compute @workgroup_size(256)
fn deathMark(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < Q.capacity) { mark[gid.x] = markWindow(gid.x, Q.sr, Q.smin, Q.smax, false); }
}

@compute @workgroup_size(256)
fn deathApply(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= Q.capacity) { return; }
  if (mark[i] == 0u) { return; }
  var a = agents[i];
  a.species = a.species | DEAD;
  agents[i] = a;
  atomicSub(&occ[cellOf(a.pos)], 1u);
  freeList[u32(atomicAdd(&C.freeCount, 1))] = i;
}

@compute @workgroup_size(256)
fn birthMark(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= Q.capacity) { return; }
  // Only agents that moved forward successfully on this step may divide.
  if ((agents[gid.x].species & MOVED) == 0u) { mark[gid.x] = 0u; return; }
  mark[gid.x] = markWindow(gid.x, Q.gr, Q.gmin, Q.gmax, true);
}

@compute @workgroup_size(256)
fn birthClaim(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= Q.capacity) { return; }
  if (mark[i] == 0u) { return; }
  let c = cellOf(agents[i].pos);
  var dirs = array<vec2<i32>, 8>(
    vec2<i32>(1, 0), vec2<i32>(1, 1), vec2<i32>(0, 1), vec2<i32>(-1, 1),
    vec2<i32>(-1, 0), vec2<i32>(-1, -1), vec2<i32>(0, -1), vec2<i32>(1, -1));
  // Q.seed holds the birth stream key (streamKey(seed, STREAM.birth)), computed on the host.
  var h = hash3(i, Q.frame, Q.seed);
  let start = h % 8u;
  for (var k = 0u; k < 8u; k++) {
    let nc = offsetCell(c, dirs[(start + k) % 8u]);
    if (nc < 0 || walls[nc] != 0u) { continue; }
    if (atomicCompareExchangeWeak(&occ[nc], 0u, 1u).exchanged) {
      h = pcg(h);
      let q = atomicAdd(&C.queueCount, 1u);
      if (q < Q.capacity) {
        let W = i32(Q.width);
        queue[q] = Child(vec2<f32>(f32(nc % W) + 0.5, f32(nc / W) + 0.5), rand01(h) * TAU, u32(nc));
      } else {
        atomicSub(&occ[nc], 1u);
      }
      return;
    }
  }
}

@compute @workgroup_size(256)
fn commit(@builtin(global_invocation_id) gid: vec3<u32>) {
  let q = gid.x;
  let qc = min(atomicLoad(&C.queueCount), Q.capacity);
  if (q >= qc) { return; }
  let fc = atomicLoad(&C.freeCount);
  let ch = queue[q];
  if (i32(q) < fc) {
    agents[freeList[u32(fc) - 1u - q]] = Agent(ch.pos, ch.angle, 0u);
  } else {
    atomicSub(&occ[ch.cell], 1u);
  }
}

@compute @workgroup_size(1)
fn finalize() {
  let qc = i32(min(atomicLoad(&C.queueCount), Q.capacity));
  let fc = atomicLoad(&C.freeCount);
  atomicStore(&C.freeCount, fc - min(qc, max(fc, 0)));
  atomicStore(&C.queueCount, 0u);
}
`;
