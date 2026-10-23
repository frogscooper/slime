/**
 * Hashes from Jarzynski & Olano, "Hash Functions for GPU Rendering" (JCGT 2020). The WGSL and
 * GLSL shaders use the same functions, so every backend makes the same random choice for a given
 * (agent, frame, stream key).
 */

/** PCG hash of one u32. Used to chain further draws from a hash: h = pcg(h). */
export function pcg(v: number): number {
  const s = (Math.imul(v >>> 0, 747796405) + 2891336453) >>> 0;
  const w = Math.imul(((s >>> ((s >>> 28) + 4)) ^ s) >>> 0, 277803737) >>> 0;
  return ((w >>> 22) ^ w) >>> 0;
}

/**
 * Hash of three u32 inputs (pcg3d, x component, finished with pcg). The inputs are mixed
 * non-linearly, so unlike `pcg(a ^ b)` there is no simple pattern of input pairs that collide:
 * (seed 1, frame 2) and (seed 2, frame 1) give unrelated values.
 */
export function hash3(a: number, b: number, c: number): number {
  let x = (Math.imul(a >>> 0, 1664525) + 1013904223) >>> 0;
  let y = (Math.imul(b >>> 0, 1664525) + 1013904223) >>> 0;
  let z = (Math.imul(c >>> 0, 1664525) + 1013904223) >>> 0;
  x = (x + Math.imul(y, z)) >>> 0;
  y = (y + Math.imul(z, x)) >>> 0;
  z = (z + Math.imul(x, y)) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  y = (y ^ (y >>> 16)) >>> 0;
  z = (z ^ (z >>> 16)) >>> 0;
  return pcg((x + Math.imul(y, z)) >>> 0);
}

/** Uniform float in [0, 1) from the top 24 bits of a hash. */
export function rand01(h: number): number {
  return (h >>> 8) / 16777216;
}

/**
 * Independent random streams. Each gets its own key derived from the run seed, so e.g. births
 * never reuse the numbers that drive movement. Pass the key as the third hash3 input.
 */
export const STREAM = {
  move: 0x2545f491,
  birth: 0x6d2b79f5,
  spawn: 0x9e3779b9,
  tero: 0x85ebca6b,
  order: 0xc2b2ae35,
} as const;

export function streamKey(seed: number, stream: number): number {
  return pcg((seed ^ stream) >>> 0);
}

export const PCG_WGSL = /* wgsl */ `
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn hash3(a: u32, b: u32, c: u32) -> u32 {
  var v = vec3<u32>(a, b, c) * 1664525u + 1013904223u;
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v = v ^ (v >> vec3<u32>(16u));
  return pcg(v.x + v.y * v.z);
}
fn rand01(h: u32) -> f32 { return f32(h >> 8u) / 16777216.0; }
`;

export const PCG_GLSL = /* glsl */ `
uint pcg(uint v) {
  uint s = v * 747796405u + 2891336453u;
  uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
uint hash3(uint a, uint b, uint c) {
  uvec3 v = uvec3(a, b, c) * 1664525u + 1013904223u;
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v ^= v >> 16u;
  return pcg(v.x + v.y * v.z);
}
float rand01(uint h) { return float(h >> 8u) / 16777216.0; }
`;
