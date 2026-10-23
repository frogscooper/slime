/**
 * PCG hash (Jarzynski & Olano 2020). The WGSL and GLSL shaders use the same function,
 * so every backend makes the same random choice for a given (agent, frame, seed).
 */
export function pcg(v: number): number {
  const s = (Math.imul(v >>> 0, 747796405) + 2891336453) >>> 0;
  const w = Math.imul(((s >>> ((s >>> 28) + 4)) ^ s) >>> 0, 277803737) >>> 0;
  return ((w >>> 22) ^ w) >>> 0;
}

/** Uniform float in [0, 1) from the top 24 bits of a hash. */
export function rand01(h: number): number {
  return (h >>> 8) / 16777216;
}

export const PCG_WGSL = /* wgsl */ `
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rand01(h: u32) -> f32 { return f32(h >> 8u) / 16777216.0; }
`;

export const PCG_GLSL = /* glsl */ `
uint pcg(uint v) {
  uint s = v * 747796405u + 2891336453u;
  uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
float rand01(uint h) { return float(h >> 8u) / 16777216.0; }
`;
