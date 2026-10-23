import { hash3, pcg, rand01, STREAM, streamKey } from './rng';
import { DEAD, TAU, type Spawn } from './types';

/** Bytes per agent: {pos: vec2<f32>, angle: f32, species: u32}. */
export const AGENT_BYTES = 16;

/**
 * Initial agent state, generated on the CPU for every backend so all of them start identically.
 * Layout matches the WebGPU storage buffer.
 */
export function spawnAgents(
  n: number,
  w: number,
  h: number,
  mode: Spawn,
  seed: number,
  walls?: Uint8Array,
  exclusive = false,
): ArrayBuffer {
  const buf = new ArrayBuffer(n * AGENT_BYTES);
  const f = new Float32Array(buf);
  const u = new Uint32Array(buf);
  const cx = w / 2;
  const cy = h / 2;
  const R = Math.min(w, h) * 0.3;
  const key = streamKey(seed, STREAM.spawn);
  const taken = exclusive ? new Uint8Array(w * h) : null;

  for (let i = 0; i < n; i++) {
    let hsh = hash3(i, 0, key);
    let x = 0;
    let y = 0;
    let a = 0;
    for (let tries = 0; tries < 32; tries++) {
      const r1 = rand01((hsh = pcg(hsh)));
      const r2 = rand01((hsh = pcg(hsh)));
      const r3 = rand01((hsh = pcg(hsh)));
      if (mode === 'disc') {
        const rr = R * Math.sqrt(r1);
        const th = r2 * TAU;
        x = cx + rr * Math.cos(th);
        y = cy + rr * Math.sin(th);
        a = r3 * TAU; // inward-facing discs collapse into a single blob at high density
      } else if (mode === 'center') {
        x = cx + (r1 - 0.5) * 2;
        y = cy + (r2 - 0.5) * 2;
        a = r3 * TAU;
      } else {
        x = r1 * w;
        y = r2 * h;
        a = r3 * TAU;
      }
      x = Math.min(Math.max(x, 0), w - 1e-3);
      y = Math.min(Math.max(y, 0), h - 1e-3);
      const c = Math.floor(y) * w + Math.floor(x);
      if ((!walls || walls[c] === 0) && (!taken || !taken[c])) break;
    }
    if (taken) taken[Math.floor(y) * w + Math.floor(x)] = 1;
    f[i * 4] = x;
    f[i * 4 + 1] = y;
    f[i * 4 + 2] = a % TAU;
    u[i * 4 + 3] = 0;
  }
  return buf;
}

/** Copy `n` spawned agents into a buffer of `capacity` slots; the extra slots are marked dead. */
export function padAgents(agents: ArrayBuffer, n: number, capacity: number): ArrayBuffer {
  if (capacity === n) return agents;
  const out = new ArrayBuffer(capacity * AGENT_BYTES);
  new Uint8Array(out).set(new Uint8Array(agents));
  const u = new Uint32Array(out);
  for (let i = n; i < capacity; i++) u[i * 4 + 3] = DEAD;
  return out;
}

/**
 * Free-slot stack for adaptive population: slots n..capacity-1, ordered so that popping from the
 * top hands out the lowest slot first.
 */
export function initialFreeList(n: number, capacity: number): Uint32Array {
  const free = new Uint32Array(capacity);
  for (let k = 0; k < capacity - n; k++) free[k] = capacity - 1 - k;
  return free;
}

/** Live agents per cell, used to seed the occupancy map. Cells may hold >1 if space ran out. */
export function occupancyCounts(agents: ArrayBuffer, n: number, w: number, h: number): Uint32Array {
  const f = new Float32Array(agents);
  const u = new Uint32Array(agents);
  const occ = new Uint32Array(w * h);
  for (let i = 0; i < n; i++) {
    if (u[i * 4 + 3] & DEAD) continue;
    const x = Math.min(w - 1, Math.max(0, Math.floor(f[i * 4])));
    const y = Math.min(h - 1, Math.max(0, Math.floor(f[i * 4 + 1])));
    occ[y * w + x]++;
  }
  return occ;
}
