import { CpuEngine } from './cpu';
import type { Backend, EngineOptions, SlimeEngine } from './types';
import { WebGl2Engine } from './webgl2';
import { getSharedDevice, WebGpuEngine } from './webgpu';

export * from './types';
export { CpuEngine } from './cpu';
export { WebGpuEngine, getSharedDevice } from './webgpu';
export { WebGl2Engine } from './webgl2';
export { makeMaze, toMask, type Maze } from './obstacles';
export { hash3, pcg, rand01, STREAM, streamKey } from './rng';

export interface CreateOptions extends EngineOptions {
  /** Backend to use, or 'auto' to try WebGPU, then WebGL2, then CPU. */
  backend?: Backend | 'auto';
}

/**
 * Create an engine on a canvas. A canvas can only ever hold one context type, so the WebGPU
 * device is acquired before touching the canvas; if WebGPU fails after that, pass a fresh canvas.
 */
export async function createEngine(canvas: HTMLCanvasElement, opts: CreateOptions): Promise<SlimeEngine> {
  const order: Backend[] = !opts.backend || opts.backend === 'auto' ? ['webgpu', 'webgl2', 'cpu'] : [opts.backend];
  let lastErr: unknown;
  for (const b of order) {
    try {
      if (b === 'webgpu') return new WebGpuEngine(await getSharedDevice(), canvas, opts);
      if (b === 'webgl2') return new WebGl2Engine(canvas, opts);
      return new CpuEngine(opts, canvas);
    } catch (e) {
      lastErr = e;
      console.warn(`slime: ${b} backend unavailable:`, e);
    }
  }
  throw lastErr;
}
