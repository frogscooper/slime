import { describe, expect, it } from 'vitest';
import { networkStats, thresholdSensitivity } from '../src/analysis';
import { CpuEngine } from '../src/engine/cpu';
import { JONES_2011 } from '../src/engine/types';

/** 3 horizontal and 3 vertical crisp lines, crossing well inside a 120 x 120 map. */
function grid(): Float32Array {
  const W = 120;
  const t = new Float32Array(W * W);
  for (const c of [40, 60, 80]) {
    for (let k = 20; k < 100; k++) {
      for (let d = -1; d <= 1; d++) {
        t[(c + d) * W + k] = 10;
        t[k * W + c + d] = 10;
      }
    }
  }
  return t;
}

describe('networkStats', () => {
  it('counts the junctions, ends, edges and holes of a 3 x 3 grid', () => {
    const { stats } = networkStats(grid(), 120, 120, { minSpur: 3 });
    expect(stats.junctions).toBe(9);
    expect(stats.ends).toBe(12);
    expect(stats.edges).toBe(24);
    expect(stats.cycles).toBe(4);
    expect(stats.components).toBe(1);
    expect(stats.meshSize).toBeCloseTo(Math.sqrt((120 * 120) / 4), 6);
    expect(stats.tubeWidth).toBeGreaterThan(2);
    expect(stats.tubeWidth).toBeLessThan(4);
  });

  it('excludes walls from the free area', () => {
    const walls = new Uint8Array(120 * 120);
    walls.fill(1, 0, 120 * 10); // top 10 rows
    const a = networkStats(grid(), 120, 120, { minSpur: 3 }).stats;
    const b = networkStats(grid(), 120, 120, { minSpur: 3, walls }).stats;
    expect(b.junctionDensity / a.junctionDensity).toBeCloseTo(120 / 110, 6);
  });

  it('is insensitive to the threshold on a crisp image', () => {
    const s = thresholdSensitivity(grid(), 120, 120, { minSpur: 3, threshold: 5 });
    for (const k of ['junctions', 'cycles', 'edges', 'coverage'] as const) expect(s.spread[k]).toBe(0);
  });

  it('reports threshold sensitivity on simulation output', () => {
    const W = 160;
    const e = new CpuEngine({
      width: W, height: W, seed: 4, spawn: 'random',
      ...JONES_2011, agents: Math.round(W * W * JONES_2011.density),
    });
    e.step(600);
    const s = thresholdSensitivity(e.readTrailSync(), W, W);
    expect(s.runs).toHaveLength(3);
    expect(s.runs[1].cycles).toBeGreaterThan(5);
    // Graph topology should be fairly stable; coverage necessarily moves with the threshold.
    expect(s.spread.junctionDensity).toBeLessThan(0.5);
    expect(s.spread.coverage).toBeGreaterThan(0);
  });
});
