import { describe, expect, it } from 'vitest';
import { applyPoint, engineOptions, expandJobs, runJob, type BatchConfig } from '../src/batch/run';

const cfg: BatchConfig = {
  name: 't',
  base: { width: 64, height: 64, density: 0.15, steps: 120, exclusion: true, snapshots: [60] },
  sweep: { SA: [22.5, 45], gmax: [10] },
  seeds: 2,
};

describe('batch jobs', () => {
  it('expands sweep x seeds with stable ids', () => {
    const jobs = expandJobs(cfg);
    expect(jobs.map((j) => j.id)).toEqual(['p0-s1', 'p0-s2', 'p1-s1', 'p1-s2']);
    expect(expandJobs(cfg).map((j) => j.id)).toEqual(jobs.map((j) => j.id));
  });

  it('routes point keys to params, population rules or settings', () => {
    const s = applyPoint(cfg.base, { SA: 30, gmax: 12, steps: 50 });
    expect(s.params?.SA).toBe(30);
    expect(s.population).toEqual({ gmax: 12 });
    expect(s.steps).toBe(50);
    expect(engineOptions(s, 1).agents).toBe(Math.round(64 * 64 * 0.15));
  });

  it('gives identical results for the same job and records each snapshot', () => {
    const [job] = expandJobs(cfg);
    const a = runJob(job);
    const b = runJob(job);
    expect(a.snapshots.map((s) => s.step)).toEqual([60, 120]);
    expect(a.snapshots).toEqual(b.snapshots);
  });

  it('runs maze settings with walls and food', () => {
    const r = runJob({
      id: 'm', seed: 1, point: {},
      settings: { width: 64, height: 64, density: 0.1, steps: 50, maze: { cols: 4 }, food: [{ x: 8, y: 8, strength: 3, radius: 2 }] },
    });
    expect(r.snapshots[0].mass).toBeGreaterThan(0);
  });
});
