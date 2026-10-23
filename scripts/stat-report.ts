/**
 * Rank network statistics as fitting targets, from a batch's results.jsonl.
 *
 * For each statistic (at the final snapshot):
 *   threshold  mean relative spread across sensitivity thresholds (needs stats.sensitivity)
 *   seedCV     within-point coefficient of variation across seeds (noise)
 *   paramCV    between-point coefficient of variation of the per-point means (signal)
 *   snr        paramCV / seedCV: how well the statistic separates parameter settings
 *
 * Good targets have low threshold spread, low seedCV and high snr.
 * Usage: npm run stat-report -- runs/<name>/results.jsonl
 */
import { readFileSync } from 'node:fs';
import type { RunResult } from '../src/batch/run';

const file = process.argv[2];
if (!file) {
  console.error('usage: npm run stat-report -- runs/<name>/results.jsonl');
  process.exit(1);
}
const results = readFileSync(file, 'utf8')
  .split('\n')
  .filter((l) => l.trim())
  .map((l) => JSON.parse(l) as RunResult);

const mean = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length;
const sd = (v: number[]) => {
  const m = mean(v);
  return Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / Math.max(1, v.length - 1));
};

const byPoint = new Map<string, RunResult[]>();
for (const r of results) {
  const key = JSON.stringify(r.point);
  byPoint.set(key, [...(byPoint.get(key) ?? []), r]);
}

const last = (r: RunResult) => r.snapshots[r.snapshots.length - 1];
const names = Object.keys(last(results[0]).stats);
const rows = names.map((name) => {
  const val = (r: RunResult) => (last(r).stats as unknown as Record<string, number | null>)[name];
  const finite = results.every((r) => Number.isFinite(val(r) as number));
  const spreads = results.map((r) => last(r).spread?.[name as keyof NonNullable<ReturnType<typeof last>['spread']>]).filter((x): x is number => x != null && Number.isFinite(x));
  const pointMeans: number[] = [];
  const seedCVs: number[] = [];
  if (finite) {
    for (const runs of byPoint.values()) {
      const v = runs.map((r) => val(r) as number);
      const m = mean(v);
      pointMeans.push(m);
      if (v.length > 1 && m !== 0) seedCVs.push(sd(v) / Math.abs(m));
    }
  }
  const seedCV = seedCVs.length ? mean(seedCVs) : NaN;
  const pm = pointMeans.length ? mean(pointMeans) : NaN;
  const paramCV = pointMeans.length > 1 && pm !== 0 ? sd(pointMeans) / Math.abs(pm) : NaN;
  return {
    name,
    threshold: spreads.length ? mean(spreads) : NaN,
    seedCV,
    paramCV,
    snr: paramCV / seedCV,
    finite,
  };
});

rows.sort((a, b) => (Number.isFinite(b.snr) ? b.snr : -1) - (Number.isFinite(a.snr) ? a.snr : -1));
const f = (x: number) => (Number.isFinite(x) ? x.toFixed(3) : '  -  ');
console.log(`${results.length} runs, ${byPoint.size} parameter points\n`);
console.log('statistic           threshold  seedCV  paramCV    snr');
for (const r of rows) {
  const note = !r.finite ? '  (infinite in some runs)' : '';
  console.log(`${r.name.padEnd(18)}  ${f(r.threshold).padStart(8)}  ${f(r.seedCV).padStart(6)}  ${f(r.paramCV).padStart(7)}  ${f(r.snr).padStart(6)}${note}`);
}
