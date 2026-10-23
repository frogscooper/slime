/**
 * Headless batch runner. Expands a JSON config into jobs (sweep x seeds), runs them on the
 * deterministic CPU engine across worker threads, and writes:
 *   runs/<name>/manifest.json   config, git commit + dirty flag, versions, machine, timings
 *   runs/<name>/results.jsonl   one line per job: point, seed, statistics per snapshot
 *   runs/<name>/results.csv     the same, flattened to one row per job and snapshot
 *   runs/<name>/trails/*.bin    final trail maps (Float32, row-major), when saveTrail is set
 *
 * Usage: npm run batch -- <config.json> [--workers N] [--out DIR] [--fresh]
 * An interrupted batch resumes where it stopped, unless the config changed (then use --fresh).
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { availableParallelism, cpus, platform, release } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';
import { expandJobs, type BatchConfig, type Job, type RunResult } from '../src/batch/run';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');

// Worker threads don't inherit tsx's TypeScript loader, so each worker registers it first.
const tsxApi = import.meta.resolve('tsx/esm/api');
const workerUrl = new URL('./batch-worker.ts', import.meta.url).href;
const workerBootstrap = `import(${JSON.stringify(tsxApi)}).then((t) => { t.register(); return import(${JSON.stringify(workerUrl)}); });`;

function parseArgs(argv: string[]) {
  const out: { config?: string; workers?: number; dir?: string; fresh: boolean } = { fresh: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--workers') out.workers = Number(argv[++i]);
    else if (a === '--out') out.dir = argv[++i];
    else if (a === '--fresh') out.fresh = true;
    else if (!a.startsWith('--')) out.config = a;
    else throw new Error(`unknown option ${a}`);
  }
  if (!out.config) throw new Error('usage: npm run batch -- <config.json> [--workers N] [--out DIR] [--fresh]');
  return out;
}

function git(args: string[]): string | null {
  try {
    return execFileSync('git', args, { cwd: root, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
  } catch {
    return null;
  }
}

function metadata(cfg: BatchConfig, configHash: string) {
  const pkg = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8'));
  const status = git(['status', '--porcelain']);
  return {
    name: cfg.name,
    configHash,
    config: cfg,
    engine: { package: pkg.name, version: pkg.version, backend: 'cpu' },
    git: { commit: git(['rev-parse', 'HEAD']), dirty: status === null ? null : status.length > 0 },
    node: process.version,
    machine: { platform: platform(), release: release(), cpu: cpus()[0]?.model, cores: availableParallelism() },
    startedAt: new Date().toISOString(),
  };
}

const fmt = (v: unknown) => (typeof v === 'number' ? (Number.isFinite(v) ? String(v) : 'Inf') : String(v ?? ''));

function writeCsv(file: string, lines: RunResult[]) {
  const pointKeys = [...new Set(lines.flatMap((r) => Object.keys(r.point)))].sort();
  const statKeys = Object.keys(lines[0]?.snapshots[0]?.stats ?? {});
  const spreadKeys = Object.keys(lines.find((r) => r.snapshots[0]?.spread)?.snapshots[0]?.spread ?? {});
  const header = ['id', 'seed', ...pointKeys, 'step', 'population', 'mass', 'elapsedMs', ...statKeys, ...spreadKeys.map((k) => `spread_${k}`)];
  const rows = [header.join(',')];
  for (const r of lines) {
    for (const s of r.snapshots) {
      rows.push(
        [
          r.id,
          r.seed,
          ...pointKeys.map((k) => r.point[k]),
          s.step,
          s.population,
          s.mass,
          Math.round(r.elapsedMs),
          ...statKeys.map((k) => (s.stats as unknown as Record<string, number>)[k]),
          ...spreadKeys.map((k) => s.spread?.[k as keyof typeof s.spread]),
        ]
          .map(fmt)
          .join(','),
      );
    }
  }
  writeFileSync(file, rows.join('\n') + '\n');
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const cfgText = readFileSync(args.config!, 'utf8');
  const cfg = JSON.parse(cfgText) as BatchConfig;
  const configHash = createHash('sha256').update(JSON.stringify(cfg)).digest('hex').slice(0, 16);
  const outDir = resolve(args.dir ?? join(root, 'runs', cfg.name));
  const manifestFile = join(outDir, 'manifest.json');
  const resultsFile = join(outDir, 'results.jsonl');

  if (args.fresh && existsSync(outDir)) rmSync(outDir, { recursive: true });
  mkdirSync(outDir, { recursive: true });
  if (cfg.saveTrail) mkdirSync(join(outDir, 'trails'), { recursive: true });

  const done = new Map<string, RunResult>();
  if (existsSync(manifestFile)) {
    const prev = JSON.parse(readFileSync(manifestFile, 'utf8'));
    if (prev.configHash !== configHash) {
      throw new Error(`${outDir} holds results for a different config. Rerun with --fresh or use --out.`);
    }
    if (existsSync(resultsFile)) {
      for (const line of readFileSync(resultsFile, 'utf8').split('\n')) {
        if (!line.trim()) continue;
        const r = JSON.parse(line) as RunResult;
        done.set(r.id, r);
      }
    }
  }

  const meta = metadata(cfg, configHash);
  if (meta.git.dirty) console.warn('warning: uncommitted changes; results will not be reproducible from the commit alone');
  writeFileSync(manifestFile, JSON.stringify({ ...meta, status: 'running' }, null, 2));

  const jobs = expandJobs(cfg).filter((j) => !done.has(j.id));
  const total = jobs.length + done.size;
  const nWorkers = Math.max(1, Math.min(jobs.length, args.workers ?? Math.max(1, availableParallelism() - 1)));
  console.log(`${cfg.name}: ${jobs.length} jobs to run (${done.size} already done), ${nWorkers} workers`);

  const t0 = performance.now();
  let finished = done.size;
  let next = 0;
  await new Promise<void>((resolveAll, reject) => {
    let live = nWorkers;
    if (jobs.length === 0) return resolveAll();
    for (let w = 0; w < nWorkers; w++) {
      const worker = new Worker(workerBootstrap, { eval: true });
      const feed = () => {
        if (next < jobs.length) worker.postMessage({ job: jobs[next++] satisfies Job, keepTrail: !!cfg.saveTrail });
        else void worker.terminate();
      };
      worker.on('message', (r: RunResult) => {
        if (r.trail) {
          writeFileSync(join(outDir, 'trails', `${r.id}.bin`), Buffer.from(r.trail.buffer, r.trail.byteOffset, r.trail.byteLength));
          delete r.trail;
        }
        appendFileSync(resultsFile, JSON.stringify(r) + '\n');
        done.set(r.id, r);
        finished++;
        const elapsed = (performance.now() - t0) / 1000;
        const ran = finished - (total - jobs.length);
        const eta = ran ? (elapsed / ran) * (total - finished) : 0;
        console.log(`[${finished}/${total}] ${r.id} ${(r.elapsedMs / 1000).toFixed(1)}s  eta ${eta.toFixed(0)}s`);
        feed();
      });
      worker.on('error', reject);
      worker.on('exit', () => {
        if (--live === 0) resolveAll();
      });
      feed();
    }
  });

  const all = expandJobs(cfg).map((j) => done.get(j.id)).filter((r): r is RunResult => !!r);
  writeCsv(join(outDir, 'results.csv'), all);
  writeFileSync(
    manifestFile,
    JSON.stringify({ ...meta, status: 'complete', jobs: all.length, finishedAt: new Date().toISOString() }, null, 2),
  );
  console.log(`done in ${((performance.now() - t0) / 1000).toFixed(1)}s -> ${outDir}`);
}

main().catch((e) => {
  console.error(e instanceof Error ? e.message : e);
  process.exit(1);
});
