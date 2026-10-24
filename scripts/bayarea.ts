/**
 * The Bay Area transit experiment, end to end: score the real rail network, grow slime networks
 * with Jones's agent model (several seeds) and Tero's flow model (several seeds), and write
 * data/bayarea/results.json for the page plus preview maps in runs/bayarea/.
 * Usage: npm run bayarea   (prepare the data first: python/bayarea/fetch.py, then prepare.py)
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { loadBayArea, type PreparedFile } from '../src/bayarea/data';
import { AGENT_DEFAULTS, agentModel, TERO_DEFAULTS, teroModel, type AgentModelOptions, type TeroModelOptions } from '../src/bayarea/models';
import { scoreNetwork, type NetworkScore } from '../src/bayarea/score';
import { packMask } from '../src/bayarea/pack';

export const AGENT_SETTINGS: AgentModelOptions = { density: 0.06, steps: 4000, params: { SA: 45, RA: 45 } };
export const TERO_SETTINGS: TeroModelOptions = { I0: 16, steps: 600 };
const AGENT_SEEDS = [1, 2, 3, 4, 5];
const TERO_SEEDS = [1, 2, 3];

const b = loadBayArea(JSON.parse(readFileSync('data/bayarea/prepared.json', 'utf8')) as PreparedFile);
mkdirSync('runs/bayarea', { recursive: true });

type Row = NetworkScore & { seed?: number; skeleton?: Uint8Array };
const strip = ({ skeleton, ...s }: Row) => s;

function summary(rows: Row[]) {
  const keys = ['lengthKm', 'hubsServed', 'popCoverage', 'connectedPairs', 'routeFactor', 'faultTolerance', 'costVsMst'] as const;
  return Object.fromEntries(
    keys.map((k) => {
      const v = rows.map((r) => r[k]).filter(Number.isFinite);
      return [k, { mean: v.reduce((a, x) => a + x, 0) / v.length, min: Math.min(...v), max: Math.max(...v) }];
    }),
  );
}

const t0 = performance.now();
const real = scoreNetwork(b, b.rail);
console.log('real rail scored');

const agents: Row[] = [];
for (const seed of AGENT_SEEDS) {
  const r = agentModel(b, { ...AGENT_SETTINGS, seed });
  agents.push({ ...scoreNetwork(b, r.mask), seed });
  console.log(`agent seed ${seed}: ${agents.at(-1)!.lengthKm.toFixed(0)} km`);
}

const tero: Row[] = [];
for (const seed of TERO_SEEDS) {
  const r = teroModel(b, { ...TERO_SETTINGS, seed });
  tero.push({ ...scoreNetwork(b, r.mask), seed });
  console.log(`tero seed ${seed}: ${tero.at(-1)!.lengthKm.toFixed(0)} km`);
}

const commit = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
const results = {
  settings: {
    agent: { ...AGENT_DEFAULTS, ...AGENT_SETTINGS, params: { ...AGENT_DEFAULTS.params, ...AGENT_SETTINGS.params } },
    tero: { ...TERO_DEFAULTS, ...TERO_SETTINGS },
    accessKm: 2,
    seeds: { agent: AGENT_SEEDS, tero: TERO_SEEDS },
  },
  real: strip(real),
  agent: { runs: agents.map(strip), summary: summary(agents) },
  tero: { runs: tero.map(strip), summary: summary(tero) },
  // Network skeletons (bit-packed) for drawing: the real network and each model's first seed.
  skeletons: {
    real: packMask(real.skeleton),
    agent: packMask(agents[0].skeleton!),
    tero: packMask(tero[0].skeleton!),
  },
  gitCommit: commit,
  minutes: Math.round((performance.now() - t0) / 60000),
};
writeFileSync('data/bayarea/results.json', JSON.stringify(results));
console.log(`wrote data/bayarea/results.json in ${results.minutes} min`);
