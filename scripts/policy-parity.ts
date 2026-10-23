/**
 * Check the TypeScript port of an exported policy against PyTorch's own decisions, and optionally
 * score it on Pong episodes run entirely in TypeScript.
 * Usage: npm run policy-parity -- <policy.json> [--episodes N]
 */
import { readFileSync } from 'node:fs';
import { PongEnv } from '../src/pong/env';
import { MlpPolicy, type PolicyFile } from '../src/pong/policy';

const file = process.argv[2];
const i = process.argv.indexOf('--episodes');
const episodes = i >= 0 ? Number(process.argv[i + 1]) : 0;
const f = JSON.parse(readFileSync(file, 'utf8')) as PolicyFile;
const policy = new MlpPolicy(f);

let agree = 0;
let maxDiff = 0;
for (const s of f.parity ?? []) {
  if (policy.act(s.obs) === s.action) agree++;
  const z = policy.logits(s.obs);
  s.logits.forEach((v, k) => (maxDiff = Math.max(maxDiff, Math.abs(v - z[k]))));
}
console.log(`${policy.parameters} parameters; parity ${agree}/${f.parity?.length ?? 0} actions agree, max logit difference ${maxDiff.toExponential(2)}`);

if (episodes) {
  let hits = 0;
  let misses = 0;
  for (let ep = 0; ep < episodes; ep++) {
    const env = new PongEnv(f.config);
    let obs = env.reset(900_001 + ep);
    let done = false;
    while (!done) {
      const r = env.step(policy.act(obs));
      obs = r.obs;
      done = r.truncated;
    }
    hits += env.hits;
    misses += env.misses;
  }
  console.log(`TypeScript-only run on test seeds 900001..: hit rate ${((100 * hits) / (hits + misses)).toFixed(1)}% (${hits}/${hits + misses})`);
}
