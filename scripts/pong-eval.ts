/**
 * Score the hand-coded Pong baselines on fixed seeds.
 * Usage: npm run pong-eval -- [--episodes 10] [--config pong.json] [--policies center,follow,intercept]
 */
import { readFileSync } from 'node:fs';
import { POLICIES, PongEnv, policyRng, type PongConfig } from '../src/pong/env';

const argv = process.argv.slice(2);
const opt = (name: string) => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1] : undefined;
};
const episodes = Number(opt('episodes') ?? 10);
const cfg: Partial<PongConfig> = opt('config') ? JSON.parse(readFileSync(opt('config')!, 'utf8')) : {};
for (const kv of argv.filter((a) => a.includes('=') && !a.startsWith('--'))) {
  const [k, v] = kv.split('=');
  (cfg as Record<string, number>)[k] = Number(v);
}
const names = (opt('policies') ?? 'center,random,follow,intercept').split(',');

console.log(`${episodes} episodes per policy, seeds 1..${episodes}`, Object.keys(cfg).length ? cfg : '');
for (const name of names) {
  const policy = POLICIES[name];
  if (!policy) throw new Error(`unknown policy ${name}`);
  let hits = 0;
  let misses = 0;
  const t0 = performance.now();
  for (let ep = 1; ep <= episodes; ep++) {
    const env = new PongEnv(cfg);
    env.reset(ep);
    const rng = policyRng(ep);
    let done = false;
    while (!done) done = env.step(policy(env, rng)).truncated;
    hits += env.hits;
    misses += env.misses;
  }
  const s = (performance.now() - t0) / 1000;
  console.log(
    `${name.padEnd(10)} hit rate ${((100 * hits) / Math.max(1, hits + misses)).toFixed(1).padStart(5)}%  ` +
      `(${hits} hits, ${misses} misses)  return/ep ${((hits - misses) / episodes).toFixed(2)}  ${s.toFixed(1)}s`,
  );
}
