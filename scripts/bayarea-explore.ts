/**
 * Try slime settings on the Bay Area grid and score them against the real rail network.
 * Writes preview maps to runs/bayarea/.
 * Usage: npx tsx scripts/bayarea-explore.ts [real] [agent:key=value,...] [tero:key=value,...]
 *   e.g. agent:density=0.04,SA=45,RA=45,steps=4000  tero:I0=2,steps=600
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { loadBayArea, type PreparedFile } from '../src/bayarea/data';
import { agentModel, teroModel } from '../src/bayarea/models';
import { scoreNetwork, type NetworkScore } from '../src/bayarea/score';
import { encodePng } from './lib/png';

const b = loadBayArea(JSON.parse(readFileSync('data/bayarea/prepared.json', 'utf8')) as PreparedFile);
mkdirSync('runs/bayarea', { recursive: true });

function render(name: string, mask: Uint8Array, trail?: Float32Array) {
  const { width: w, height: h } = b;
  const rgb = new Uint8Array(w * h * 3);
  let tmax = 0;
  if (trail) for (const v of trail) tmax = Math.max(tmax, v);
  for (let i = 0; i < w * h; i++) {
    let c: number[] = b.land[i] ? [205, 214, 195] : [40, 60, 80];
    if (trail && trail[i] > 0 && b.land[i]) {
      const t = Math.min(1, Math.log1p(trail[i]) / Math.log1p(tmax));
      c = [205 + (242 - 205) * t, 214 + (194 - 214) * t, 195 + (27 - 195) * t];
    }
    if (mask[i]) c = [38, 34, 26];
    rgb.set(c.map(Math.round), i * 3);
  }
  for (const hub of b.hubs) {
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) rgb.set([39, 71, 201], ((Math.floor(hub.y) + dy) * w + Math.floor(hub.x) + dx) * 3);
  }
  writeFileSync(`runs/bayarea/${name}.png`, encodePng(w, h, rgb));
}

const fmt = (s: NetworkScore) =>
  `length ${s.lengthKm.toFixed(0)} km (${s.costVsMst.toFixed(2)}x MST)  hubs ${s.hubsServed}/${s.hubs}  ` +
  `residents ${(100 * s.popCoverage).toFixed(0)}%  pairs linked ${(100 * s.connectedPairs).toFixed(0)}%  ` +
  `route ${s.routeFactor.toFixed(2)}  fault tol ${s.faultTolerance.toFixed(2)}`;

const parse = (spec: string) =>
  Object.fromEntries(
    spec
      .split(',')
      .filter(Boolean)
      .map((kv) => {
        const [k, v] = kv.split('=');
        return [k, Number(v)];
      }),
  );

for (const arg of process.argv.slice(2)) {
  const t0 = performance.now();
  if (arg === 'real') {
    const s = scoreNetwork(b, b.rail);
    console.log(`real rail     ${fmt(s)}`);
    render('real', s.skeleton);
  } else if (arg.startsWith('agent')) {
    const o = parse(arg.split(':')[1] ?? '');
    const { SA, RA, SD, decay, ...rest } = o;
    const params = Object.fromEntries(Object.entries({ SA, RA, SD, decay }).filter(([, v]) => v !== undefined));
    const r = agentModel(b, { ...rest, params });
    const s = scoreNetwork(b, r.mask);
    const name = `agent-${arg.split(':')[1] ?? 'default'}`.replace(/[^a-z0-9.=-]/gi, '_');
    console.log(`${name}  ${fmt(s)}  (${((performance.now() - t0) / 1000).toFixed(0)}s)`);
    render(name, s.skeleton, r.trail);
  } else if (arg.startsWith('tero')) {
    const o = parse(arg.split(':')[1] ?? '');
    const r = teroModel(b, o);
    const s = scoreNetwork(b, r.mask);
    const name = `tero-${arg.split(':')[1] ?? 'default'}`.replace(/[^a-z0-9.=-]/gi, '_');
    console.log(`${name}  ${fmt(s)}  (${((performance.now() - t0) / 1000).toFixed(0)}s)`);
    render(name, s.skeleton);
  }
}
