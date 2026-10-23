/**
 * Can the slime follow a moving food source? Food oscillates up and down a column near the right
 * edge; the slime's mass centroid in a strip at that edge stands in for a Pong paddle. Reports
 * tracking error and lag for each oscillation period, which bounds how fast a ball can move.
 *
 * Usage: npm run tracking -- [--width 96] [--height 64] [--density 0.15] [--strength 5]
 */
import { CpuEngine } from '../src/engine/cpu';
import { JONES_2011 } from '../src/engine/types';

const arg = (name: string, def: number) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? Number(process.argv[i + 1]) : def;
};
const W = arg('width', 96);
const H = arg('height', 64);
const density = arg('density', 0.15);
const strength = arg('strength', 5);
const strip = arg('strip', 8);
const radius = arg('radius', 3);
const decay = arg('decay', JONES_2011.params.decay);
const SD = arg('SD', JONES_2011.params.SD);
const SA = arg('SA', JONES_2011.params.SA);
const RA = arg('RA', JONES_2011.params.RA);
const periods = process.argv.includes('--periods') ? process.argv[process.argv.indexOf('--periods') + 1].split(',').map(Number) : [50, 100, 200, 400, 800];
const quiet = process.argv.includes('--quiet');
const decode = process.argv.includes('--peak') ? 'peak' : 'centroid';
// Read the organism (agent counts) by default; --trail reads chemoattractant, which includes the food itself.
const source = process.argv.includes('--trail') ? 'trail' : 'agents';
const foodX = W - strip / 2;

function centroid(rows: Float32Array, total: number) {
  let c = 0;
  for (let r = 0; r < rows.length; r++) c += rows[r] * (r + 0.5);
  return total > 0 ? c / total : rows.length / 2;
}

/** Row with the most mass after a 9-row box blur. */
function peakRow(rows: Float32Array) {
  let best = 0;
  let bestY = rows.length / 2;
  for (let r = 0; r < rows.length; r++) {
    let s = 0;
    for (let k = -4; k <= 4; k++) s += rows[Math.min(rows.length - 1, Math.max(0, r + k))];
    if (s > best) {
      best = s;
      bestY = r + 0.5;
    }
  }
  return bestY;
}

function run(period: number, seed: number) {
  const e = new CpuEngine({
    width: W,
    height: H,
    seed,
    spawn: 'random',
    wrap: false,
    exclusion: true,
    params: { ...JONES_2011.params, decay, SD, SA, RA },
    agents: Math.round(W * H * density),
  });
  e.step(300); // let a network form
  const margin = 6;
  const target = (t: number) => margin + ((H - 2 * margin) * (1 - Math.cos((2 * Math.PI * t) / period))) / 2;
  const n = Math.max(4 * period, 600);
  const tgt: number[] = [];
  const got: number[] = [];
  let prev: [number, number] | null = null;
  for (let t = 0; t < n; t++) {
    const y = target(t);
    if (prev) e.addFood(prev[0], prev[1], 0, radius);
    e.addFood(foodX, y, strength, radius);
    prev = [foodX, y];
    e.step(1);
    const region = { x: W - strip, y: 0, w: strip, h: H };
    const m = source === 'trail' ? e.readMassSync(region) : e.readAgentRowsSync(region);
    tgt.push(y);
    got.push(decode === 'peak' ? peakRow(m.rows) : centroid(m.rows, m.total));
  }
  // Skip the first period (settling), then find the lag that best aligns the curves.
  const start = period;
  let bestLag = 0;
  let bestErr = Infinity;
  for (let lag = 0; lag < period / 2; lag++) {
    let s = 0;
    for (let t = start; t < n - lag; t++) s += (got[t + lag] - tgt[t]) ** 2;
    const rmse = Math.sqrt(s / (n - lag - start));
    if (rmse < bestErr) {
      bestErr = rmse;
      bestLag = lag;
    }
  }
  let s0 = 0;
  for (let t = start; t < n; t++) s0 += (got[t] - tgt[t]) ** 2;
  // Amplitude of the response relative to the target swing.
  const span = (a: number[]) => Math.max(...a.slice(start)) - Math.min(...a.slice(start));
  return { rmse: Math.sqrt(s0 / (n - start)), lag: bestLag, lagRmse: bestErr, gain: span(got) / span(tgt) };
}

const label = `${W}x${H} density ${density} strength ${strength} radius ${radius} decay ${decay} SD ${SD} SA ${SA} RA ${RA} strip ${strip} ${source} ${decode}`;
if (!quiet) {
  console.log(`arena ${W}x${H}, ${label}`);
  console.log('period(steps)  rmse(px)  best lag  rmse@lag  gain');
}
for (const period of periods) {
  const rs = [1, 2, 3].map((s) => run(period, s));
  const avg = (k: keyof (typeof rs)[0]) => rs.reduce((a, r) => a + r[k], 0) / rs.length;
  if (quiet) {
    console.log(`${label} period ${period}: rmse ${avg('rmse').toFixed(1)} gain ${avg('gain').toFixed(2)} lag ${avg('lag').toFixed(0)}`);
    continue;
  }
  console.log(
    `${String(period).padStart(12)}  ${avg('rmse').toFixed(1).padStart(8)}  ${avg('lag').toFixed(0).padStart(8)}  ${avg('lagRmse').toFixed(1).padStart(8)}  ${avg('gain').toFixed(2)}`,
  );
}
