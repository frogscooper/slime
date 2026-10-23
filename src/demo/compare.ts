import { CpuEngine, createEngine, type Backend, type EngineOptions, type SlimeEngine } from '../engine';

const $ = (id: string) => document.getElementById(id)!;

const OPTS: EngineOptions = {
  width: 256,
  height: 256,
  agents: 20_000,
  seed: 3,
  spawn: 'disc',
  params: { deposit: 5, decay: 0.1 },
};
const expected = (OPTS.agents * 5 * 0.9) / 0.1;

const engines: SlimeEngine[] = [];

async function setup() {
  for (const b of ['cpu', 'webgl2', 'webgpu'] as Backend[]) {
    const fig = document.createElement('figure');
    const canvas = document.createElement('canvas');
    canvas.width = OPTS.width;
    canvas.height = OPTS.height;
    const cap = document.createElement('figcaption');
    cap.textContent = b;
    fig.append(canvas, cap);
    $('views').append(fig);
    try {
      const e = await createEngine(canvas, { ...OPTS, backend: b });
      engines.push(e);
      e.render();
    } catch (err) {
      cap.textContent = `${b}: unavailable (${(err as Error).message})`;
    }
  }
}

async function report() {
  const cpu = engines.find((e) => e.backend === 'cpu')!;
  const ref = await cpu.readTrail();
  let refMean = 0;
  for (const v of ref) refMean += v;
  refMean /= ref.length;
  const lines = [`step ${cpu.frame}   analytic steady-state mass ${expected.toFixed(0)}`, ''];
  for (const e of engines) {
    const t = await e.readTrail();
    let mass = 0;
    let absDiff = 0;
    let same = 0;
    for (let i = 0; i < t.length; i++) {
      mass += t[i];
      const d = Math.abs(t[i] - ref[i]);
      absDiff += d;
      if (d < 1e-3 * Math.max(1, ref[i])) same++;
    }
    lines.push(
      `${e.backend.padEnd(7)} mass ${mass.toFixed(0).padStart(8)}  ` +
        `Δ analytic ${(((mass - expected) / expected) * 100).toFixed(2)}%`,
      `        vs cpu: mean |Δ| / mean ${(absDiff / t.length / (refMean || 1)).toFixed(4)}  ` +
        `cells equal ${((same / t.length) * 100).toFixed(1)}%`,
    );
  }
  $('results').textContent = lines.join('\n');
}

function stepAll(n: number) {
  for (const e of engines) {
    e.step(n);
    e.render();
  }
}

async function run(steps: number) {
  for (let i = 0; i < steps; i += 10) {
    stepAll(10);
    await new Promise(requestAnimationFrame);
  }
  await report();
}

function determinism() {
  const a = new CpuEngine(OPTS);
  const b = new CpuEngine(OPTS);
  a.step(200);
  b.step(200);
  const ta = a.rawTrail();
  const tb = b.rawTrail();
  let diff = 0;
  for (let i = 0; i < ta.length; i++) if (ta[i] !== tb[i]) diff++;
  $('determinism').textContent = `two CPU runs, 200 steps: ${diff === 0 ? 'bit-identical' : `${diff} cells differ`}`;
}

await setup();
await report();
determinism();
$('step1').addEventListener('click', async () => {
  stepAll(1);
  await report();
});
$('run').addEventListener('click', () => run(300));
$('reset').addEventListener('click', async () => {
  for (const e of engines) {
    e.reset();
    e.render();
  }
  await report();
});
