import '@fontsource-variable/anybody/wdth.css';
import '@fontsource/atkinson-hyperlegible/400.css';
import '@fontsource/atkinson-hyperlegible/700.css';
import './style.css';
import './bayarea.css';

import preparedUrl from '../data/bayarea/prepared.json?url';
import results from '../data/bayarea/results.json';
import { loadBayArea, type BayArea, type PreparedFile } from '../src/bayarea/data';
import { makeAgentEngine, type AgentModelOptions } from '../src/bayarea/models';
import { unpackMask } from '../src/bayarea/pack';
import type { CpuEngine } from '../src/engine/cpu';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

type View = 'slime' | 'real' | 'tero';
let view: View = 'slime';
let b: BayArea;
let engine: CpuEngine | null = null;
let playing = !reducedMotion;
let base: ImageData; // land and water, drawn once
let masks: Record<'real' | 'agent' | 'tero', Uint8Array>;

const SETTINGS = results.settings.agent as AgentModelOptions & { steps: number };
const TOTAL = SETTINGS.steps;

const canvas = $<HTMLCanvasElement>('map');
const ctx = canvas.getContext('2d')!;
const off = document.createElement('canvas');
const offCtx = off.getContext('2d')!;

const COLOR = {
  land: [227, 232, 219],
  water: [51, 80, 92],
  slime: [242, 194, 27],
  ink: '#26221a',
  cobalt: '#2747c9',
};

// ---------------------------------------------------------------- drawing

function drawBase() {
  const { width: w, height: h } = b;
  base = new ImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const c = b.land[i] ? COLOR.land : COLOR.water;
    base.data.set([c[0], c[1], c[2], 255], i * 4);
  }
}

function drawMap() {
  const { width: w, height: h } = b;
  const img = new ImageData(new Uint8ClampedArray(base.data), w, h);
  if (view === 'slime' && engine) {
    const trail = engine.readTrailSync();
    const [r, g, bl] = COLOR.slime;
    for (let i = 0; i < w * h; i++) {
      const v = trail[i];
      if (v <= 0.05 || !b.land[i]) continue;
      const t = Math.min(1, 1 - Math.exp(-v * 0.09));
      const o = i * 4;
      img.data[o] += (r - img.data[o]) * t;
      img.data[o + 1] += (g - img.data[o + 1]) * t;
      img.data[o + 2] += (bl - img.data[o + 2]) * t;
    }
  }
  off.width = w;
  off.height = h;
  offCtx.putImageData(img, 0, 0);

  const s = canvas.width / w;
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, canvas.width, canvas.height);

  // The scored network on top: the stored skeleton for the chosen view.
  const done = view !== 'slime' || (engine && engine.frame >= TOTAL);
  if (done) {
    const mask = view === 'real' ? masks.real : view === 'tero' ? masks.tero : masks.agent;
    ctx.fillStyle = COLOR.ink;
    for (let i = 0; i < mask.length; i++) {
      if (!mask[i]) continue;
      const x = i % w;
      const y = (i / w) | 0;
      ctx.fillRect((x - 0.15) * s, (y - 0.15) * s, s * 1.3, s * 1.3);
    }
  }

  // Population centres.
  const maxPop = Math.max(...b.hubs.map((hub) => hub.pop));
  for (const hub of b.hubs) {
    const r = s * (1.4 + 3.2 * Math.sqrt(hub.pop / maxPop));
    ctx.beginPath();
    ctx.arc(hub.x * s, hub.y * s, r, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(255,255,255,0.85)';
    ctx.fill();
    ctx.lineWidth = Math.max(1.5, s * 0.6);
    ctx.strokeStyle = COLOR.cobalt;
    ctx.stroke();
  }
}

function resize() {
  if (!b) return;
  const cssW = canvas.clientWidth || 600;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round((cssW * dpr * b.height) / b.width);
  drawMap();
}
window.addEventListener('resize', resize);

// ---------------------------------------------------------------- live growth

function grow() {
  engine = makeAgentEngine(b, SETTINGS);
  updateStatus();
}

function updateStatus() {
  const step = engine?.frame ?? 0;
  const t = results.agent.runs[0];
  if (view === 'real') {
    $('status').textContent = `Rail today: ${fmtKm(results.real.lengthKm)}, reaching ${results.real.hubsServed} of 30 centres.`;
  } else if (view === 'tero') {
    const r = results.tero.runs[0];
    $('status').textContent = `Flow model: ${fmtKm(r.lengthKm)}, reaching ${r.hubsServed} of 30 centres.`;
  } else if (step >= TOTAL) {
    $('status').textContent = `Grown. The slime settled on ${fmtKm(t.lengthKm)} of network, reaching ${t.hubsServed} of 30 centres.`;
  } else {
    $('status').textContent = `Growing: step ${step.toLocaleString('en')} of ${TOTAL.toLocaleString('en')}.`;
  }
}

function frame() {
  requestAnimationFrame(frame);
  if (!b || !engine) return;
  if (view === 'slime' && playing && engine.frame < TOTAL) {
    // Step for up to ~12 ms per frame, so slow devices still stay responsive.
    const t0 = performance.now();
    while (engine.frame < TOTAL && performance.now() - t0 < 12) engine.step(Math.min(5, TOTAL - engine.frame));
    drawMap();
    updateStatus();
  }
}

// ---------------------------------------------------------------- scorecard

const fmtKm = (v: number) => `${Math.round(v).toLocaleString('en')} km`;
const pct = (v: number) => `${Math.round(100 * v)}%`;
const dec = (v: number) => v.toFixed(2);

function scorecard() {
  type Sum = { mean: number; min: number; max: number };
  const A = results.agent.summary as Record<string, Sum>;
  const T = results.tero.summary as Record<string, Sum>;
  const R = results.real as Record<string, number | boolean>;
  // The range repeats the value's format without its unit, to stay compact.
  const range = (s: Sum, f: (v: number) => string, short: (v: number) => string) =>
    s.min === s.max ? f(s.mean) : `${f(s.mean)} <span class="range">(${short(s.min)}–${short(s.max)})</span>`;
  const num = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(1));
  const rows: [string, string, (v: number) => string, (v: number) => string][] = [
    ['Track length', 'lengthKm', fmtKm, (v) => Math.round(v).toLocaleString('en')],
    ['Centres within 2 km (of 30)', 'hubsServed', num, num],
    ['Residents within 2 km', 'popCoverage', pct, (v) => String(Math.round(100 * v))],
    ['Pairs of centres joined', 'connectedPairs', pct, (v) => String(Math.round(100 * v))],
    ['Directness: route ÷ straight line (lower is better)', 'routeFactor', dec, dec],
    ['Fault tolerance (share that can fail without cutting a centre off)', 'faultTolerance', dec, dec],
  ];
  const head = '<thead><tr><th scope="col">Measure</th><th scope="col">Rail today</th><th scope="col">Slime</th><th scope="col">Flow model</th></tr></thead>';
  const body = rows
    .map(([label, k, f, short]) => `<tr><th scope="row">${label}</th><td>${f(R[k] as number)}</td><td>${range(A[k], f, short)}</td><td>${range(T[k], f, short)}</td></tr>`)
    .join('');
  $('scorecard').innerHTML = head + `<tbody>${body}</tbody>`;
}

// ---------------------------------------------------------------- controls

for (const btn of $('views').querySelectorAll('button')) {
  btn.addEventListener('click', () => {
    view = btn.dataset.view as View;
    for (const o of $('views').querySelectorAll('button')) o.setAttribute('aria-pressed', String(o === btn));
    drawMap();
    updateStatus();
  });
}
$('play').addEventListener('click', () => {
  playing = !playing;
  $('play').textContent = playing ? 'Pause' : 'Play';
});
$('restart').addEventListener('click', () => {
  grow();
  drawMap();
});
$('play').textContent = playing ? 'Pause' : 'Play';

// ---------------------------------------------------------------- start

scorecard();
fetch(preparedUrl)
  .then((r) => r.json())
  .then((f: PreparedFile) => {
    b = loadBayArea(f);
    const n = b.width * b.height;
    masks = {
      real: unpackMask(results.skeletons.real, n),
      agent: unpackMask(results.skeletons.agent, n),
      tero: unpackMask(results.skeletons.tero, n),
    };
    drawBase();
    grow();
    resize();
    requestAnimationFrame(frame);
  })
  .catch(() => {
    $('status').textContent = "The map data didn't load. Reload the page to try again.";
  });
