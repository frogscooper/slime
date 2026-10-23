import {
  createEngine,
  DEFAULT_PARAMS,
  makeMaze,
  pcg,
  rand01,
  type Backend,
  type SlimeEngine,
  type SlimeParams,
} from '../engine';
import { extractGraph, fromTrailGraph, nearestNode, networkMetrics, type TrailGraph } from '../analysis';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const SLIDERS: { key: keyof SlimeParams; label: string; min: number; max: number; step: number }[] = [
  { key: 'SA', label: 'Sensor angle SA (°)', min: 0, max: 90, step: 1 },
  { key: 'RA', label: 'Rotation angle RA (°)', min: 0, max: 90, step: 1 },
  { key: 'SD', label: 'Sensor distance SD (px)', min: 1, max: 60, step: 0.5 },
  { key: 'step', label: 'Step (px)', min: 0.1, max: 4, step: 0.1 },
  { key: 'deposit', label: 'Deposit', min: 0, max: 20, step: 0.1 },
  { key: 'decay', label: 'Decay', min: 0, max: 0.5, step: 0.005 },
  { key: 'diffuse', label: 'Diffuse', min: 0, max: 1, step: 0.01 },
  { key: 'gain', label: 'Brightness (render)', min: 0.005, max: 0.5, step: 0.005 },
];

const params: SlimeParams = { ...DEFAULT_PARAMS };
let stepsPerFrame = 1;
let engine: SlimeEngine | null = null;
let canvas: HTMLCanvasElement;
let overlay: HTMLCanvasElement;
/** Food positions, used as terminals for network metrics. */
let foods: { x: number; y: number }[] = [];
let walls: Uint8Array;
let paused = false;
let building = false;
let rebuildQueued = false;

// ---- parameter sliders ----
const paramBox = $<HTMLFieldSetElement>('params');
const outputs = new Map<keyof SlimeParams, { input: HTMLInputElement; out: HTMLOutputElement }>();
for (const s of SLIDERS) {
  const label = document.createElement('label');
  label.innerHTML = `<span>${s.label}</span><output></output><input type="range" min="${s.min}" max="${s.max}" step="${s.step}">`;
  const input = label.querySelector('input')!;
  const out = label.querySelector('output')!;
  input.value = String(params[s.key]);
  out.value = String(params[s.key]);
  input.addEventListener('input', () => {
    params[s.key] = Number(input.value);
    out.value = input.value;
    engine?.setParams({ [s.key]: params[s.key] });
  });
  outputs.set(s.key, { input, out });
  paramBox.append(label);
}
{
  const label = document.createElement('label');
  label.innerHTML = `<span>Steps per frame</span><output>1</output><input type="range" min="1" max="10" step="1" value="1">`;
  const input = label.querySelector('input')!;
  input.addEventListener('input', () => {
    stepsPerFrame = Number(input.value);
    label.querySelector('output')!.value = input.value;
  });
  paramBox.append(label);
}

function setParamUI(p: Partial<SlimeParams>) {
  Object.assign(params, p);
  for (const [k, { input, out }] of outputs) {
    input.value = String(params[k]);
    out.value = String(params[k]);
  }
  engine?.setParams(params);
}

// ---- build / rebuild ----
async function build(): Promise<void> {
  if (building) {
    rebuildQueued = true;
    return;
  }
  building = true;
  rebuildQueued = false;
  engine?.destroy();
  engine = null;

  const [W, H] = $<HTMLSelectElement>('size').value.split('x').map(Number);
  const agents = Number($<HTMLSelectElement>('agents').value);
  const scene = $<HTMLSelectElement>('scene').value;
  const backend = $<HTMLSelectElement>('backend').value as Backend | 'auto';
  const wrapBox = $<HTMLInputElement>('wrap');
  const exclusion = $<HTMLInputElement>('exclusion').checked;
  const population = $<HTMLInputElement>('population').checked;
  if (scene === 'maze') wrapBox.checked = false;

  // A canvas is locked to its first context type, so every build gets a fresh one.
  canvas = document.createElement('canvas');
  canvas.id = 'view';
  canvas.width = W;
  canvas.height = H;
  overlay = document.createElement('canvas');
  overlay.className = 'overlay';
  overlay.width = W * 2;
  overlay.height = H * 2;
  const stack = document.createElement('div');
  stack.className = 'view-stack';
  stack.append(canvas, overlay);
  $('viewWrap').replaceChildren(stack);
  foods = [];

  try {
    engine = await createEngine(canvas, {
      backend,
      width: W,
      height: H,
      agents,
      params,
      seed: 1,
      wrap: wrapBox.checked,
      exclusion,
      population,
      spawn: scene === 'disc' ? 'disc' : 'random',
    });
  } catch (e) {
    $('stats').textContent = `Could not start: ${e}`;
    building = false;
    if (rebuildQueued) return build();
    return;
  }

  walls = new Uint8Array(W * H);
  if (scene === 'maze') {
    const maze = makeMaze(W, H, Math.max(4, Math.round(W / 48)), 5);
    walls = maze.mask;
    engine.setObstacles(walls);
    engine.reset('random');
    const r = maze.cellSize * 0.25;
    engine.addFood(maze.start.x, maze.start.y, 3, r);
    engine.addFood(maze.end.x, maze.end.y, 3, r);
    foods.push(maze.start, maze.end);
  } else if (scene === 'food') {
    let h = pcg(42);
    for (let i = 0; i < 14; i++) {
      const x = W * (0.08 + 0.84 * rand01((h = pcg(h))));
      const y = H * (0.08 + 0.84 * rand01((h = pcg(h))));
      engine.addFood(x, y, 1.5, 2);
      foods.push({ x, y });
    }
  }
  frames = 0;
  lastStat = performance.now();
  building = false;
  if (rebuildQueued) return build();
}

// ---- pointer: food and walls ----
const wrapEl = $('viewWrap');
let painting: 'wall' | 'erase' | null = null;

function simPos(e: PointerEvent) {
  const r = canvas.getBoundingClientRect();
  return {
    x: ((e.clientX - r.left) / r.width) * canvas.width,
    y: ((e.clientY - r.top) / r.height) * canvas.height,
  };
}

function paintWalls(x: number, y: number, value: number) {
  if (!engine) return;
  const W = engine.width;
  const H = engine.height;
  const rad = Math.max(2, W / 160);
  for (let yy = Math.floor(y - rad); yy <= y + rad; yy++) {
    for (let xx = Math.floor(x - rad); xx <= x + rad; xx++) {
      if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
      if ((xx - x) ** 2 + (yy - y) ** 2 <= rad * rad) walls[yy * W + xx] = value;
    }
  }
  engine.setObstacles(walls);
}

wrapEl.addEventListener('pointerdown', (e) => {
  if (!engine || e.target !== canvas) return;
  const p = simPos(e);
  if (e.shiftKey || e.altKey) {
    painting = e.altKey ? 'erase' : 'wall';
    canvas.setPointerCapture(e.pointerId);
    paintWalls(p.x, p.y, painting === 'wall' ? 1 : 0);
  } else {
    engine.addFood(p.x, p.y, 2, Math.max(2, engine.width / 200));
    foods.push(p);
  }
  e.preventDefault();
});
wrapEl.addEventListener('pointermove', (e) => {
  if (!painting) return;
  const p = simPos(e);
  paintWalls(p.x, p.y, painting === 'wall' ? 1 : 0);
});
window.addEventListener('pointerup', () => (painting = null));

// ---- controls ----
// Scene presets must be applied before the rebuild listener reads params.
$<HTMLSelectElement>('scene').addEventListener('change', () => {
  const s = $<HTMLSelectElement>('scene').value;
  if (s === 'maze') setParamUI({ SD: 6, SA: 40, RA: 40, decay: 0.05 });
  else setParamUI({ SD: DEFAULT_PARAMS.SD, SA: DEFAULT_PARAMS.SA, RA: DEFAULT_PARAMS.RA, decay: DEFAULT_PARAMS.decay });
});
// Birth and death are normally paired with exclusion and a small seed population.
$('population').addEventListener('change', () => {
  if (!$<HTMLInputElement>('population').checked) return;
  $<HTMLInputElement>('exclusion').checked = true;
  $<HTMLSelectElement>('agents').value = '5000';
});
for (const id of ['backend', 'size', 'agents', 'scene', 'wrap', 'exclusion', 'population']) $(id).addEventListener('change', build);
$('rebuild').addEventListener('click', build);
$('pause').addEventListener('click', () => {
  paused = !paused;
  $('pause').textContent = paused ? 'Resume' : 'Pause';
});
$('clearFood').addEventListener('click', () => {
  engine?.clearFood();
  foods = [];
});

// ---- network graph overlay ----
let graphBusy = false;
let graphFrame = 0;

function drawGraph(g: TrailGraph) {
  const ctx = overlay.getContext('2d')!;
  const s = overlay.width / g.width;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  ctx.lineWidth = 2;
  ctx.strokeStyle = 'rgba(80, 200, 255, 0.9)';
  ctx.lineJoin = 'round';
  for (const e of g.edges) {
    const a = g.nodes[e.a];
    const b = g.nodes[e.b];
    ctx.beginPath();
    ctx.moveTo(a.x * s, a.y * s);
    for (const c of e.path) ctx.lineTo(((c % g.width) + 0.5) * s, (Math.floor(c / g.width) + 0.5) * s);
    ctx.lineTo(b.x * s, b.y * s);
    ctx.stroke();
  }
  for (const n of g.nodes) {
    ctx.fillStyle = n.kind === 'junction' ? '#ff5a6e' : n.kind === 'loop' ? '#b48cff' : '#ffffff';
    ctx.beginPath();
    ctx.arc(n.x * s, n.y * s, n.kind === 'junction' ? 3.5 : 2.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

async function showGraph() {
  const e = engine;
  if (!e || graphBusy) return;
  graphBusy = true;
  try {
    const t0 = performance.now();
    const trail = await e.readTrail();
    const g = extractGraph(trail, e.width, e.height, { minArea: 30, minSpur: Math.max(6, e.width / 80) });
    const ms = performance.now() - t0;
    if (e !== engine) return;
    drawGraph(g);
    const junctions = g.nodes.filter((n) => n.kind === 'junction').length;
    const length = g.edges.reduce((s, ed) => s + ed.length, 0);
    let text =
      `${g.nodes.length} nodes (${junctions} junctions), ${g.edges.length} edges
` +
      `total length ${length.toFixed(0)} px, threshold ${g.threshold.toFixed(2)}
` +
      `extracted in ${ms.toFixed(0)} ms`;
    if (foods.length >= 2 && g.nodes.length >= 2) {
      const fg = fromTrailGraph(g);
      const terms = [...new Set(foods.map((f) => nearestNode(fg, f.x, f.y)))];
      if (terms.length >= 2) {
        const m = networkMetrics(fg, null, terms);
        text +=
          `
— terminals = ${terms.length} food sources —
` +
          `connected ${m.connected}  cost ${m.relativeCost.toFixed(2)}× MST
` +
          `route factor ${Number.isFinite(m.routeFactor) ? m.routeFactor.toFixed(2) : '∞'}  fault tol. ${m.faultTolerance.toFixed(2)}`;
      }
    }
    $('graphStats').textContent = text;
  } finally {
    graphBusy = false;
  }
}

$('graphBtn').addEventListener('click', showGraph);
$('graphClear').addEventListener('click', () => {
  $<HTMLInputElement>('graphAuto').checked = false;
  overlay.getContext('2d')!.clearRect(0, 0, overlay.width, overlay.height);
});

// ---- Pong probe: per-row mass of a strip on the right edge, read back asynchronously ----
const probe = $<HTMLCanvasElement>('probe');
const pctx = probe.getContext('2d')!;
let probeBusy = false;
let probeFrame = 0;

async function readProbe(e: SlimeEngine) {
  probeBusy = true;
  const strip = Math.max(8, Math.round(e.width * 0.04));
  const asked = e.frame;
  const t0 = performance.now();
  try {
    const m = await e.readMass({ x: e.width - strip, y: 0, w: strip, h: e.height });
    if (e !== engine) return;
    const bins = probe.width;
    const per = m.rows.length / bins;
    const vals = new Float32Array(bins);
    let peak = 0;
    let peakRow = 0;
    for (let b = 0; b < bins; b++) {
      let s = 0;
      for (let r = Math.floor(b * per); r < Math.floor((b + 1) * per); r++) s += m.rows[r];
      vals[b] = s;
      if (s > vals[peakRow]) peakRow = b;
      peak = Math.max(peak, s);
    }
    pctx.fillStyle = '#0b0c0f';
    pctx.fillRect(0, 0, probe.width, probe.height);
    pctx.fillStyle = '#e8c547';
    for (let b = 0; b < bins; b++) {
      const hgt = peak > 0 ? (vals[b] / peak) * (probe.height - 4) : 0;
      pctx.fillRect(b, probe.height - hgt, 1, hgt);
    }
    const centroidY = Math.round((m.rows.reduce((s, v, i) => s + v * i, 0) / (m.total || 1)) | 0);
    $('probeStats').textContent =
      `x axis = rows top→bottom\nmass ${m.total.toFixed(0)}  centroid y ${centroidY}\n` +
      `readback ${(performance.now() - t0).toFixed(1)} ms, ${e.frame - asked} steps behind`;
  } finally {
    probeBusy = false;
  }
}

// ---- main loop ----
let frames = 0;
let lastStat = performance.now();

let live = 0;
let popBusy = false;

function densityNote(e: SlimeEngine) {
  if (e.capacity !== e.agentCount) return `
population ${live.toLocaleString()} / ${e.capacity.toLocaleString()} slots`;
  const d = e.agentCount / (e.width * e.height);
  return $<HTMLInputElement>('exclusion').checked && d > 0.3
    ? `
⚠ ${(d * 100).toFixed(0)}% of cells occupied: exclusion gridlocks above ~30%`
    : '';
}

function tick() {
  requestAnimationFrame(tick);
  const e = engine;
  if (!e || building) return;
  if (!paused) e.step(stepsPerFrame);
  e.render();
  frames++;
  if (!probeBusy && ++probeFrame % 6 === 0) void readProbe(e);
  if ($<HTMLInputElement>('graphAuto').checked && ++graphFrame % 20 === 0) void showGraph();
  const now = performance.now();
  if (e.capacity !== e.agentCount && !popBusy) {
    popBusy = true;
    void e.readPopulation().then((n) => {
      live = n;
      popBusy = false;
    });
  }
  if (now - lastStat > 500) {
    const fps = (frames * 1000) / (now - lastStat);
    $('stats').textContent =
      `${e.backend}  ${e.width}×${e.height}  ${e.agentCount.toLocaleString()} agents\n` +
      `${fps.toFixed(0)} fps  ${(fps * (paused ? 0 : stepsPerFrame)).toFixed(0)} steps/s  step ${e.frame}` +
      densityNote(e);
    frames = 0;
    lastStat = now;
  }
}

void build().then(() => requestAnimationFrame(tick));

// Console access for debugging: slime.engine.step(100), await slime.engine.readMass(), ...
(window as unknown as { slime: object }).slime = {
  get engine() {
    return engine;
  },
};
