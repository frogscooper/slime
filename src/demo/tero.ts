import { gridGraph, nearestNode, networkMetrics, TeroSolver, type FlowGraph, type TeroOptions } from '../analysis';
import { makeMaze, pcg, rand01 } from '../engine';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const canvas = $<HTMLCanvasElement>('view');
const ctx = canvas.getContext('2d')!;
const SCALE = 4;

let W = 0;
let H = 0;
let walls: Uint8Array | null = null;
let graph: FlowGraph;
let terminals: number[] = [];
let solver: TeroSolver;
let paused = false;

function opts(): TeroOptions {
  return {
    terminals,
    response: $<HTMLSelectElement>('response').value as 'power' | 'sigmoid',
    mode: $<HTMLSelectElement>('mode').value as 'fixed' | 'random-source',
    mu: Number($<HTMLInputElement>('mu').value),
    I0: Number($<HTMLInputElement>('i0').value),
    dt: Number($<HTMLInputElement>('dt').value),
    seed: 1,
  };
}

function setup() {
  const scene = $<HTMLSelectElement>('scene').value;
  if (scene === 'maze') {
    W = H = 160;
    const maze = makeMaze(W, H, 8, 11);
    walls = maze.mask;
    graph = gridGraph(W, H, walls, 2);
    terminals = [nearestNode(graph, maze.start.x, maze.start.y), nearestNode(graph, maze.end.x, maze.end.y)];
  } else {
    W = 180;
    H = 120;
    walls = null;
    graph = gridGraph(W, H, null, 3);
    let h = pcg(7);
    const pts = new Set<number>();
    while (pts.size < 12) {
      const x = W * (0.08 + 0.84 * rand01((h = pcg(h))));
      const y = H * (0.08 + 0.84 * rand01((h = pcg(h))));
      pts.add(nearestNode(graph, x, y));
    }
    terminals = [...pts];
  }
  canvas.width = W * SCALE;
  canvas.height = H * SCALE;
  solver = new TeroSolver(graph, opts());
}

function draw() {
  ctx.fillStyle = '#05060a';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (walls) {
    ctx.fillStyle = '#3d424d';
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (walls[y * W + x]) ctx.fillRect(x * SCALE, y * SCALE, SCALE, SCALE);
  }
  let maxD = 0;
  for (const d of solver.D) maxD = Math.max(maxD, d);
  ctx.lineCap = 'round';
  for (let e = 0; e < graph.a.length; e++) {
    const t = maxD > 0 ? solver.D[e] / maxD : 0;
    if (t < 0.01) continue;
    ctx.strokeStyle = `rgba(232, 197, 71, ${0.35 + 0.65 * t})`;
    ctx.lineWidth = 1 + t * SCALE * 1.5;
    ctx.beginPath();
    ctx.moveTo(graph.x[graph.a[e]] * SCALE, graph.y[graph.a[e]] * SCALE);
    ctx.lineTo(graph.x[graph.b[e]] * SCALE, graph.y[graph.b[e]] * SCALE);
    ctx.stroke();
  }
  ctx.fillStyle = '#f24d73';
  for (const t of terminals) {
    ctx.beginPath();
    ctx.arc(graph.x[t] * SCALE, graph.y[t] * SCALE, SCALE * 1.6, 0, Math.PI * 2);
    ctx.fill();
  }
  return maxD;
}

function report(maxD: number) {
  const keep = Array.from(solver.D, (d) => d > 0.05 * maxD);
  const m = networkMetrics(graph, keep, terminals);
  const fmt = (v: number) => (Number.isFinite(v) ? v.toFixed(2) : '∞');
  $('stats').textContent =
    `iteration ${solver.iteration}   CG iters ${solver.lastSolveIters}\n` +
    `graph ${graph.n} nodes, ${graph.a.length} edges\n` +
    `kept ${m.edgeCount} tubes, length ${m.totalLength.toFixed(0)}\n` +
    `connected ${m.connected}\n` +
    `cost ${fmt(m.relativeCost)}× terminal MST\n` +
    `route factor ${fmt(m.routeFactor)} (path / straight line)\n` +
    `fault tolerance ${m.faultTolerance.toFixed(2)}`;
}

function reset() {
  setup();
  report(draw());
}

for (const [id, out] of [['mu', 'muOut'], ['i0', 'i0Out'], ['dt', 'dtOut']]) {
  $<HTMLInputElement>(id).addEventListener('input', () => {
    $<HTMLOutputElement>(out).value = $<HTMLInputElement>(id).value;
  });
  $<HTMLInputElement>(id).addEventListener('change', reset);
}
for (const id of ['response', 'mode']) $(id).addEventListener('change', reset);
$<HTMLSelectElement>('scene').addEventListener('change', () => {
  // Presets that match each paper's setup.
  const cities = $<HTMLSelectElement>('scene').value === 'cities';
  $<HTMLSelectElement>('response').value = cities ? 'sigmoid' : 'power';
  $<HTMLSelectElement>('mode').value = cities ? 'random-source' : 'fixed';
  $<HTMLInputElement>('mu').value = cities ? '1.8' : '1';
  $<HTMLOutputElement>('muOut').value = $<HTMLInputElement>('mu').value;
  // With 11 sinks sharing I0, low flux starves distant terminals and the network disconnects.
  $<HTMLInputElement>('i0').value = cities ? '2' : '1';
  $<HTMLOutputElement>('i0Out').value = $<HTMLInputElement>('i0').value;
  reset();
});
$('reset').addEventListener('click', reset);
$('pause').addEventListener('click', () => {
  paused = !paused;
  $('pause').textContent = paused ? 'Resume' : 'Pause';
});

let frame = 0;
function tick() {
  requestAnimationFrame(tick);
  if (paused) return;
  solver.step(2);
  const maxD = draw();
  if (++frame % 10 === 0) report(maxD);
}

reset();
requestAnimationFrame(tick);

(window as unknown as { tero: object }).tero = {
  get solver() {
    return solver;
  },
  report: () => report(draw()),
};
