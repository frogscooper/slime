import '@fontsource-variable/anybody/wdth.css';
import '@fontsource/atkinson-hyperlegible/400.css';
import '@fontsource/atkinson-hyperlegible/700.css';
import './style.css';

import policyUrl from '../models/slime-pong/policy.web.json?url';
import results from '../models/slime-pong/results.json';
import { POLICIES, PongEnv, policyRng } from '../src/pong/env';
import { MlpPolicy, type PolicyFile } from '../src/pong/policy';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const embed = new URLSearchParams(location.search).has('embed');
if (embed) document.documentElement.classList.add('embed');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

// ---------------------------------------------------------------- controllers

type ControllerId = 'ppo' | 'intercept' | 'follow' | 'center';
const CONTROLLERS: { id: ControllerId; label: string }[] = [
  { id: 'ppo', label: 'Trained policy' },
  { id: 'intercept', label: 'Predicts the bounce' },
  { id: 'follow', label: 'Chases the ball' },
  { id: 'center', label: 'Stays put' },
];

let policy: MlpPolicy | null = null;
let controller: ControllerId = 'ppo';
let env: PongEnv;
let rng = policyRng(1);
let seed = 1;
let playing = !reducedMotion;
let fast = false;
let session = { hits: 0, misses: 0 };
const trailPts: { x: number; y: number }[] = [];
let flash = 0;

const seg = $('controllers');
for (const c of CONTROLLERS) {
  const b = document.createElement('button');
  b.type = 'button';
  b.textContent = c.label;
  b.dataset.id = c.id;
  b.setAttribute('aria-pressed', String(c.id === controller));
  b.addEventListener('click', () => choose(c.id));
  seg.append(b);
}

function choose(id: ControllerId) {
  controller = id;
  for (const b of seg.querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.id === id));
  session = { hits: 0, misses: 0 };
  newGame();
}

function newGame() {
  const cfg = policy?.file.config ?? {};
  env = new PongEnv(cfg);
  seed = 1 + Math.floor(Math.random() * 1e6); // a fresh game each time; any seed replays exactly
  env.reset(seed);
  rng = policyRng(seed);
  trailPts.length = 0;
  resize();
  updateSession();
}

function act(): number {
  // Until the policy file has loaded, keep the food in the middle.
  if (controller === 'ppo') return policy ? policy.act(env.observation()) : env.actionFor(env.cfg.height / 2);
  return POLICIES[controller](env, rng);
}

// ---------------------------------------------------------------- rendering

const canvas = $<HTMLCanvasElement>('plate');
const ctx = canvas.getContext('2d')!;
const GAP = 3; // simulation units between field and lane
const C = {
  plate: '#2a2616',
  plateLine: 'rgba(242, 194, 27, 0.10)',
  slime: [242, 194, 27] as const,
  ball: '#f3ebd3',
  oat: '#d8bc8a',
  miss: '#7f93ff',
};

function resize() {
  const c = env.cfg;
  const w = c.fieldWidth + GAP + c.laneWidth;
  const cssW = canvas.clientWidth || 900;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round((cssW * dpr * c.height) / w);
}
window.addEventListener('resize', () => env && resize());

function draw() {
  const c = env.cfg;
  const s = canvas.width / (c.fieldWidth + GAP + c.laneWidth);
  const F = c.fieldWidth * s;
  const L0 = (c.fieldWidth + GAP) * s;
  ctx.fillStyle = C.plate;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Field: a faint centre line and the paddle line.
  ctx.strokeStyle = C.plateLine;
  ctx.lineWidth = Math.max(1, s * 0.25);
  ctx.setLineDash([s * 2, s * 2]);
  ctx.beginPath();
  ctx.moveTo(F / 2, 0);
  ctx.lineTo(F / 2, canvas.height);
  ctx.stroke();
  ctx.setLineDash([]);

  // Ball with a short fading trail.
  trailPts.push({ x: env.ball.x, y: env.ball.y });
  if (trailPts.length > 10) trailPts.shift();
  trailPts.forEach((p, i) => {
    ctx.fillStyle = `rgba(243, 235, 211, ${(0.25 * (i + 1)) / trailPts.length})`;
    ctx.beginPath();
    ctx.arc(p.x * s, p.y * s, s * 0.9, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.fillStyle = C.ball;
  ctx.beginPath();
  ctx.arc(env.ball.x * s, env.ball.y * s, s * 1.3, 0, Math.PI * 2);
  ctx.fill();

  // Paddle on the field edge, brighter just after a return.
  const [r, g, b] = C.slime;
  ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${0.75 + 0.25 * flash})`;
  const ph = 2 * c.paddleHalf * s;
  roundRect(F - s * 1.6, (env.paddleY - c.paddleHalf) * s, s * 1.6, ph, s * 0.8);
  flash *= 0.9;

  // Lane: the trail as a yellow haze, agents as bright cells, food as an oat flake.
  ctx.fillStyle = '#211e11';
  ctx.fillRect(L0, 0, c.laneWidth * s, canvas.height);
  const trail = env.engine.readTrailSync();
  for (let y = 0; y < c.height; y++) {
    for (let x = 0; x < c.laneWidth; x++) {
      const v = trail[y * c.laneWidth + x];
      if (v <= 0.05) continue;
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${0.55 * (1 - Math.exp(-v * 0.04))})`;
      ctx.fillRect(L0 + x * s, y * s, s + 0.5, s + 0.5);
    }
  }
  const words = new Uint32Array(env.engine.agents.buffer);
  ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
  for (let i = 0; i < env.engine.capacity; i++) {
    if (words[i * 4 + 3] & 0x80000000) continue;
    ctx.fillRect(L0 + Math.floor(env.engine.agents[i * 4]) * s, Math.floor(env.engine.agents[i * 4 + 1]) * s, s, s);
  }
  ctx.save();
  ctx.translate(L0 + (c.laneWidth / 2) * s, env.foodY * s);
  ctx.rotate(-0.5);
  ctx.fillStyle = C.oat;
  ctx.beginPath();
  ctx.ellipse(0, 0, s * 2.6, s * 1.5, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
  // Paddle bracket on the lane, so the link between slime and paddle is visible.
  ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.8)`;
  ctx.lineWidth = Math.max(1, s * 0.35);
  ctx.strokeRect(L0 + s * 0.3, (env.paddleY - c.paddleHalf) * s, c.laneWidth * s - s * 0.6, ph);
}

function roundRect(x: number, y: number, w: number, h: number, rad: number) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, rad);
  ctx.fill();
}

// ---------------------------------------------------------------- loop and stats

function updateSession() {
  const n = session.hits + session.misses;
  const who = CONTROLLERS.find((c) => c.id === controller)!.label.toLowerCase();
  $('session').textContent = n
    ? `This session (${who}): ${Math.round((100 * session.hits) / n)}% returned, ${session.hits} of ${n} balls.`
    : `Watching: ${who}. No balls reached the paddle yet.`;
}

function tick() {
  const r = env.step(act());
  if (r.info.event === 'hit') {
    session.hits++;
    flash = 1;
    updateSession();
  } else if (r.info.event === 'miss') {
    session.misses++;
    trailPts.length = 0;
    updateSession();
  }
  if (r.truncated) {
    env.reset((seed = seed + 1));
    rng = policyRng(seed);
  }
}

function frame() {
  requestAnimationFrame(frame);
  if (!env || !playing) return;
  const n = fast ? 3 : 1;
  for (let k = 0; k < n; k++) tick();
  draw();
}

$('play').addEventListener('click', () => {
  playing = !playing;
  $('play').textContent = playing ? 'Pause' : 'Play';
});
$('speed').addEventListener('click', () => {
  fast = !fast;
  $('speed').setAttribute('aria-pressed', String(fast));
});
$('play').textContent = playing ? 'Pause' : 'Play';

// ---------------------------------------------------------------- charts (from results.json)

const SVG = 'http://www.w3.org/2000/svg';
const el = <K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>, text?: string) => {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  if (text !== undefined) e.textContent = text;
  return e;
};

/** HTML rows rather than SVG, so the labels stay readable at phone widths. */
function bars() {
  const list = document.createElement('ul');
  list.className = 'bars';
  for (const p of results.test.policies) {
    const li = document.createElement('li');
    if (p.id === 'ppo') li.className = 'is-policy';
    const pct = Math.round(100 * p.hitRate);
    li.innerHTML = `<span class="bars-label"></span><span class="bars-track"><span class="bars-fill" style="width:${pct}%"></span></span><span class="bars-value">${pct}%</span>`;
    // Same names as the controller buttons above the chart.
    li.querySelector('.bars-label')!.textContent = CONTROLLERS.find((c) => c.id === p.id)?.label ?? p.label;
    list.append(li);
  }
  $('bars').append(list);
  $('results-intro').textContent = `Share of balls returned in ${results.test.episodes} games it never saw during training.`;
}

function curve() {
  const pts = results.curve.points as [number, number][];
  if (pts.length < 2) return;
  const isRate = results.curve.metric.includes('hit rate');
  const W = 480;
  const H = 200;
  const m = { l: 44, r: 12, t: 12, b: 34 };
  const xMax = pts[pts.length - 1][0];
  const ys = pts.map((p) => p[1]);
  const yMin = isRate ? 0 : Math.min(...ys);
  const yMax = isRate ? 1 : Math.max(...ys);
  const X = (x: number) => m.l + ((W - m.l - m.r) * x) / xMax;
  const Y = (y: number) => H - m.b - ((H - m.t - m.b) * (y - yMin)) / (yMax - yMin || 1);
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Training progress: ${results.curve.metric}` });
  const ticks = isRate ? [0, 0.25, 0.5, 0.75, 1] : [yMin, (yMin + yMax) / 2, yMax];
  for (const t of ticks) {
    svg.append(el('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: 'grid' }));
    svg.append(el('text', { x: m.l - 8, y: Y(t) + 4, class: 'axis', 'text-anchor': 'end' }, isRate ? `${Math.round(t * 100)}%` : t.toFixed(0)));
  }
  const step = xMax > 4e6 ? 2e6 : 1e6;
  for (let x = 0; x <= xMax; x += step) {
    svg.append(el('text', { x: X(x), y: H - 10, class: 'axis', 'text-anchor': 'middle' }, x ? `${x / 1e6}M` : '0'));
  }
  svg.append(el('path', { d: pts.map((p, i) => `${i ? 'L' : 'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(''), class: 'line' }));
  $('curve').append(svg);
  const cap = document.createElement('figcaption');
  cap.textContent = isRate
    ? 'Share of balls returned on held-out practice games, measured while training. Steps are simulation decisions.'
    : 'Average score per training game (returns minus misses) while training.';
  $('curve').append(cap);
}

function facts() {
  const t = results.train;
  const steps = `${(t.steps / 1e6).toFixed(t.steps % 1e6 ? 1 : 0)} million`;
  $('facts').textContent =
    `Trained for ${steps} steps (${t.minutes} minutes on ${t.envs} parallel games, CPU only)` +
    (t.frameStack > 1 ? `, seeing the last ${t.frameStack} moments at once` : '') +
    `. Network: 2 hidden layers of 128 units.`;
}

bars();
curve();
facts();

// ---------------------------------------------------------------- start

newGame();
draw();
requestAnimationFrame(frame);
fetch(policyUrl)
  .then((r) => r.json())
  .then((f: PolicyFile) => {
    policy = new MlpPolicy(f);
    $('params').textContent = policy.parameters.toLocaleString('en');
    newGame();
  })
  .catch(() => {
    $('session').textContent = "The trained policy didn't load, so the hand-coded controller is steering instead.";
    choose('intercept');
  });
