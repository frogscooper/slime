import { FOOD_RGB, ramp } from '../engine/ramp';
import { POLICIES, PongEnv, policyRng, type PongConfig } from '../pong/env';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const S = 4; // screen px per simulation px

interface ReplayEpisode {
  seed: number;
  hits: number;
  misses: number;
  actions: number[];
}
interface ReplayFile {
  policy: string;
  config: PongConfig;
  episodes: ReplayEpisode[];
}

const canvas = $<HTMLCanvasElement>('view');
const ctx = canvas.getContext('2d')!;
let env: PongEnv;
let rng = policyRng(1);
let replay: ReplayFile | null = null;
let episode: ReplayEpisode | null = null;
let paused = false;
let done = false;
let laneImage: ImageData;

function start() {
  const policy = $<HTMLSelectElement>('policy').value;
  if (policy === 'replay') {
    if (!replay) {
      $('stats').textContent = 'Choose a replay file written by python/evaluate.py.';
      return;
    }
    episode = replay.episodes[Number($<HTMLSelectElement>('episode').value) || 0];
    env = new PongEnv(replay.config);
    env.reset(episode.seed);
  } else {
    episode = null;
    env = new PongEnv();
    const seed = Number($<HTMLInputElement>('seed').value) || 1;
    env.reset(seed);
    rng = policyRng(seed);
  }
  const c = env.cfg;
  canvas.width = (c.fieldWidth + c.laneWidth) * S;
  canvas.height = c.height * S;
  laneImage = new ImageData(c.laneWidth, c.height);
  done = false;
  draw();
}

function tick() {
  if (done) return;
  let action: number;
  if (episode) {
    if (env.tick >= episode.actions.length) {
      done = true;
      return;
    }
    action = episode.actions[env.tick];
  } else {
    action = POLICIES[$<HTMLSelectElement>('policy').value](env, rng);
  }
  done = env.step(action).truncated;
}

function draw() {
  const c = env.cfg;
  const F = c.fieldWidth * S;
  // Field
  ctx.fillStyle = '#05060a';
  ctx.fillRect(0, 0, F, canvas.height);
  ctx.strokeStyle = '#262a33';
  ctx.setLineDash([6, 6]);
  ctx.beginPath();
  ctx.moveTo(F / 2, 0);
  ctx.lineTo(F / 2, canvas.height);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = '#e8c547';
  ctx.fillRect(F - 6, (env.paddleY - c.paddleHalf) * S, 6, 2 * c.paddleHalf * S);
  ctx.fillStyle = '#ffffff';
  ctx.beginPath();
  ctx.arc(env.ball.x * S, env.ball.y * S, 5, 0, Math.PI * 2);
  ctx.fill();

  // Lane: trail through the colour ramp, food tinted, agents as white pixels.
  const trail = env.engine.readTrailSync();
  const px = laneImage.data;
  for (let i = 0; i < trail.length; i++) {
    const [r, g, b] = ramp(1 - Math.exp(-trail[i] * 0.02));
    px[i * 4] = r * 160;
    px[i * 4 + 1] = g * 160;
    px[i * 4 + 2] = b * 160;
    px[i * 4 + 3] = 255;
  }
  const words = new Uint32Array(env.engine.agents.buffer);
  for (let i = 0; i < env.engine.capacity; i++) {
    if (words[i * 4 + 3] & 0x80000000) continue;
    const j = (Math.floor(env.engine.agents[i * 4 + 1]) * c.laneWidth + Math.floor(env.engine.agents[i * 4])) * 4;
    px[j] = px[j + 1] = px[j + 2] = 255;
  }
  const off = new OffscreenCanvas(c.laneWidth, c.height);
  off.getContext('2d')!.putImageData(laneImage, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, F, 0, c.laneWidth * S, c.height * S);
  ctx.strokeStyle = `rgb(${FOOD_RGB.map((v) => v * 255).join(',')})`;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(F + (c.laneWidth / 2) * S, env.foodY * S, c.foodRadius * S, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fillStyle = 'rgba(232, 197, 71, 0.35)';
  ctx.fillRect(F, (env.paddleY - c.paddleHalf) * S, c.laneWidth * S, 2 * c.paddleHalf * S);

  const total = env.hits + env.misses;
  let text =
    `tick ${env.tick}/${c.episodeTicks}  hits ${env.hits}  misses ${env.misses}\n` +
    `hit rate ${total ? ((100 * env.hits) / total).toFixed(0) : '–'}%`;
  if (episode) {
    text += `\nreplay of ${replay!.policy}, seed ${episode.seed}`;
    if (done) {
      const ok = env.hits === episode.hits && env.misses === episode.misses;
      text += ok ? '\nreplay verified: matches the recorded score' : `\nreplay MISMATCH: recorded ${episode.hits}/${episode.misses}`;
    }
  }
  $('stats').textContent = text;
}

function loop() {
  requestAnimationFrame(loop);
  if (!env || paused || done) return;
  const n = Number($<HTMLInputElement>('speed').value);
  for (let k = 0; k < n && !done; k++) tick();
  draw();
}

$<HTMLSelectElement>('policy').addEventListener('change', () => {
  const isReplay = $<HTMLSelectElement>('policy').value === 'replay';
  $('fileRow').hidden = !isReplay;
  $('episodeRow').hidden = !isReplay || !replay;
  start();
});
$<HTMLInputElement>('file').addEventListener('change', async () => {
  const f = $<HTMLInputElement>('file').files?.[0];
  if (f) loadReplay(JSON.parse(await f.text()) as ReplayFile);
});

function loadReplay(r: ReplayFile) {
  replay = r;
  $<HTMLSelectElement>('policy').value = 'replay';
  $('fileRow').hidden = false;
  const sel = $<HTMLSelectElement>('episode');
  sel.replaceChildren(
    ...replay.episodes.map((e, i) => new Option(`seed ${e.seed}: ${e.hits} hits / ${e.misses} misses`, String(i))),
  );
  $('episodeRow').hidden = false;
  start();
}
$('episode').addEventListener('change', start);
$('seed').addEventListener('change', start);
$('restart').addEventListener('click', start);
$('pause').addEventListener('click', () => {
  paused = !paused;
  $('pause').textContent = paused ? 'Resume' : 'Pause';
});
$<HTMLInputElement>('speed').addEventListener('input', () => {
  $<HTMLOutputElement>('speedOut').value = $<HTMLInputElement>('speed').value;
});

// ?replay=/runs/pong-ppo/replay-ppo.json loads a replay served by the dev server.
const replayUrl = new URLSearchParams(location.search).get('replay');
if (replayUrl) {
  void fetch(replayUrl)
    .then((r) => r.json())
    .then((r: ReplayFile) => loadReplay(r))
    .catch((e) => ($('stats').textContent = `Could not load ${replayUrl}: ${e}`));
} else {
  start();
}
requestAnimationFrame(loop);

// Console access for debugging.
(window as unknown as { pong: object }).pong = {
  get env() {
    return env;
  },
  tick,
  draw,
};
