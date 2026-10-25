import '@fontsource-variable/anybody/wdth.css';
import '@fontsource/atkinson-hyperlegible/400.css';
import '@fontsource/atkinson-hyperlegible/700.css';
import './style.css';
import './battle.css';

import battlesUrl from '../models/slime-showdown/battles.json?url';
import results from '../models/slime-showdown/results.json';
import { SlimeBrain, type BrainConfig } from '../src/brain/slime-brain';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

interface DecisionRec {
  turn: number;
  labels: string[];
  legal: boolean[];
  strengths: number[];
  choice: number;
  policyChoice: number;
  counts: number[];
}
interface BattleRec {
  seed: number;
  opponent: string;
  decisions: DecisionRec[];
  won: boolean;
  log: Record<string, string[]>;
  player: string;
}
interface BattleSet {
  id: string;
  label: string;
  /** "network": a trained network sets the food. "evolved": the evolved slime's fixed senses do. */
  kind: 'network' | 'evolved';
  brain: BrainConfig;
  battles: BattleRec[];
}
interface BattlesFile {
  sets: BattleSet[];
}

let file: BattlesFile;
let set: BattleSet;
let battle: BattleRec;
let walls: Uint8Array | null = null;
let brain: SlimeBrain;
let k = 0; // decision index
let stepped = 0; // slime steps taken in this decision
let pause = 0; // frames left showing the outcome
let chosen: number | null = null;
let mismatches = 0;
let playing = !reducedMotion;
let fast = false;

const canvas = $<HTMLCanvasElement>('arena');
const ctx = canvas.getContext('2d')!;
const C = {
  plate: '#2a2616',
  slime: [242, 194, 27] as const,
  oat: '#d8bc8a',
  site: 'rgba(220, 227, 211, 0.55)',
  siteOff: 'rgba(220, 227, 211, 0.15)',
  label: '#e9e4d2',
  labelOff: 'rgba(233, 228, 210, 0.35)',
  want: '#7f93ff',
};

// ---------------------------------------------------------------- battle log, in words

function readable(line: string, me: string): string | null {
  const p = line.split('|');
  const who = (s = '') => (s.startsWith(me) ? 'Slime' : 'Opponent');
  const name = (s = '') => s.split(': ')[1] ?? s;
  const hp = (s = '') => {
    if (s.includes('fnt')) return 'fainted';
    const [a, b] = s.split(' ')[0].split('/').map(Number);
    return b ? `${Math.round((100 * a) / b)}%` : s;
  };
  switch (p[1]) {
    case 'switch':
    case 'drag':
      return `${who(p[2])} sent out ${name(p[2])}`;
    case 'move':
      return `${who(p[2])}'s ${name(p[2])} used ${p[3]}`;
    case '-damage':
      return p[3]?.includes('fnt') ? null : `${name(p[2])} is down to ${hp(p[3])}`;
    case '-heal':
      return `${name(p[2])} healed to ${hp(p[3])}`;
    case '-supereffective':
      return "It's super effective";
    case '-resisted':
      return "It's not very effective";
    case '-immune':
      return `It doesn't affect ${name(p[2])}`;
    case '-crit':
      return 'A critical hit';
    case '-terastallize':
      return `${name(p[2])} terastallized into ${p[3]}`;
    case 'faint':
      return `${who(p[2])}'s ${name(p[2])} fainted`;
    default:
      return null;
  }
}

// ---------------------------------------------------------------- drawing

function resize() {
  const css = canvas.clientWidth || 480;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = canvas.height = Math.round(css * dpr);
  draw();
}
window.addEventListener('resize', resize);

function draw() {
  if (!brain) return;
  const n = brain.cfg.size;
  const pad = 0.24; // room around the arena for labels
  const s = canvas.width / (n * (1 + 2 * pad));
  const o = n * pad * s;
  const [r, g, b] = C.slime;
  ctx.fillStyle = C.plate;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const trail = brain.engine.readTrailSync();
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const v = trail[y * n + x];
      if (v <= 0.05) continue;
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${0.5 * (1 - Math.exp(-v * 0.03))})`;
      ctx.fillRect(o + x * s, o + y * s, s + 0.5, s + 0.5);
    }
  }
  // The evolved slime's inner wall, gates and all.
  if (walls) {
    ctx.fillStyle = 'rgba(220, 227, 211, 0.4)';
    for (let i = 0; i < walls.length; i++) if (walls[i]) ctx.fillRect(o + (i % n) * s, o + Math.floor(i / n) * s, s, s);
  }
  ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
  const f = brain.engine.agents;
  for (let i = 0; i < brain.engine.capacity; i++) ctx.fillRect(o + Math.floor(f[i * 4]) * s, o + Math.floor(f[i * 4 + 1]) * s, s, s);

  const d = battle.decisions[k];
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = `${Math.max(11, Math.round(canvas.width / 38))}px "Atkinson Hyperlegible", system-ui, sans-serif`;
  brain.siteXY.forEach(([sx, sy], i) => {
    const legal = d?.legal[i];
    const cx = o + sx * s;
    const cy = o + sy * s;
    // Food: an oat flake sized by how much the network wants this option.
    const want = legal ? d.strengths[i] : 0;
    if (want > 0.02) {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(-0.5);
      ctx.fillStyle = C.oat;
      ctx.beginPath();
      ctx.ellipse(0, 0, s * (1 + 3 * want), s * (0.6 + 1.8 * want), 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
    ctx.lineWidth = Math.max(1, s * 0.35);
    ctx.strokeStyle = legal ? C.site : C.siteOff;
    ctx.setLineDash(legal ? [] : [s, s]);
    ctx.beginPath();
    ctx.arc(cx, cy, brain.cfg.countRadius * s, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
    if (chosen === i) {
      ctx.lineWidth = Math.max(2.5, s * 1.1);
      ctx.strokeStyle = `rgb(${r}, ${g}, ${b})`;
      ctx.beginPath();
      ctx.arc(cx, cy, (brain.cfg.countRadius + 1.6) * s, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (chosen !== null && d && d.policyChoice === i && d.policyChoice !== chosen) {
      ctx.lineWidth = Math.max(1.5, s * 0.6);
      ctx.strokeStyle = C.want;
      ctx.setLineDash([s * 1.2, s * 0.8]);
      ctx.beginPath();
      ctx.arc(cx, cy, (brain.cfg.countRadius + 1.6) * s, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    // Label outside the ring.
    const ax = sx - n / 2;
    const ay = sy - n / 2;
    const len = Math.hypot(ax, ay) || 1;
    const lx = o + (n / 2 + (ax / len) * (len + brain.cfg.countRadius + 6)) * s;
    const ly = o + (n / 2 + (ay / len) * (len + brain.cfg.countRadius + 6)) * s;
    ctx.fillStyle = legal ? C.label : C.labelOff;
    const text = d?.labels[i] || (i < 6 ? `Slot ${i + 1}` : `Move ${i - 5}`);
    ctx.fillText(text.length > 14 ? `${text.slice(0, 13)}…` : text, lx, ly);
  });
}

// ---------------------------------------------------------------- replay

/** An option in words: switches name the team member, moves name the move. */
function option(d: DecisionRec, i: number): string {
  const label = d.labels[i] || (i < 6 ? `team member ${i + 1}` : `move ${i - 5}`);
  return i < 6 ? `switching to ${label}` : label;
}

function chooseSet(id: string) {
  set = file.sets.find((x) => x.id === id) ?? file.sets[0];
  for (const b of $('sets').querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.id === set.id));
  const opponentNames: Record<string, string> = {
    random: 'a random player',
    maxpower: 'the strongest-move bot',
    heuristics: "poke-env's heuristic bot",
  };
  const opp = set.battles[0]?.opponent;
  $('battlesLegend').textContent = `Recorded battles against ${opponentNames[opp] ?? opp}`;
  const seg = $('battles');
  seg.replaceChildren(
    ...set.battles.map((bt, i) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.dataset.i = String(i);
      btn.textContent = `Battle ${i + 1}: ${bt.won ? 'won' : 'lost'}`;
      btn.addEventListener('click', () => startBattle(i));
      return btn;
    }),
  );
  startBattle(Math.max(0, set.battles.findIndex((bt) => bt.won)));
}

function startBattle(i: number) {
  battle = set.battles[i];
  brain = new SlimeBrain(set.brain);
  walls = brain.walls();
  brain.reset(battle.seed);
  k = 0;
  mismatches = 0;
  beginDecision();
  for (const b of $('battles').querySelectorAll('button')) b.setAttribute('aria-pressed', String(Number(b.dataset.i) === i));
  resize();
}

function beginDecision() {
  const d = battle.decisions[k];
  if (!d) return;
  brain.feed(d.strengths, d.legal);
  stepped = 0;
  chosen = null;
  pause = 0;
  $('turnHead').textContent = `Turn ${d.turn}: decision ${k + 1} of ${battle.decisions.length}`;
  // Who sets the food: a trained network, or the evolved slime's own senses.
  const lead = set.kind === 'evolved' ? 'Its senses favour' : 'The network is feeding';
  $('verdict').textContent = `${lead} ${option(d, d.policyChoice)} most. The slime is moving…`;
  $('turnLog').replaceChildren();
}

function finishDecision() {
  const d = battle.decisions[k];
  const res = brain.choose(d.strengths, d.legal);
  chosen = res.choice;
  if (res.choice !== d.choice) mismatches++;
  const wanted = option(d, d.policyChoice);
  const got = option(d, res.choice);
  const who = set.kind === 'evolved' ? 'Its senses favoured' : 'The network wanted';
  $('verdict').textContent =
    res.choice === d.policyChoice ? `${who} ${wanted}, and the slime went with it.` : `${who} ${wanted}. The slime chose ${got} instead.`;
  const lines = (battle.log[String(d.turn)] ?? []).map((l) => readable(l, battle.player)).filter((l): l is string => !!l);
  $('turnLog').replaceChildren(
    ...lines.slice(0, 8).map((t) => {
      const li = document.createElement('li');
      li.textContent = t;
      return li;
    }),
  );
  pause = fast ? 30 : 90;
}

function frame() {
  requestAnimationFrame(frame);
  if (!brain || !playing || k >= battle.decisions.length) return;
  if (chosen === null) {
    const n = fast ? 6 : 2;
    const take = Math.min(n, brain.cfg.stepsPerDecision - stepped);
    brain.engine.step(take);
    stepped += take;
    if (stepped >= brain.cfg.stepsPerDecision) finishDecision();
  } else if (--pause <= 0) {
    k++;
    if (k < battle.decisions.length) beginDecision();
    else showResult();
  }
  draw();
}

function showResult() {
  $('turnHead').textContent = battle.won ? 'The slime won this battle.' : 'The slime lost this battle.';
  $('verdict').textContent = `${battle.decisions.length} decisions${mismatches ? `, ${mismatches} replayed differently` : ''}.`;
  $('status').textContent = 'Pick another battle to watch.';
}

// ---------------------------------------------------------------- results table

function winTable() {
  const r = results as unknown as {
    battles: number;
    opponents: { id: string; label: string }[];
    columns: { id: string; label: string }[];
    rates: Record<string, Record<string, number>>;
    overrideRate: number;
    evolvedOverrideRate: number | null;
  };
  const head = `<thead><tr><th scope="col">Opponent</th>${r.columns.map((c) => `<th scope="col">${c.label}</th>`).join('')}</tr></thead>`;
  const body = r.opponents
    .map((o) => `<tr><th scope="row">${o.label}</th>${r.columns.map((c) => `<td>${Math.round(100 * (r.rates[c.id]?.[o.id] ?? NaN))}%</td>`).join('')}</tr>`)
    .join('');
  $('winrates').innerHTML = head + `<tbody>${body}</tbody>`;
  $('results-intro').textContent = `Win rate over ${r.battles} games against each opponent.`;
  $('results-note').textContent =
    `In these games the slime overrode the network's favourite option on ${Math.round(100 * r.overrideRate)}% of decisions` +
    (r.evolvedOverrideRate != null ? `, and the evolved slime overrode its own senses on ${Math.round(100 * r.evolvedOverrideRate)}%.` : '.');
}

// ---------------------------------------------------------------- controls and start

$('play').addEventListener('click', () => {
  playing = !playing;
  $('play').textContent = playing ? 'Pause' : 'Play';
});
$('speed').addEventListener('click', () => {
  fast = !fast;
  $('speed').setAttribute('aria-pressed', String(fast));
});
$('play').textContent = playing ? 'Pause' : 'Play';

winTable();
fetch(battlesUrl)
  .then((res) => res.json())
  .then((f: BattlesFile) => {
    file = f;
    $('sets').replaceChildren(
      ...f.sets.map((x) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.dataset.id = x.id;
        btn.textContent = x.label;
        btn.addEventListener('click', () => chooseSet(x.id));
        return btn;
      }),
    );
    chooseSet(f.sets[0].id);
    requestAnimationFrame(frame);
  })
  .catch(() => {
    $('turnHead').textContent = "The recorded battles didn't load. Reload the page to try again.";
  });
