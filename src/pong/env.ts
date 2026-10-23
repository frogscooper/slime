import { CpuEngine } from '../engine/cpu';
import { hash3, rand01, STREAM, streamKey } from '../engine/rng';
import type { SlimeParams } from '../engine/types';

/**
 * Pong where the paddle is a slime blob (model A: an RL policy steers the slime with food).
 *
 * The slime lives in a narrow vertical lane; the row where its agents are densest is the paddle.
 * The ball plays out in an abstract field of width `fieldWidth` and the same height as the lane,
 * bouncing off the top, bottom and left walls. When it reaches the right edge it is returned if it
 * is within `paddleHalf` of the paddle (+1), otherwise it is lost (-1) and a new ball is served.
 * Each action places the single food source at one of `foodBins` heights in the lane; the food
 * stays there until the next action. One action ("tick") advances `stepsPerTick` simulation steps.
 */
export interface PongConfig {
  laneWidth: number;
  height: number;
  /** Agents as a fraction of lane cells. Sparse, so a food source can gather the whole body. */
  density: number;
  fieldWidth: number;
  stepsPerTick: number;
  /** Horizontal ball speed in px per simulation step. */
  ballSpeed: number;
  /** Maximum vertical ball speed in px per simulation step. */
  maxVy: number;
  paddleHalf: number;
  foodStrength: number;
  foodRadius: number;
  foodBins: number;
  /** Bins of the agent-row histogram in the observation. */
  obsBins: number;
  episodeTicks: number;
  /** Steps with food in the middle before the first ball, so the body starts gathered. */
  warmupSteps: number;
  /** Dense reward weight: -shaping * |paddle - ball.y| / height per tick (0 = sparse only). */
  shaping: number;
  /**
   * Ablation: also observe the predicted arrival height and time. This solves the prediction part
   * of the task, leaving only control of the slime, so it shows which part is hard to learn.
   */
  obsIntercept: boolean;
  /** Observe the last `obsStack` frames, oldest first, so a feed-forward policy can see motion and lag. */
  obsStack: number;
  params: Partial<SlimeParams>;
}

export const DEFAULT_PONG: PongConfig = {
  laneWidth: 24,
  height: 96,
  density: 0.03,
  fieldWidth: 160,
  stepsPerTick: 8,
  ballSpeed: 0.75,
  maxVy: 0.75,
  paddleHalf: 7,
  foodStrength: 100,
  foodRadius: 3,
  foodBins: 16,
  obsBins: 12,
  episodeTicks: 600,
  warmupSteps: 600,
  shaping: 0,
  obsIntercept: false,
  obsStack: 1,
  params: { SA: 22.5, RA: 45, SD: 5, step: 1, deposit: 5, decay: 0.1, diffuse: 1, diffuseWindow: 3 },
};

/** Stream for ball serves, separate from the slime's own random streams. */
const PONG_STREAM = 0x27d4eb2f;
const MARGIN = 6;

export interface Ball {
  x: number;
  y: number;
  vx: number;
  vy: number;
}

export interface StepInfo {
  tick: number;
  hits: number;
  misses: number;
  /** What happened to the ball during this tick, if anything. */
  event: 'hit' | 'miss' | null;
}

export interface StepResult {
  obs: number[];
  reward: number;
  terminated: boolean;
  truncated: boolean;
  info: StepInfo;
}

export class PongEnv {
  readonly cfg: PongConfig;
  engine!: CpuEngine;
  ball: Ball = { x: 0, y: 0, vx: 0, vy: 0 };
  foodY = 0;
  paddleY = 0;
  tick = 0;
  hits = 0;
  misses = 0;
  private seed = 1;
  private serves = 0;
  private history: number[][] = [];

  constructor(cfg: Partial<PongConfig> = {}) {
    this.cfg = { ...DEFAULT_PONG, ...cfg, params: { ...DEFAULT_PONG.params, ...cfg.params } };
  }

  /** Size of one observation frame. */
  get frameSize() {
    return 7 + this.cfg.obsBins + (this.cfg.obsIntercept ? 2 : 0);
  }
  get obsSize() {
    return this.frameSize * Math.max(1, this.cfg.obsStack);
  }
  get nActions() {
    return this.cfg.foodBins;
  }

  /** Food height for an action. */
  actionY(a: number): number {
    const { height: H, foodBins: K } = this.cfg;
    const k = Math.max(0, Math.min(K - 1, Math.floor(a)));
    return MARGIN + ((H - 2 * MARGIN) * (k + 0.5)) / K;
  }

  /** Action whose food height is nearest to y. */
  actionFor(y: number): number {
    const { height: H, foodBins: K } = this.cfg;
    return Math.max(0, Math.min(K - 1, Math.floor(((y - MARGIN) / (H - 2 * MARGIN)) * K)));
  }

  reset(seed = 1): number[] {
    const c = this.cfg;
    this.seed = seed >>> 0;
    this.serves = 0;
    this.tick = 0;
    this.hits = 0;
    this.misses = 0;
    this.engine = new CpuEngine({
      width: c.laneWidth,
      height: c.height,
      agents: Math.max(1, Math.round(c.laneWidth * c.height * c.density)),
      seed: this.seed,
      spawn: 'random',
      wrap: false,
      exclusion: true,
      params: c.params,
    });
    this.placeFood(c.height / 2);
    this.engine.step(c.warmupSteps);
    this.paddleY = this.readPaddle();
    this.serve();
    const f = this.frame();
    this.history = Array.from({ length: Math.max(1, c.obsStack) }, () => f);
    return this.observation();
  }

  private placeFood(y: number) {
    const c = this.cfg;
    if (this.foodY) this.engine.addFood(c.laneWidth / 2, this.foodY, 0, c.foodRadius);
    this.foodY = y;
    this.engine.addFood(c.laneWidth / 2, y, c.foodStrength, c.foodRadius);
  }

  /** New ball from the left wall, towards the paddle, at a seeded random height and angle. */
  private serve() {
    const c = this.cfg;
    const key = streamKey(this.seed, PONG_STREAM);
    const r1 = rand01(hash3(this.serves, 0, key));
    const r2 = rand01(hash3(this.serves, 1, key));
    this.serves++;
    const sign = r2 < 0.5 ? -1 : 1;
    this.ball = {
      x: 0,
      y: MARGIN + r1 * (c.height - 2 * MARGIN),
      vx: c.ballSpeed,
      vy: sign * c.maxVy * (0.3 + 0.7 * Math.abs(2 * r2 - 1)),
    };
  }

  /** Densest row of the slime body (9-row box blur), i.e. the paddle position. */
  readPaddle(): number {
    const rows = this.engine.readAgentRowsSync().rows;
    const H = rows.length;
    let best = -1;
    let bestY = this.paddleY || H / 2;
    for (let r = 0; r < H; r++) {
      let s = 0;
      for (let k = -4; k <= 4; k++) s += rows[Math.min(H - 1, Math.max(0, r + k))];
      if (s > best) {
        best = s;
        bestY = r + 0.5;
      }
    }
    return bestY;
  }

  step(action: number): StepResult {
    const c = this.cfg;
    this.placeFood(this.actionY(action));
    let reward = 0;
    let event: StepInfo['event'] = null;
    for (let s = 0; s < c.stepsPerTick; s++) {
      this.engine.step(1);
      this.paddleY = this.readPaddle();
      const b = this.ball;
      b.x += b.vx;
      b.y += b.vy;
      if (b.y < 0) {
        b.y = -b.y;
        b.vy = -b.vy;
      } else if (b.y > c.height) {
        b.y = 2 * c.height - b.y;
        b.vy = -b.vy;
      }
      if (b.x < 0) {
        b.x = -b.x;
        b.vx = -b.vx;
      } else if (b.x >= c.fieldWidth) {
        if (Math.abs(b.y - this.paddleY) <= c.paddleHalf) {
          b.x = 2 * c.fieldWidth - b.x;
          b.vx = -b.vx;
          this.hits++;
          reward += 1;
          event = 'hit';
        } else {
          this.misses++;
          reward -= 1;
          event = 'miss';
          this.serve();
        }
      }
    }
    if (c.shaping) reward -= (c.shaping * Math.abs(this.paddleY - this.ball.y)) / c.height;
    this.tick++;
    this.history.push(this.frame());
    if (this.history.length > Math.max(1, c.obsStack)) this.history.shift();
    return {
      obs: this.observation(),
      reward,
      terminated: false,
      truncated: this.tick >= c.episodeTicks,
      info: { tick: this.tick, hits: this.hits, misses: this.misses, event },
    };
  }

  /**
   * Height at which the ball will next reach the paddle line, following bounces off the top,
   * bottom and left walls. Used by the hand-coded baseline, not given to the learner.
   */
  predictIntercept(): number {
    const { fieldWidth: F, height: H } = this.cfg;
    const b = this.ball;
    // Unfold the left-wall bounce: distance to travel horizontally before reaching x = F.
    const dx = b.vx > 0 ? F - b.x : b.x + F;
    const t = dx / Math.abs(b.vx);
    // Unfold top/bottom bounces with a triangle wave of period 2H.
    const y = b.y + b.vy * t;
    const m = ((y % (2 * H)) + 2 * H) % (2 * H);
    return m <= H ? m : 2 * H - m;
  }

  /** The current observation: the stacked frames, oldest first. */
  observation(): number[] {
    return this.history.flat();
  }

  /** One observation frame of the current state. */
  frame(): number[] {
    const c = this.cfg;
    const rows = this.engine.readAgentRowsSync();
    const bins = new Array(c.obsBins).fill(0);
    let mean = 0;
    for (let r = 0; r < rows.rows.length; r++) {
      bins[Math.min(c.obsBins - 1, Math.floor((r / rows.rows.length) * c.obsBins))] += rows.rows[r];
      mean += rows.rows[r] * (r + 0.5);
    }
    const total = rows.total || 1;
    mean /= total;
    let v = 0;
    for (let r = 0; r < rows.rows.length; r++) v += rows.rows[r] * (r + 0.5 - mean) ** 2;
    const spread = Math.sqrt(v / total);
    return [
      this.ball.x / c.fieldWidth,
      this.ball.y / c.height,
      this.ball.vx / c.ballSpeed,
      this.ball.vy / c.maxVy,
      this.paddleY / c.height,
      this.foodY / c.height,
      spread / c.height,
      ...bins.map((x) => x / total),
      ...(c.obsIntercept ? [this.predictIntercept() / c.height, this.timeToPaddle() / (2 * c.fieldWidth / c.ballSpeed)] : []),
    ];
  }

  /** Simulation steps until the ball next reaches the paddle line. */
  timeToPaddle(): number {
    const b = this.ball;
    const F = this.cfg.fieldWidth;
    return (b.vx > 0 ? F - b.x : b.x + F) / Math.abs(b.vx);
  }
}

/** Hand-coded policies, as baselines for the learner. */
export const POLICIES: Record<string, (env: PongEnv, rng: () => number) => number> = {
  /** Food stays in the middle: a parked paddle. */
  center: (env) => env.actionFor(env.cfg.height / 2),
  random: (env, rng) => Math.floor(rng() * env.nActions),
  /** Food at the ball's current height. */
  follow: (env) => env.actionFor(env.ball.y),
  /** Food at the ball's predicted arrival height. Not something the learner is given. */
  intercept: (env) => env.actionFor(env.predictIntercept()),
};

export function policyRng(seed: number): () => number {
  let i = 0;
  const key = streamKey(seed, STREAM.order ^ PONG_STREAM);
  return () => rand01(hash3(i++, 2, key));
}
