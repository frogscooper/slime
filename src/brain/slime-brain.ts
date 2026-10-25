import { CpuEngine } from '../engine/cpu';
import type { SlimeParams } from '../engine/types';

/**
 * A slime that makes decisions. Choices sit on a ring of food sites around a big slime; each
 * decision feeds the sites by how strongly a policy wants them, runs the slime for a while, and
 * picks the legal site with the most slime agents near it. The slime persists between decisions,
 * so its earlier choices pull on later ones.
 */
export interface BrainConfig {
  size: number;
  /** Agents as a fraction of cells. */
  density: number;
  sites: number;
  /** Ring radius as a fraction of the arena size. */
  ring: number;
  /** Food disc radius at each site. */
  foodRadius: number;
  /** Food strength for a site the policy wants with strength 1. */
  foodMax: number;
  /** Agents within this radius of a site count as choosing it. */
  countRadius: number;
  stepsPerDecision: number;
  warmupSteps: number;
  params: Partial<SlimeParams>;
  /**
   * Optional inner wall: a 2-px ring at this radius (fraction of the arena size, 0 = no wall)
   * between the slime's core and the sites, with one gate per site.
   */
  wallRadius?: number;
  /** Gate width in px for each site (0 = closed). */
  gates?: number[];
}

/**
 * Tuned so the slime follows a policy's clear wish 93% of the time overall and 80% on the first
 * decision after the wish changes: the rest is the slime's own inertia (see README).
 */
export const DEFAULT_BRAIN: BrainConfig = {
  size: 96,
  density: 0.05,
  sites: 10,
  ring: 0.36,
  foodRadius: 3,
  foodMax: 150,
  countRadius: 7,
  stepsPerDecision: 100,
  warmupSteps: 300,
  params: { SA: 45, RA: 45, SD: 9, step: 1, deposit: 5, decay: 0.1, diffuse: 1, diffuseWindow: 3 },
};

export interface Decision {
  choice: number;
  /** Agents near each site after this decision's steps. */
  counts: number[];
  /** No legal site had any slime: the choice fell back to the strongest feeding. */
  undecided: boolean;
}

export class SlimeBrain {
  readonly cfg: BrainConfig;
  engine!: CpuEngine;
  readonly siteXY: [number, number][];
  decisions = 0;

  constructor(cfg: Partial<BrainConfig> = {}) {
    this.cfg = { ...DEFAULT_BRAIN, ...cfg, params: { ...DEFAULT_BRAIN.params, ...cfg.params } };
    const { size, sites, ring } = this.cfg;
    this.siteXY = Array.from({ length: sites }, (_, i) => {
      const a = -Math.PI / 2 + (2 * Math.PI * i) / sites;
      return [size / 2 + ring * size * Math.cos(a), size / 2 + ring * size * Math.sin(a)] as [number, number];
    });
  }

  reset(seed = 1) {
    const c = this.cfg;
    this.engine = new CpuEngine({
      width: c.size,
      height: c.size,
      agents: Math.round(c.size * c.size * c.density),
      seed,
      spawn: 'random',
      wrap: false,
      exclusion: true,
      params: c.params,
    });
    const walls = this.walls();
    if (walls) {
      this.engine.setObstacles(walls);
      this.engine.reset(); // spawn outside the wall
    }
    this.engine.step(c.warmupSteps);
    this.decisions = 0;
  }

  /** The inner wall with its gates, or null when there is none. */
  walls(): Uint8Array | null {
    const { size: n, wallRadius = 0, gates = [] } = this.cfg;
    if (wallRadius <= 0) return null;
    const R = wallRadius * n;
    const mask = new Uint8Array(n * n);
    const angles = this.siteXY.map(([x, y]) => Math.atan2(y - n / 2, x - n / 2));
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const dx = x + 0.5 - n / 2;
        const dy = y + 0.5 - n / 2;
        if (Math.abs(Math.hypot(dx, dy) - R) > 1) continue;
        const a = Math.atan2(dy, dx);
        let open = false;
        angles.forEach((sa, i) => {
          let d = Math.abs(a - sa);
          if (d > Math.PI) d = 2 * Math.PI - d;
          if (d * R < (gates[i] ?? 0) / 2) open = true;
        });
        if (!open) mask[y * n + x] = 1;
      }
    }
    return mask;
  }

  /** Agents within countRadius of each site. */
  counts(): number[] {
    const { countRadius: r } = this.cfg;
    const out = new Array(this.cfg.sites).fill(0);
    const f = this.engine.agents;
    const words = new Uint32Array(f.buffer);
    for (let i = 0; i < this.engine.capacity; i++) {
      if (words[i * 4 + 3] & 0x80000000) continue;
      const x = f[i * 4];
      const y = f[i * 4 + 1];
      for (let s = 0; s < this.siteXY.length; s++) {
        const dx = x - this.siteXY[s][0];
        const dy = y - this.siteXY[s][1];
        if (dx * dx + dy * dy <= r * r) out[s]++;
      }
    }
    return out;
  }

  decide(strengths: number[], legal: boolean[]): Decision {
    this.feed(strengths, legal);
    this.engine.step(this.cfg.stepsPerDecision);
    return this.choose(strengths, legal);
  }

  /** First half of a decision: set each site's food from the policy's strengths. */
  feed(strengths: number[], legal: boolean[]) {
    const c = this.cfg;
    for (let s = 0; s < c.sites; s++) {
      const want = legal[s] ? Math.min(1, Math.max(0, strengths[s] ?? 0)) : 0;
      this.engine.addFood(this.siteXY[s][0], this.siteXY[s][1], want * c.foodMax, c.foodRadius);
    }
  }

  /** Second half, after stepsPerDecision steps: the legal site with the most slime wins. */
  choose(strengths: number[], legal: boolean[]): Decision {
    const c = this.cfg;
    this.decisions++;
    const counts = this.counts();
    let choice = -1;
    for (let s = 0; s < c.sites; s++) if (legal[s] && (choice < 0 || counts[s] > counts[choice])) choice = s;
    const undecided = choice < 0 || counts[choice] === 0;
    if (undecided) {
      choice = -1;
      for (let s = 0; s < c.sites; s++) if (legal[s] && (choice < 0 || strengths[s] > strengths[choice])) choice = s;
    }
    return { choice, counts, undecided };
  }
}
