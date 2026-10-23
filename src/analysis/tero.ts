import { hash3, pcg, rand01, STREAM, streamKey } from '../engine/rng';
import type { FlowGraph } from './flow';

/**
 * Tero's current-reinforcement Physarum solver (Tero, Kobayashi & Nakagaki 2007; Tero et al. 2010).
 *
 * Each edge is a tube with conductivity D and length L. Per iteration a flux I0 enters at a source
 * terminal and leaves through the sink terminal(s). Kirchhoff's law gives the node pressures
 *   sum_j D_ij / L_ij (p_i - p_j) = b_i
 * the edge flux is Q_ij = D_ij / L_ij (p_i - p_j), and tubes adapt by explicit Euler:
 *   dD/dt = f(|Q|) - D.
 * f(Q) = |Q|^mu ('power', 2007 maze paper, mu = 1) or |Q|^mu / (1 + |Q|^mu) ('sigmoid', 2010 rail paper).
 * Deterministic for a given seed.
 *
 * Note: with mu = 1 equal-length routes are neutral, so on a lattice (where many staircase paths
 * share the shortest Manhattan length) the result is a band of shortest paths. mu > 1 makes the
 * competition winner-take-all and leaves a single path.
 */
export interface TeroOptions {
  /** Food-source node ids. At least two. */
  terminals: number[];
  /** Total flux per iteration. Default 1. */
  I0?: number;
  response?: 'power' | 'sigmoid';
  /** Exponent of f. Default 1 for 'power', 1.8 for 'sigmoid'. */
  mu?: number;
  /** Euler time step. Default 0.5. */
  dt?: number;
  /** Initial conductivity of every edge. Default 1, plus a little seeded noise. */
  D0?: number;
  /**
   * 'fixed': terminals[0] is the source and the rest share the outflow (2007).
   * 'random-source': each iteration picks a random source and all other terminals are sinks (2010).
   */
  mode?: 'fixed' | 'random-source';
  seed?: number;
}

export class TeroSolver {
  /** Conductivity per edge. */
  readonly D: Float64Array;
  /** Signed flux per edge (a -> b positive) from the latest iteration. */
  readonly Q: Float64Array;
  /** Node pressures from the latest iteration. */
  readonly p: Float64Array;
  iteration = 0;
  /** CG iterations used by the latest solve. */
  lastSolveIters = 0;

  private I0: number;
  private mu: number;
  private dt: number;
  private sigmoid: boolean;
  private mode: 'fixed' | 'random-source';
  private seed: number;
  private terminals: number[];
  // CG scratch
  private w: Float64Array;
  private bvec: Float64Array;
  private r: Float64Array;
  private z: Float64Array;
  private d: Float64Array;
  private Ad: Float64Array;
  private diag: Float64Array;

  constructor(
    readonly graph: FlowGraph,
    opts: TeroOptions,
  ) {
    if (opts.terminals.length < 2) throw new Error('Tero solver needs at least two terminals');
    for (const t of opts.terminals) if (t < 0 || t >= graph.n) throw new Error(`terminal ${t} out of range`);
    this.terminals = opts.terminals.slice();
    this.I0 = opts.I0 ?? 1;
    this.sigmoid = opts.response === 'sigmoid';
    this.mu = opts.mu ?? (this.sigmoid ? 1.8 : 1);
    this.dt = opts.dt ?? 0.5;
    this.mode = opts.mode ?? 'fixed';
    this.seed = (opts.seed ?? 1) >>> 0;
    const m = graph.a.length;
    const n = graph.n;
    this.D = new Float64Array(m);
    let h = hash3(0, 0, streamKey(this.seed, STREAM.tero));
    const D0 = opts.D0 ?? 1;
    // Tiny noise breaks the symmetry between equal-length routes.
    for (let e = 0; e < m; e++) this.D[e] = D0 * (1 + 0.01 * (rand01((h = pcg(h))) - 0.5));
    this.Q = new Float64Array(m);
    this.p = new Float64Array(n);
    this.w = new Float64Array(m);
    this.bvec = new Float64Array(n);
    this.r = new Float64Array(n);
    this.z = new Float64Array(n);
    this.d = new Float64Array(n);
    this.Ad = new Float64Array(n);
    this.diag = new Float64Array(n);
  }

  private f(q: number): number {
    const a = Math.abs(q) ** this.mu;
    return this.sigmoid ? a / (1 + a) : a;
  }

  /** y = (L + eps I) x, with the grounded node pinned to zero. */
  private matvec(x: Float64Array, y: Float64Array, eps: number, ground: number) {
    const { a, b } = this.graph;
    const w = this.w;
    for (let i = 0; i < y.length; i++) y[i] = eps * x[i];
    for (let e = 0; e < w.length; e++) {
      const f = w[e] * (x[a[e]] - x[b[e]]);
      y[a[e]] += f;
      y[b[e]] -= f;
    }
    y[ground] = 0;
  }

  /** Jacobi-preconditioned conjugate gradient, warm-started from the current pressures. */
  private solve(ground: number) {
    const { n } = this.graph;
    const { a, b } = this.graph;
    const { w, bvec: rhs, r, z, d, Ad, diag, p } = this;
    let maxW = 0;
    for (let e = 0; e < w.length; e++) maxW = Math.max(maxW, w[e]);
    const eps = 1e-12 * maxW + 1e-300;
    diag.fill(eps);
    for (let e = 0; e < w.length; e++) {
      diag[a[e]] += w[e];
      diag[b[e]] += w[e];
    }
    p[ground] = 0;
    this.matvec(p, Ad, eps, ground);
    let bnorm = 0;
    for (let i = 0; i < n; i++) {
      r[i] = i === ground ? 0 : rhs[i] - Ad[i];
      bnorm += rhs[i] * rhs[i];
    }
    bnorm = Math.sqrt(bnorm) || 1;
    let rz = 0;
    for (let i = 0; i < n; i++) {
      z[i] = r[i] / diag[i];
      d[i] = z[i];
      rz += r[i] * z[i];
    }
    const maxIter = Math.max(50, 4 * n);
    let it = 0;
    for (; it < maxIter; it++) {
      let rr = 0;
      for (let i = 0; i < n; i++) rr += r[i] * r[i];
      if (Math.sqrt(rr) <= 1e-10 * bnorm) break;
      this.matvec(d, Ad, eps, ground);
      let dAd = 0;
      for (let i = 0; i < n; i++) dAd += d[i] * Ad[i];
      if (dAd <= 0) break;
      const alpha = rz / dAd;
      for (let i = 0; i < n; i++) {
        p[i] += alpha * d[i];
        r[i] -= alpha * Ad[i];
      }
      let rzNew = 0;
      for (let i = 0; i < n; i++) {
        z[i] = r[i] / diag[i];
        rzNew += r[i] * z[i];
      }
      const beta = rzNew / rz;
      rz = rzNew;
      for (let i = 0; i < n; i++) d[i] = z[i] + beta * d[i];
    }
    this.lastSolveIters = it;
  }

  step(n = 1) {
    const g = this.graph;
    const T = this.terminals;
    for (let k = 0; k < n; k++) {
      const src =
        this.mode === 'random-source'
          ? T[Math.floor(rand01(hash3(this.iteration, 1, streamKey(this.seed, STREAM.tero))) * T.length)]
          : T[0];
      this.bvec.fill(0);
      this.bvec[src] = this.I0;
      const sinks = T.filter((t) => t !== src);
      for (const t of sinks) this.bvec[t] -= this.I0 / sinks.length;
      for (let e = 0; e < this.w.length; e++) this.w[e] = this.D[e] / g.length[e];

      this.solve(sinks[0]);

      for (let e = 0; e < this.w.length; e++) {
        const q = this.w[e] * (this.p[g.a[e]] - this.p[g.b[e]]);
        this.Q[e] = q;
        this.D[e] = Math.max(0, this.D[e] + this.dt * (this.f(q) - this.D[e]));
      }
      this.iteration++;
    }
  }

  /** Edges whose conductivity exceeds `threshold` (absolute). */
  kept(threshold = 1e-3): boolean[] {
    return Array.from(this.D, (d) => d > threshold);
  }
}
