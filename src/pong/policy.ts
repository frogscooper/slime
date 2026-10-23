import type { PongConfig } from './env';

/** A trained policy exported by python/export_policy.py. */
export interface PolicyFile {
  format: 'slime-pong-mlp-v1';
  /** The full Pong config the policy was trained with. */
  config: PongConfig;
  obsSize: number;
  nActions: number;
  layers: { rows: number; cols: number; w: string; b: string; act: 'tanh' | 'relu' | 'linear' }[];
  /** Observations with PyTorch's logits and actions, to check this port against. */
  parity?: { obs: number[]; logits: number[]; action: number }[];
  meta?: Record<string, unknown>;
}

function decode(b64: string): Float32Array {
  const bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('binary');
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

/** Deterministic actor of a PPO MlpPolicy: dense layers, then the arg-max action. */
export class MlpPolicy {
  private layers: { rows: number; cols: number; w: Float32Array; b: Float32Array; act: string }[];

  constructor(readonly file: PolicyFile) {
    if (file.format !== 'slime-pong-mlp-v1') throw new Error(`unknown policy format ${file.format}`);
    this.layers = file.layers.map((l) => ({ ...l, w: decode(l.w), b: decode(l.b) }));
  }

  get parameters() {
    return this.layers.reduce((s, l) => s + l.w.length + l.b.length, 0);
  }

  logits(obs: ArrayLike<number>): Float64Array {
    let x = Float64Array.from(obs);
    for (const l of this.layers) {
      const y = new Float64Array(l.rows);
      for (let r = 0; r < l.rows; r++) {
        let s = l.b[r];
        const off = r * l.cols;
        for (let c = 0; c < l.cols; c++) s += l.w[off + c] * x[c];
        y[r] = l.act === 'tanh' ? Math.tanh(s) : l.act === 'relu' ? Math.max(0, s) : s;
      }
      x = y;
    }
    return x;
  }

  act(obs: ArrayLike<number>): number {
    const z = this.logits(obs);
    let best = 0;
    for (let i = 1; i < z.length; i++) if (z[i] > z[best]) best = i;
    return best;
  }
}
