import { pcg, rand01 } from './rng';
import type { ObstacleSource } from './types';

/** Convert an obstacle source to a W*H mask with 1 = wall. Opaque dark image pixels are walls. */
export function toMask(src: ObstacleSource, w: number, h: number): Uint8Array {
  if (src instanceof Uint8Array) {
    if (src.length !== w * h) throw new Error(`mask has ${src.length} cells, expected ${w * h}`);
    return src.map((v) => (v ? 1 : 0));
  }

  let data: ImageData;
  if (typeof ImageData !== 'undefined' && src instanceof ImageData && src.width === w && src.height === h) {
    data = src;
  } else {
    let img = src as CanvasImageSource;
    if (typeof ImageData !== 'undefined' && src instanceof ImageData) {
      const tmp = new OffscreenCanvas(src.width, src.height);
      tmp.getContext('2d')!.putImageData(src, 0, 0);
      img = tmp;
    }
    const oc = new OffscreenCanvas(w, h);
    const ctx = oc.getContext('2d')!;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img, 0, 0, w, h);
    data = ctx.getImageData(0, 0, w, h);
  }

  const out = new Uint8Array(w * h);
  const d = data.data;
  for (let i = 0; i < out.length; i++) {
    const lum = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
    out[i] = d[i * 4 + 3] > 127 && lum < 128 ? 1 : 0;
  }
  return out;
}

export interface Maze {
  mask: Uint8Array;
  /** Centre of the top-left cell. */
  start: { x: number; y: number };
  /** Centre of the bottom-right cell. */
  end: { x: number; y: number };
  cellSize: number;
}

/** Perfect maze (recursive backtracker) rasterised to a W*H wall mask. */
export function makeMaze(w: number, h: number, cols: number, seed = 1): Maze {
  const rows = Math.max(1, Math.round((cols * h) / w));
  const cw = w / cols;
  const ch = h / rows;
  const half = Math.max(1, Math.round(Math.min(cw, ch) * 0.12));
  const mask = new Uint8Array(w * h).fill(1);

  const carve = (x0: number, y0: number, x1: number, y1: number) => {
    const ax = Math.max(0, Math.round(x0));
    const ay = Math.max(0, Math.round(y0));
    const bx = Math.min(w, Math.round(x1));
    const by = Math.min(h, Math.round(y1));
    for (let y = ay; y < by; y++) mask.fill(0, y * w + ax, y * w + bx);
  };
  const cellRect = (c: number, r: number) => [c * cw + half, r * ch + half, (c + 1) * cw - half, (r + 1) * ch - half];

  const seen = new Uint8Array(cols * rows);
  const stack = [0];
  seen[0] = 1;
  let hsh = pcg(seed >>> 0);
  const [sx0, sy0, sx1, sy1] = cellRect(0, 0);
  carve(sx0, sy0, sx1, sy1);

  while (stack.length) {
    const cur = stack[stack.length - 1];
    const c = cur % cols;
    const r = (cur / cols) | 0;
    const next: number[] = [];
    if (c > 0 && !seen[cur - 1]) next.push(cur - 1);
    if (c < cols - 1 && !seen[cur + 1]) next.push(cur + 1);
    if (r > 0 && !seen[cur - cols]) next.push(cur - cols);
    if (r < rows - 1 && !seen[cur + cols]) next.push(cur + cols);
    if (!next.length) {
      stack.pop();
      continue;
    }
    hsh = pcg(hsh);
    const nb = next[Math.floor(rand01(hsh) * next.length)];
    seen[nb] = 1;
    stack.push(nb);
    const nc = nb % cols;
    const nr = (nb / cols) | 0;
    const [x0, y0, x1, y1] = cellRect(nc, nr);
    carve(x0, y0, x1, y1);
    // Knock out the wall between the two cells.
    if (nc !== c) {
      const xm = (Math.min(c, nc) + 1) * cw;
      carve(xm - half - 1, r * ch + half, xm + half + 1, (r + 1) * ch - half);
    } else {
      const ym = (Math.min(r, nr) + 1) * ch;
      carve(c * cw + half, ym - half - 1, (c + 1) * cw - half, ym + half + 1);
    }
  }

  return {
    mask,
    start: { x: cw / 2, y: ch / 2 },
    end: { x: (cols - 0.5) * cw, y: (rows - 0.5) * ch },
    cellSize: Math.min(cw, ch),
  };
}
