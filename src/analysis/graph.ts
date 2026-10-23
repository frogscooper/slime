/**
 * Trail map -> network graph: threshold, remove specks, Zhang-Suen thinning, then trace the
 * skeleton into nodes (ends, junctions) and edges (pixel paths between them).
 * The map is treated as non-wrapping: the outer 1-px border is cleared before thinning.
 */

export interface GraphNode {
  x: number;
  y: number;
  /** Number of edge ends at this node (a self-loop counts twice). */
  degree: number;
  /** 'loop' marks a node inserted to anchor a closed cycle that had no junctions. */
  kind: 'end' | 'junction' | 'loop';
}

export interface GraphEdge {
  a: number;
  b: number;
  /** Path length in pixels (1 per axial step, √2 per diagonal step). */
  length: number;
  /** Mean trail value along the path; a rough proxy for tube thickness. */
  meanTrail: number;
  /** Interior skeleton cells (row-major indices) from a to b. */
  path: number[];
}

export interface TrailGraph {
  width: number;
  height: number;
  threshold: number;
  nodes: GraphNode[];
  edges: GraphEdge[];
  /** Thresholded, cleaned mask. */
  mask: Uint8Array;
  skeleton: Uint8Array;
}

export interface ExtractOptions {
  /** Absolute trail threshold. Default: Otsu's method on log(1 + trail). */
  threshold?: number;
  /** Mask components smaller than this many pixels are dropped. Default 20. */
  minArea?: number;
  /** Dead-end branches shorter than this many pixels are pruned. Default 6. */
  minSpur?: number;
}

/**
 * Otsu threshold over a 256-bin histogram. Trail maps are heavy-tailed (agents pile up at hot
 * spots), so by default the histogram is taken over log(1 + v) and the result mapped back.
 */
export function otsuThreshold(v: Float32Array, log = true): number {
  const tf = log ? Math.log1p : (x: number) => x;
  let max = 0;
  for (const x of v) if (x > max) max = x;
  if (max <= 0) return Infinity;
  const tmax = tf(max);
  const bins = 256;
  const hist = new Float64Array(bins);
  for (const x of v) hist[Math.min(bins - 1, Math.floor((tf(Math.max(0, x)) / tmax) * bins))]++;
  const total = v.length;
  let sumAll = 0;
  for (let i = 0; i < bins; i++) sumAll += i * hist[i];
  let wB = 0;
  let sumB = 0;
  let best = 0;
  let bestT = 0;
  for (let t = 0; t < bins; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const between = wB * wF * (mB - mF) ** 2;
    if (between > best) {
      best = between;
      bestT = t;
    }
  }
  const t = ((bestT + 1) / bins) * tmax;
  return log ? Math.expm1(t) : t;
}

function removeSmall(mask: Uint8Array, w: number, h: number, minArea: number) {
  const seen = new Uint8Array(mask.length);
  const stack: number[] = [];
  const comp: number[] = [];
  for (let s = 0; s < mask.length; s++) {
    if (!mask[s] || seen[s]) continue;
    comp.length = 0;
    stack.push(s);
    seen[s] = 1;
    while (stack.length) {
      const i = stack.pop()!;
      comp.push(i);
      const x = i % w;
      const y = (i / w) | 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx;
          const yy = y + dy;
          if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
          const j = yy * w + xx;
          if (mask[j] && !seen[j]) {
            seen[j] = 1;
            stack.push(j);
          }
        }
      }
    }
    if (comp.length < minArea) for (const i of comp) mask[i] = 0;
  }
}

/** Zhang-Suen thinning. Returns a new 1-px-wide, 8-connected skeleton. */
export function thin(mask: Uint8Array, w: number, h: number): Uint8Array {
  const img = mask.slice();
  for (let x = 0; x < w; x++) img[x] = img[(h - 1) * w + x] = 0;
  for (let y = 0; y < h; y++) img[y * w] = img[y * w + w - 1] = 0;
  const del: number[] = [];
  let changed = true;
  while (changed) {
    changed = false;
    for (let pass = 0; pass < 2; pass++) {
      del.length = 0;
      for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
          const i = y * w + x;
          if (!img[i]) continue;
          const p2 = img[i - w], p3 = img[i - w + 1], p4 = img[i + 1], p5 = img[i + w + 1];
          const p6 = img[i + w], p7 = img[i + w - 1], p8 = img[i - 1], p9 = img[i - w - 1];
          const B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
          if (B < 2 || B > 6) continue;
          const A =
            +(!p2 && !!p3) + +(!p3 && !!p4) + +(!p4 && !!p5) + +(!p5 && !!p6) +
            +(!p6 && !!p7) + +(!p7 && !!p8) + +(!p8 && !!p9) + +(!p9 && !!p2);
          if (A !== 1) continue;
          if (pass === 0 ? (p2 && p4 && p6) || (p4 && p6 && p8) : (p2 && p4 && p8) || (p2 && p6 && p8)) continue;
          del.push(i);
        }
      }
      for (const i of del) img[i] = 0;
      if (del.length) changed = true;
    }
  }
  return img;
}

// Neighbour offsets, axial first so path walking prefers them over diagonals.
const NB: [number, number][] = [
  [1, 0], [0, 1], [-1, 0], [0, -1],
  [1, 1], [-1, 1], [-1, -1], [1, -1],
];
// Circular order p2..p9 for the crossing number.
const RING: [number, number][] = [
  [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1],
];

export function extractGraph(
  trail: Float32Array,
  w: number,
  h: number,
  opts: ExtractOptions = {},
): TrailGraph {
  const threshold = opts.threshold ?? otsuThreshold(trail);
  const minSpur = opts.minSpur ?? 6;
  const mask = new Uint8Array(w * h);
  for (let i = 0; i < mask.length; i++) mask[i] = trail[i] >= threshold ? 1 : 0;
  removeSmall(mask, w, h, opts.minArea ?? 20);
  const sk = thin(mask, w, h);

  const on = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && sk[y * w + x] === 1;

  // Classify skeleton pixels by crossing number: 1 = end, 2 = line, >=3 = junction, 0 = isolated.
  const cn = new Int8Array(w * h);
  for (let i = 0; i < sk.length; i++) {
    if (!sk[i]) continue;
    const x = i % w;
    const y = (i / w) | 0;
    let c = 0;
    for (let k = 0; k < 8; k++) {
      const [ax, ay] = RING[k];
      const [bx, by] = RING[(k + 1) % 8];
      if (!on(x + ax, y + ay) && on(x + bx, y + by)) c++;
    }
    cn[i] = c;
  }

  // Nodes: junction pixels clustered by 8-connectivity; ends and isolated pixels alone.
  const nodeOf = new Int32Array(w * h).fill(-1);
  const nodePix: number[][] = [];
  const kinds: GraphNode['kind'][] = [];
  for (let s = 0; s < sk.length; s++) {
    if (!sk[s] || nodeOf[s] >= 0 || cn[s] === 2) continue;
    const id = nodePix.length;
    const pix: number[] = [];
    nodePix.push(pix);
    kinds.push(cn[s] >= 3 ? 'junction' : 'end');
    const stack = [s];
    nodeOf[s] = id;
    while (stack.length) {
      const i = stack.pop()!;
      pix.push(i);
      if (cn[i] < 3) continue;
      const x = i % w;
      const y = (i / w) | 0;
      for (const [dx, dy] of NB) {
        if (!on(x + dx, y + dy)) continue;
        const j = (y + dy) * w + x + dx;
        if (cn[j] >= 3 && nodeOf[j] < 0) {
          nodeOf[j] = id;
          stack.push(j);
        }
      }
    }
  }

  const visited = new Uint8Array(w * h);
  const edges: GraphEdge[] = [];
  const direct = new Set<string>();
  const step = (i: number, j: number) => ((i % w !== j % w) && ((i / w) | 0) !== ((j / w) | 0) ? Math.SQRT2 : 1);

  const trace = (startNode: number, startPix: number, first: number) => {
    const path: number[] = [];
    let prev = startPix;
    let cur = first;
    let length = step(prev, cur);
    let sum = 0;
    for (;;) {
      if (nodeOf[cur] >= 0) break;
      visited[cur] = 1;
      path.push(cur);
      sum += trail[cur];
      const x = cur % w;
      const y = (cur / w) | 0;
      let next = -1;
      // Prefer stepping onto a node pixel (other than straight back to the start).
      for (const [dx, dy] of NB) {
        if (!on(x + dx, y + dy)) continue;
        const j = (y + dy) * w + x + dx;
        if (j === prev || nodeOf[j] < 0) continue;
        if (nodeOf[j] === startNode && path.length < 3) continue;
        next = j;
        break;
      }
      if (next < 0) {
        for (const [dx, dy] of NB) {
          if (!on(x + dx, y + dy)) continue;
          const j = (y + dy) * w + x + dx;
          if (j !== prev && !visited[j] && nodeOf[j] < 0) {
            next = j;
            break;
          }
        }
      }
      if (next < 0) {
        // Dead end that wasn't classified as an end (thinning artefact): make it one.
        path.pop();
        sum -= trail[cur];
        const id = nodePix.length;
        nodePix.push([cur]);
        kinds.push('end');
        nodeOf[cur] = id;
        break;
      }
      length += step(cur, next);
      prev = cur;
      cur = next;
    }
    const end = nodeOf[cur];
    if (end === startNode && path.length < 3) return;
    edges.push({ a: startNode, b: end, length, meanTrail: path.length ? sum / path.length : (trail[startPix] + trail[cur]) / 2, path });
  };

  const traceFrom = (id: number) => {
    for (const p of nodePix[id]) {
      const x = p % w;
      const y = (p / w) | 0;
      for (const [dx, dy] of NB) {
        if (!on(x + dx, y + dy)) continue;
        const j = (y + dy) * w + x + dx;
        const nj = nodeOf[j];
        if (nj === id) continue;
        if (nj >= 0) {
          const key = id < nj ? `${id},${nj}` : `${nj},${id}`;
          if (!direct.has(key)) {
            direct.add(key);
            edges.push({ a: id, b: nj, length: step(p, j), meanTrail: (trail[p] + trail[j]) / 2, path: [] });
          }
        } else if (!visited[j]) {
          trace(id, p, j);
        }
      }
    }
  };

  for (let id = 0; id < nodePix.length; id++) traceFrom(id);

  // Leftover line pixels: either stragglers next to traced paths, or closed loops with no node.
  for (let s = 0; s < sk.length; s++) {
    if (!sk[s] || visited[s] || nodeOf[s] >= 0) continue;
    const comp: number[] = [];
    const stack = [s];
    const seen = new Set([s]);
    let touches = false;
    while (stack.length) {
      const i = stack.pop()!;
      comp.push(i);
      const x = i % w;
      const y = (i / w) | 0;
      for (const [dx, dy] of NB) {
        if (!on(x + dx, y + dy)) continue;
        const j = (y + dy) * w + x + dx;
        if (visited[j] || nodeOf[j] >= 0) touches = true;
        else if (!seen.has(j)) {
          seen.add(j);
          stack.push(j);
        }
      }
    }
    if (touches || comp.length < 4) {
      for (const i of comp) visited[i] = 1;
      continue;
    }
    const id = nodePix.length;
    nodePix.push([s]);
    kinds.push('loop');
    nodeOf[s] = id;
    traceFrom(id);
  }

  const nodes: GraphNode[] = nodePix.map((pix, i) => {
    let sx = 0;
    let sy = 0;
    for (const p of pix) {
      sx += p % w;
      sy += (p / w) | 0;
    }
    return { x: sx / pix.length + 0.5, y: sy / pix.length + 0.5, degree: 0, kind: kinds[i] };
  });
  const nodeCell = nodePix.map((pix) => pix[0]);

  const g = simplify(nodes, edges, nodeCell, minSpur);
  return { width: w, height: h, threshold, nodes: g.nodes, edges: g.edges, mask, skeleton: sk };
}

/** Prune short dead-end spurs, then merge degree-2 nodes into their edges, then compact ids. */
function simplify(nodes: GraphNode[], edges: GraphEdge[], nodeCell: number[], minSpur: number) {
  let live = edges.slice();
  const alive = new Array(nodes.length).fill(true);

  const incidence = () => {
    const inc: number[][] = nodes.map(() => []);
    live.forEach((e, k) => {
      inc[e.a].push(k);
      inc[e.b].push(k);
    });
    return inc;
  };

  for (let changed = true; changed; ) {
    changed = false;
    let inc = incidence();
    // Spurs: an edge to a degree-1 node, attached to a node with other branches.
    const drop = new Set<number>();
    live.forEach((e, k) => {
      if (e.length >= minSpur || e.a === e.b) return;
      const da = inc[e.a].length;
      const db = inc[e.b].length;
      if (da === 1 && db >= 3) {
        drop.add(k);
        alive[e.a] = false;
      } else if (db === 1 && da >= 3) {
        drop.add(k);
        alive[e.b] = false;
      }
    });
    if (drop.size) {
      live = live.filter((_, k) => !drop.has(k));
      changed = true;
      inc = incidence();
    }
    // Degree-2 pass-through nodes.
    for (let n = 0; n < nodes.length; n++) {
      if (!alive[n] || inc[n].length !== 2) continue;
      const [k1, k2] = inc[n];
      if (k1 === k2) continue; // self-loop on a degree-2 node: keep as a loop anchor
      const e1 = live[k1];
      const e2 = live[k2];
      const p1 = e1.b === n ? e1.path : e1.path.slice().reverse();
      const from = e1.b === n ? e1.a : e1.b;
      const p2 = e2.a === n ? e2.path : e2.path.slice().reverse();
      const to = e2.a === n ? e2.b : e2.a;
      const n1 = Math.max(1, e1.path.length);
      const n2 = Math.max(1, e2.path.length);
      const merged: GraphEdge = {
        a: from,
        b: to,
        length: e1.length + e2.length,
        meanTrail: (e1.meanTrail * n1 + e2.meanTrail * n2) / (n1 + n2),
        path: [...p1, nodeCell[n], ...p2],
      };
      live = live.filter((_, k) => k !== k1 && k !== k2);
      live.push(merged);
      alive[n] = false;
      changed = true;
      inc = incidence();
    }
  }

  const remap = new Int32Array(nodes.length).fill(-1);
  const out: GraphNode[] = [];
  const inc = incidence();
  nodes.forEach((nd, i) => {
    if (!alive[i]) return;
    if (inc[i].length === 0) return;
    remap[i] = out.length;
    out.push({ ...nd, degree: 0 });
  });
  const outEdges = live
    .filter((e) => remap[e.a] >= 0 && remap[e.b] >= 0)
    .map((e) => ({ ...e, a: remap[e.a], b: remap[e.b] }));
  for (const e of outEdges) {
    out[e.a].degree++;
    out[e.b].degree++;
  }
  for (const nd of out) if (nd.kind !== 'loop') nd.kind = nd.degree >= 3 ? 'junction' : 'end';
  return { nodes: out, edges: outEdges };
}
