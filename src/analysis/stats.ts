import { extractGraph, otsuThreshold, type ExtractOptions, type TrailGraph } from './graph';

/**
 * Scale-aware summary statistics of a trail map, for comparing simulations with each other or with
 * images of real networks (e.g. as targets for parameter inference). Densities are normalised by
 * the free (non-wall) area and reported per 10,000 px², i.e. per 100 x 100 px.
 */
export interface NetworkStats {
  /** Fraction of free cells above the threshold. */
  coverage: number;
  /** Mean trail value over the thresholded network. */
  meanTrail: number;
  nodes: number;
  junctions: number;
  ends: number;
  edges: number;
  junctionDensity: number;
  endDensity: number;
  /** Skeleton length per free area (px per px²), x 10^4. */
  lengthDensity: number;
  edgeLengthMean: number;
  edgeLengthMedian: number;
  /** Coefficient of variation of edge length. */
  edgeLengthCV: number;
  /** Mean node degree (ends count 1). */
  degreeMean: number;
  /** Share of junctions with degree >= 4 (Plateau-like networks have mostly degree 3). */
  highDegreeShare: number;
  /** Independent cycles (E - V + components): the number of mesh holes. */
  cycles: number;
  cycleDensity: number;
  /** sqrt(free area / cycles): typical mesh spacing in px (Infinity for a tree). */
  meshSize: number;
  /** Network area / skeleton length: mean tube width in px. */
  tubeWidth: number;
  components: number;
}

export type StatName = keyof NetworkStats;

const PER = 1e4;

/** Statistics of an already extracted graph. `freeArea` defaults to the whole map. */
export function graphStats(trail: Float32Array, g: TrailGraph, freeArea = g.width * g.height): NetworkStats {
  let maskArea = 0;
  let maskTrail = 0;
  for (let i = 0; i < g.mask.length; i++) {
    if (!g.mask[i]) continue;
    maskArea++;
    maskTrail += trail[i];
  }

  const lengths = g.edges.map((e) => e.length).sort((a, b) => a - b);
  const total = lengths.reduce((s, v) => s + v, 0);
  const mean = lengths.length ? total / lengths.length : 0;
  const variance = lengths.length ? lengths.reduce((s, v) => s + (v - mean) ** 2, 0) / lengths.length : 0;
  const median = lengths.length
    ? lengths.length % 2
      ? lengths[(lengths.length - 1) / 2]
      : (lengths[lengths.length / 2 - 1] + lengths[lengths.length / 2]) / 2
    : 0;

  // Components via union-find over edges.
  const parent = Int32Array.from({ length: g.nodes.length }, (_, i) => i);
  const find = (x: number): number => {
    while (parent[x] !== x) x = parent[x] = parent[parent[x]];
    return x;
  };
  for (const e of g.edges) parent[find(e.a)] = find(e.b);
  let components = 0;
  for (let i = 0; i < g.nodes.length; i++) if (find(i) === i) components++;

  const junctions = g.nodes.filter((n) => n.degree >= 3);
  const ends = g.nodes.filter((n) => n.degree === 1).length;
  const cycles = Math.max(0, g.edges.length - g.nodes.length + components);
  const degreeSum = g.nodes.reduce((s, n) => s + n.degree, 0);

  return {
    coverage: freeArea ? maskArea / freeArea : 0,
    meanTrail: maskArea ? maskTrail / maskArea : 0,
    nodes: g.nodes.length,
    junctions: junctions.length,
    ends,
    edges: g.edges.length,
    junctionDensity: (junctions.length / freeArea) * PER,
    endDensity: (ends / freeArea) * PER,
    lengthDensity: (total / freeArea) * PER,
    edgeLengthMean: mean,
    edgeLengthMedian: median,
    edgeLengthCV: mean ? Math.sqrt(variance) / mean : 0,
    degreeMean: g.nodes.length ? degreeSum / g.nodes.length : 0,
    highDegreeShare: junctions.length ? junctions.filter((n) => n.degree >= 4).length / junctions.length : 0,
    cycles,
    cycleDensity: (cycles / freeArea) * PER,
    meshSize: cycles ? Math.sqrt(freeArea / cycles) : Infinity,
    tubeWidth: total ? maskArea / total : 0,
    components,
  };
}

export interface StatsOptions extends ExtractOptions {
  /** Wall mask: wall cells are excluded from the free area. */
  walls?: Uint8Array | null;
}

/** Extract the network graph from a trail map and summarise it. */
export function networkStats(
  trail: Float32Array,
  w: number,
  h: number,
  opts: StatsOptions = {},
): { stats: NetworkStats; graph: TrailGraph } {
  const graph = extractGraph(trail, w, h, opts);
  let free = w * h;
  if (opts.walls) for (const v of opts.walls) if (v) free--;
  return { stats: graphStats(trail, graph, free), graph };
}

export interface Sensitivity {
  threshold: number;
  factors: number[];
  /** Stats at threshold x factor, in `factors` order. */
  runs: NetworkStats[];
  /** Per statistic: (max - min) / |value at factor 1|, i.e. relative spread across thresholds. */
  spread: Record<StatName, number>;
}

/**
 * How much each statistic moves when the extraction threshold changes. Statistics with a large
 * spread are measuring the threshold as much as the network; prefer the stable ones as targets.
 */
export function thresholdSensitivity(
  trail: Float32Array,
  w: number,
  h: number,
  opts: StatsOptions = {},
  factors = [0.8, 1, 1.25],
): Sensitivity {
  const threshold = opts.threshold ?? otsuThreshold(trail);
  const runs = factors.map((f) => networkStats(trail, w, h, { ...opts, threshold: threshold * f }).stats);
  const baseIndex = Math.max(0, factors.indexOf(1));
  const spread = {} as Record<StatName, number>;
  for (const k of Object.keys(runs[0]) as StatName[]) {
    const vals = runs.map((r) => r[k]);
    const base = runs[baseIndex][k];
    const finite = vals.every(Number.isFinite) && Number.isFinite(base);
    spread[k] = !finite ? Infinity : base === 0 ? (Math.max(...vals) === 0 ? 0 : Infinity) : (Math.max(...vals) - Math.min(...vals)) / Math.abs(base);
  }
  return { threshold, factors, runs, spread };
}
