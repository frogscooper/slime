/** The prepared Bay Area grid (python/bayarea/prepare.py -> data/bayarea/prepared.json). */
export interface PreparedFile {
  grid: { width: number; height: number; kmPerPx: number; bounds: { south: number; north: number; west: number; east: number }; lat0: number };
  land: string;
  tracts: [number, number, number][];
  hubs: { x: number; y: number; pop: number }[];
  rail: string;
  lines: Record<string, [number, number][][]>;
  crossings: Record<string, [number, number][]>;
  stations: { x: number; y: number; system: string }[];
}

export interface BayArea {
  width: number;
  height: number;
  kmPerPx: number;
  /** 1 = land (including the bridge and tunnel crossings). */
  land: Uint8Array;
  /** 1 = existing passenger rail, 1 px wide. */
  rail: Uint8Array;
  hubs: { x: number; y: number; pop: number }[];
  tracts: [number, number, number][];
  lines: Record<string, [number, number][][]>;
  crossings: Record<string, [number, number][]>;
  stations: { x: number; y: number; system: string }[];
  file: PreparedFile;
}

function decode(b64: string): Uint8Array {
  const bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('binary');
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function loadBayArea(f: PreparedFile): BayArea {
  return {
    width: f.grid.width,
    height: f.grid.height,
    kmPerPx: f.grid.kmPerPx,
    land: decode(f.land),
    rail: decode(f.rail),
    hubs: f.hubs,
    tracts: f.tracts,
    lines: f.lines,
    crossings: f.crossings,
    stations: f.stations,
    file: f,
  };
}

/** Walls for the slime engine: everything that isn't land. */
export function wallsOf(b: BayArea): Uint8Array {
  return b.land.map((v) => (v ? 0 : 1));
}
