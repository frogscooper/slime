import { describe, expect, it } from 'vitest';
import type { BayArea } from '../src/bayarea/data';
import { packMask, unpackMask } from '../src/bayarea/pack';
import { distanceTo, scoreNetwork, skeletonGraph } from '../src/bayarea/score';

/** A 60 x 40 all-land map with three hubs on a horizontal line at y = 20. */
function synthetic(): BayArea {
  const w = 60;
  const h = 40;
  return {
    width: w,
    height: h,
    kmPerPx: 1,
    land: new Uint8Array(w * h).fill(1),
    rail: new Uint8Array(w * h),
    hubs: [
      { x: 10.5, y: 20.5, pop: 100 },
      { x: 30.5, y: 20.5, pop: 100 },
      { x: 50.5, y: 20.5, pop: 100 },
    ],
    tracts: [
      [10.5, 20.5, 1000],
      [30.5, 30.5, 1000], // 10 px from the line: outside 2 km
    ],
    lines: {},
    crossings: {},
    stations: [],
    file: {} as BayArea['file'],
  };
}

const line = (w: number, h: number, y: number, x0: number, x1: number, thick = 3) => {
  const m = new Uint8Array(w * h);
  for (let yy = y - (thick >> 1); yy <= y + (thick >> 1); yy++) for (let x = x0; x <= x1; x++) m[yy * w + x] = 1;
  return m;
};

describe('Bay Area scoring', () => {
  it('scores a straight line through three hubs', () => {
    const b = synthetic();
    const s = scoreNetwork(b, line(60, 40, 20, 8, 52));
    expect(s.hubsServed).toBe(3);
    expect(s.connectedPairs).toBe(1);
    expect(s.routeFactor).toBeCloseTo(1, 1);
    // A single line: every link between hubs is a bridge. Only the short stubs past the end hubs
    // can fail without cutting a hub off.
    expect(s.faultTolerance).toBeLessThan(0.1);
    expect(s.popCoverage).toBeCloseTo(0.5, 6);
    expect(s.lengthKm).toBeGreaterThan(38);
    expect(s.lengthKm).toBeLessThan(46);
  });

  it('counts two separate pieces as partly connected', () => {
    const b = synthetic();
    const m = new Uint8Array(60 * 40);
    const a = line(60, 40, 20, 8, 20);
    const c = line(60, 40, 20, 28, 52);
    for (let i = 0; i < m.length; i++) m[i] = a[i] | c[i];
    const s = scoreNetwork(b, m);
    expect(s.hubsServed).toBe(3);
    expect(s.connectedPairs).toBeCloseTo(1 / 3, 6);
    expect(s.connected).toBe(false);
  });

  it('builds skeleton graphs without spurious corner triangles', () => {
    // An L-shaped 1 px path: the corner must not create a loop.
    const w = 10;
    const sk = new Uint8Array(w * w);
    for (let x = 1; x <= 5; x++) sk[5 * w + x] = 1;
    for (let y = 1; y <= 5; y++) sk[y * w + 5] = 1;
    const { graph } = skeletonGraph(sk, w, w);
    expect(graph.a.length).toBe(graph.n - 1); // a tree
  });

  it('measures distance to the network', () => {
    const w = 20;
    const m = new Uint8Array(w * w);
    m[10 * w + 10] = 1;
    const d = distanceTo(m, w, w);
    expect(d[10 * w + 10]).toBe(0);
    expect(d[10 * w + 13]).toBe(3);
    expect(d[13 * w + 13]).toBeCloseTo(3 * Math.SQRT2, 6);
  });

  it('packs masks losslessly', () => {
    const m = Uint8Array.from({ length: 1003 }, (_, i) => (i * 7919) % 3 === 0 ? 1 : 0);
    expect(Array.from(unpackMask(packMask(m), m.length))).toEqual(Array.from(m));
  });
});
