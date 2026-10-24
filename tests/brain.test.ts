import { describe, expect, it } from 'vitest';
import { SlimeBrain } from '../src/brain/slime-brain';

const ALL = Array(10).fill(true);
const want = (k: number) => Array.from({ length: 10 }, (_, i) => (i === k ? 1 : 0.05));

describe('SlimeBrain', () => {
  it('replays exactly from a seed and the same requests', () => {
    const run = () => {
      const b = new SlimeBrain();
      b.reset(3);
      return [want(1), want(1), want(6), want(4)].map((s) => b.decide(s, ALL));
    };
    expect(run()).toEqual(run());
  });

  it('only ever picks a legal site', () => {
    const b = new SlimeBrain();
    b.reset(2);
    const legal = ALL.map((_, i) => i === 3 || i === 8);
    for (let k = 0; k < 5; k++) {
      const d = b.decide(want(0), legal); // asks for an illegal site
      expect([3, 8]).toContain(d.choice);
    }
  }, 30_000);

  it('mostly goes where it is clearly asked, after settling', () => {
    const b = new SlimeBrain();
    b.reset(5);
    let followed = 0;
    for (const target of [2, 7, 5]) {
      b.decide(want(target), ALL); // first decision may still follow the old wish
      for (let k = 0; k < 3; k++) if (b.decide(want(target), ALL).choice === target) followed++;
    }
    expect(followed).toBeGreaterThanOrEqual(7); // of 9
  }, 30_000);

  it('splits a decision into feed and choose with the same result', () => {
    const a = new SlimeBrain();
    const b = new SlimeBrain();
    a.reset(4);
    b.reset(4);
    const s = want(9);
    const whole = a.decide(s, ALL);
    b.feed(s, ALL);
    b.engine.step(b.cfg.stepsPerDecision);
    expect(b.choose(s, ALL)).toEqual(whole);
  });
});
