import { describe, expect, it } from 'vitest';
import { POLICIES, PongEnv, policyRng } from '../src/pong/env';

const play = (env: PongEnv, seed: number, act: (env: PongEnv) => number) => {
  env.reset(seed);
  const actions: number[] = [];
  let done = false;
  while (!done) {
    const a = act(env);
    actions.push(a);
    done = env.step(a).truncated;
  }
  return { hits: env.hits, misses: env.misses, actions };
};

describe('PongEnv', () => {
  it('replays exactly from a seed and an action list', () => {
    const rng = policyRng(4);
    const a = play(new PongEnv({ episodeTicks: 150 }), 4, (e) => POLICIES.random(e, rng));
    let i = 0;
    const b = play(new PongEnv({ episodeTicks: 150 }), 4, () => a.actions[i++]);
    expect(b).toEqual(a);
  });

  it('predicts where the ball reaches the paddle line', () => {
    const env = new PongEnv({ episodeTicks: 400, paddleHalf: 1000 }); // paddle always returns the ball
    env.reset(2);
    let predicted = env.predictIntercept();
    let checked = 0;
    let lastX = env.ball.x;
    for (let t = 0; t < 400; t++) {
      const r = env.step(0);
      if (r.info.event === 'hit') {
        // The ball has just bounced off the paddle line; its height there was the prediction.
        expect(Math.abs(env.ball.y - predicted)).toBeLessThan(env.cfg.maxVy * env.cfg.stepsPerTick + 1e-6);
        checked++;
      }
      if (env.ball.x < lastX || r.info.event) predicted = env.predictIntercept();
      lastX = env.ball.x;
      if (env.ball.vx > 0 && env.ball.x < 5) predicted = env.predictIntercept();
    }
    expect(checked).toBeGreaterThan(2);
  });

  it('rewards hits and penalises misses', () => {
    const env = new PongEnv({ episodeTicks: 300 });
    env.reset(1);
    let total = 0;
    for (let t = 0; t < 300; t++) total += env.step(POLICIES.center(env, Math.random)).reward;
    expect(total).toBe(env.hits - env.misses);
  });

  it('is winnable: predicting the ball beats chasing it and parking', () => {
    const score = (name: string) => {
      let hits = 0;
      let misses = 0;
      for (const seed of [1, 2, 3]) {
        const rng = policyRng(seed);
        const r = play(new PongEnv({ episodeTicks: 300 }), seed, (e) => POLICIES[name](e, rng));
        hits += r.hits;
        misses += r.misses;
      }
      return hits / (hits + misses);
    };
    const intercept = score('intercept');
    expect(intercept).toBeGreaterThan(0.7);
    expect(intercept).toBeGreaterThan(score('follow') + 0.3);
    expect(intercept).toBeGreaterThan(score('center') + 0.3);
  }, 30_000); // nine games; slow when other work is using the CPU
});
