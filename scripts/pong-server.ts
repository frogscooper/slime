/**
 * Pong environment over stdin/stdout, one JSON object per line, for the Python Gymnasium wrapper.
 *
 *   {"cmd":"make","config":{...}}      -> {"obsSize":n,"nActions":k,"config":{...}}
 *   {"cmd":"reset","seed":s}           -> {"obs":[...]}
 *   {"cmd":"step","action":a}          -> {"obs":[...],"reward":r,"terminated":b,"truncated":b,"info":{...}}
 *   {"cmd":"baseline","name":"intercept"} -> {"action":a}   (what a hand-coded policy would do now)
 *   {"cmd":"close"}
 *
 * Errors come back as {"error":"..."}; the process keeps serving.
 */
import { createInterface } from 'node:readline';
import { POLICIES, PongEnv, policyRng, type PongConfig } from '../src/pong/env';

let env: PongEnv | null = null;
let rng = policyRng(1);
const out = (o: unknown) => process.stdout.write(JSON.stringify(o) + '\n');

const lines = createInterface({ input: process.stdin });
lines.on('line', (line) => {
  if (!line.trim()) return;
  try {
    const msg = JSON.parse(line);
    switch (msg.cmd) {
      case 'make':
        env = new PongEnv((msg.config ?? {}) as Partial<PongConfig>);
        out({ obsSize: env.obsSize, nActions: env.nActions, config: env.cfg });
        break;
      case 'reset': {
        env ??= new PongEnv();
        const seed = msg.seed ?? 1;
        rng = policyRng(seed);
        out({ obs: env.reset(seed) });
        break;
      }
      case 'step':
        if (!env) throw new Error('reset first');
        out(env.step(msg.action));
        break;
      case 'baseline': {
        if (!env) throw new Error('reset first');
        const p = POLICIES[msg.name];
        if (!p) throw new Error(`unknown policy ${msg.name}`);
        out({ action: p(env, rng) });
        break;
      }
      case 'close':
        lines.close();
        process.exit(0);
        break;
      default:
        throw new Error(`unknown cmd ${msg.cmd}`);
    }
  } catch (e) {
    out({ error: e instanceof Error ? e.message : String(e) });
  }
});
