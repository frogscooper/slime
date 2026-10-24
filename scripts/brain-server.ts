/**
 * The slime brain over stdin/stdout, one JSON object per line, for python/slime_showdown.
 *
 *   {"cmd":"make","config":{...}}                        -> {"sites":n,"config":{...}}
 *   {"cmd":"reset","seed":s}                             -> {"ok":true}
 *   {"cmd":"decide","strengths":[...],"legal":[...]}     -> {"choice":i,"counts":[...],"undecided":b}
 *   {"cmd":"state"}                                      -> {"agents":[[x,y],...],"sites":[[x,y],...]}
 *   {"cmd":"close"}
 */
import { createInterface } from 'node:readline';
import { SlimeBrain, type BrainConfig } from '../src/brain/slime-brain';

let brain: SlimeBrain | null = null;
const out = (o: unknown) => process.stdout.write(JSON.stringify(o) + '\n');

const lines = createInterface({ input: process.stdin });
lines.on('line', (line) => {
  if (!line.trim()) return;
  try {
    const msg = JSON.parse(line);
    switch (msg.cmd) {
      case 'make':
        brain = new SlimeBrain((msg.config ?? {}) as Partial<BrainConfig>);
        out({ sites: brain.cfg.sites, config: brain.cfg });
        break;
      case 'reset':
        brain ??= new SlimeBrain();
        brain.reset(msg.seed ?? 1);
        out({ ok: true });
        break;
      case 'decide':
        if (!brain) throw new Error('reset first');
        out(brain.decide(msg.strengths, msg.legal));
        break;
      case 'state': {
        if (!brain) throw new Error('reset first');
        const f = brain.engine.agents;
        const agents: [number, number][] = [];
        for (let i = 0; i < brain.engine.capacity; i++) agents.push([+f[i * 4].toFixed(1), +f[i * 4 + 1].toFixed(1)]);
        out({ agents, sites: brain.siteXY });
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
