// Start a local Pokémon Showdown server for training and evaluating the slime battler.
//   npm run showdown        (after: cd showdown && npm install)
// Creates the log folders the npm package doesn't ship, and a config that listens only on this
// machine (127.0.0.1:8000), since --no-security turns off login checks.
import { spawn } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const ps = join(here, 'node_modules', 'pokemon-showdown');
if (!existsSync(ps)) {
  console.error('pokemon-showdown is not installed: run `npm install` in showdown/ first.');
  process.exit(1);
}
for (const d of ['logs/repl', 'logs/chat', 'logs/modlog', 'logs/tickets']) mkdirSync(join(ps, d), { recursive: true });
const config = join(ps, 'config', 'config.js');
if (!existsSync(config)) copyFileSync(join(ps, 'config', 'config-example.js'), config);
writeFileSync(config, readFileSync(config, 'utf8').replace(/^exports\.bindaddress = .*$/m, "exports.bindaddress = '127.0.0.1';"));

const child = spawn(process.execPath, [join(ps, 'pokemon-showdown'), 'start', '--no-security', '8000'], { cwd: here, stdio: 'inherit' });
child.on('exit', (code) => process.exit(code ?? 0));
