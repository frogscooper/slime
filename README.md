# Slime engine

Agent-based Physarum model after Jeff Jones (2010, 2011, 2015), with three interchangeable backends, analysis tools, and a batch runner for research sweeps.

| Backend | File | Notes |
| --- | --- | --- |
| CPU reference | `src/engine/cpu.ts` | Follows Jones's published rules exactly and is bit-identical across runs. Runs headless in Node. **Use it for results.** |
| WebGPU | `src/engine/webgpu.ts`, `src/engine/wgsl.ts` | Compute passes with atomic fixed-point deposits. Fast; use it for exploration. One GPU device is shared by every engine. |
| WebGL2 | `src/engine/webgl2.ts` | Agents in float textures; deposits drawn as `gl.POINTS` with additive blending. Needs `EXT_color_buffer_float`. |

```bash
npm install
```

```bash
npm run dev
```

There are three pages:
- `/`: the agent model, with a graph overlay
- `/tero.html`: Tero's flow model
- `/compare.html`: the backend check

```bash
npm test
```

```bash
npm run batch -- configs/example-sweep.json
```

## API

```ts
import { createEngine, JONES_2011 } from './src/engine';

const engine = await createEngine(canvas, {
  backend: 'auto',            // 'webgpu' | 'webgl2' | 'cpu' | 'auto' (tries them in that order)
  width: 640, height: 360,    // trail-map size
  agents: 200_000,
  seed: 1, spawn: 'random', wrap: true,
  exclusion: false,           // Jones's one-particle-per-site rule
  population: false,          // true or {gw, gmin, gmax, gf, sw, smin, smax, sf}: birth and death
  capacity: undefined,        // agent slots when population is on (default: 30% of cells)
  params: { SA: 22.5, RA: 45, SD: 9, step: 1, deposit: 5, decay: 0.1, diffuse: 1, diffuseWindow: 3 },
});

// Jones's standard setup: SA 22.5, RA 45, SO 9, exclusion, 15% of the lattice populated.
const jones = await createEngine(canvas, {
  width: 200, height: 200, ...JONES_2011, agents: Math.round(200 * 200 * JONES_2011.density),
});

engine.setParams({ SD: 20 });
engine.setObstacles(maskOrImage);           // Uint8Array W*H mask, or an image (opaque dark pixels are walls)
engine.reset();                             // respawn after changing walls, or agents can start inside them
engine.addFood(x, y, strength, radius);     // adds `strength` trail per step; 0 removes it
engine.step(n); engine.render();
const { rows, total } = await engine.readMass({ x, y, w, h });  // per-row sums, async readback
const trail = await engine.readTrail();     // whole map as Float32Array
const live = await engine.readPopulation(); // live agents (changes with adaptive population)
engine.destroy();
```

For headless runs, construct `new CpuEngine(opts)` directly without a canvas. It also exposes `readMassSync`, `readTrailSync` and `rawTrail()` (the fixed-point values) for exact comparisons.

## Model, per step

The rules follow Jones (2011) and Jones, Mayne & Adamatzky (2015, appendix 7). `SD` is Jones's sensor offset SO.

1. **Sensory and motor stages.** Each agent senses the trail at forward, left and right (distance `SD`, angle ±`SA`) and turns by `RA`:
   - straight on if forward is strongest,
   - randomly left or right if both sides beat forward,
   - otherwise toward the stronger side.

   It then tries to move `step` px forward. If the target is a wall, off a non-wrapping map, or (with exclusion) occupied, it stays put, picks a random heading and deposits nothing. Otherwise it moves and deposits `deposit` on its new cell. Every agent senses the trail as it was at the start of the step; deposits from this step are applied afterwards. With exclusion, agents move in a fresh random order each step, as in Jones's scheduler.
2. **Diffusion and damping.** A `diffuseWindow`×`diffuseWindow` mean filter (Jones's Dw) is blended in by `diffuse`, multiplied by `1 - decay` (Jones's damping Dd), and food is added. Walls are forced to 0 and left out of the mean. On a non-wrapping map, off-map cells count as zero, so the edges absorb trail, matching Jones's fixed boundaries. The result goes to the other buffer, and the buffers swap.
3. **Population** (optional), described below.
4. **Render.** `1 - exp(-trail * gain)` is mapped through a colour ramp. Walls are grey and food is pink.

On an open torus, diffusion conserves mass, so total trail converges to `N·deposit·(1-decay)/decay`. The tests check the CPU against this value, and the compare page checks every backend.

**Exclusion.** Jones always uses one particle per site; here it's `exclusion: true`. Keep occupancy at roughly 2–15% of cells. Above about 30%, agents gridlock and the trail turns into uniform noise.

**Repellents.** Negative food strength is allowed, but the trail is unsigned, so it is clamped at zero rather than going negative as in Jones's repellent projection.

**Randomness.** Every random choice is `hash3(agent, frame, streamKey(seed, stream))`. `hash3` is `pcg3d` from Jarzynski & Olano (2020), identical in TypeScript, WGSL and GLSL. Movement, birth, spawning, update order and Tero each have their own stream, so different seeds and different streams don't share random numbers.

### Adaptive population (birth and death)

With `population` set, the agent count changes over time. It can range from 0 up to `capacity` slots; empty slots carry a `DEAD` bit in the agent's species word. The rules follow Jones, Mayne & Adamatzky (2015, section 7.5):

- **Every `sf` steps:** an agent survives if the number of agents in the `sw`×`sw` window around it (itself included) is within `[smin, smax]`. Otherwise it is removed.
- **Every `gf` steps:** an agent that **moved forward successfully on that step**, and has `[gmin, gmax]` agents in its `gw`×`gw` window, puts a child in a random empty cell of its 3×3 neighbourhood, with a random heading.

Both rules take every agent's window count first and then act on it, so the outcome doesn't depend on agent order.

The defaults are the paper's Table 1, Fig. 5 column: `gw 9, gmin 0, gmax 15, gf 3, sw 5, smin 0, smax 24, sf 3`. Other experiments there use `gmax` 20–30 and `sw 9, smax 80`.

Support by backend:

- **CPU:** deterministic. Birth-cell conflicts go to the lower agent index.
- **WebGPU:** mark and apply passes, a free-slot stack and a birth queue. Agents claim cells atomically.
- **WebGL2:** not supported, because placing children needs a scatter into free slots. Construction throws, and `backend: 'auto'` falls back to the CPU.

### Backend differences

All backends start from the same CPU-generated agents and use the same step semantics. They differ as follows:

- **CPU:** the reference.
- **WebGL2:** float trail instead of fixed point. Matches the CPU on every cell after one step. Exclusion is approximate: an agent only sees which cells were occupied at the start of the step, so two agents can move into the same empty cell.
- **WebGPU:** deposits go into a per-step buffer that diffusion adds in, so trails match the CPU on every cell after one step, and runs repeat exactly when exclusion is off. Later steps drift apart through float32 maths, as expected in a chaotic system. **With exclusion it is a slightly different model:** all agents move at once, so a follower in a single-file strand usually can't step into the cell its leader is leaving, which Jones's random sequential order allows about half the time. In measurements about 5 percentage points more agents are blocked each step (41% vs 46% moving), and with birth and death the GPU population runs about 5–15% higher. Fit and report on the CPU.

## Research runs

`npm run batch -- <config.json> [--workers N] [--out DIR] [--fresh]` runs a config on the CPU engine across all cores (one fewer than available by default) and writes to `runs/<name>/`:

- **`manifest.json`:** the config and its hash, the git commit and whether the working tree had uncommitted changes, engine and Node versions, and machine details.
- **`results.jsonl`:** one line per job, with population, mass and network statistics at each snapshot.
- **`results.csv`:** the same, one row per job and snapshot.
- **`trails/*.bin`:** the final trail maps (Float32, row-major), when `saveTrail` is set.

An interrupted batch resumes where it stopped. If the config changed, the runner refuses to mix results; rerun with `--fresh` or a new `--out`.

```json
{
  "name": "example-sweep",
  "base": {
    "width": 160, "height": 160, "density": 0.15, "steps": 1500, "exclusion": true,
    "params": { "SA": 22.5, "RA": 45, "SD": 9 },
    "snapshots": [500, 1000],
    "stats": { "sensitivity": [0.8, 1, 1.25] }
  },
  "sweep": { "SA": [22.5, 45], "SD": [5, 9, 15] },
  "seeds": 3
}
```

`sweep` takes the Cartesian product. Keys can be model parameters (`SA`, `SD`, …), population rules (`gmax`, …) or settings (`density`, `steps`, `exclusion`, …). `points` lists explicit settings instead, which is what an optimiser would generate. `base` also accepts `maze`, `food`, `population` and `capacity`.

`src/batch/run.ts` exposes the same pieces as a library (`runJob`, `expandJobs`, `applyPoint`) for use inside an inference loop.

### Choosing statistics to fit

`npm run stat-report -- runs/<name>/results.jsonl` ranks statistics by:

- **threshold:** how much they move when the extraction threshold changes by −20% or +25%;
- **seedCV:** how much they vary between seeds;
- **snr:** how well they separate parameter settings (spread across settings divided by spread across seeds).

From `configs/stat-selection.json` (200×200, Jones preset, SA ∈ {22.5, 45} × SD ∈ {5, 9, 15}, 5 seeds, 2,000 steps):

| Statistic | Threshold | Seed CV | SNR | Verdict |
| --- | --- | --- | --- | --- |
| `lengthDensity` | 0.03 | 0.07 | 3.8 | Best general target |
| `tubeWidth` | 0.14 | 0.04 | 4.7 | Good; convert to physical units for photos |
| `junctionDensity` | 0.14 | 0.17 | 3.1 | Good, needs several seeds |
| `meshSize` | 0.17 | 0.12 | 2.4 | Good |
| `coverage` | 0.13 | 0.04 | 2.8 | Usable |
| `meanTrail` | 0.09 | 0.03 | 5.2 | Simulation only: it's in trail units, which photos don't share |
| `cycleDensity` | 0.37 | 0.25 | 2.4 | Threshold-dependent; avoid |
| `ends`, `edgeLengthCV`, `degreeMean` | | | ≤ 1.1 | Barely separate settings; avoid |
| `highDegreeShare` | 0.95 | 0.58 | 0.4 | Avoid |

Single runs vary by 3–17% between seeds, so average several seeds per parameter setting when fitting.

## Slime Pong (reinforcement learning)

A policy learns to play Pong by **steering a slime blob with food**. The slime is the paddle's muscle; the policy is the brain.

**Setup** (`src/pong/env.ts`)
- **Slime lane:** 24×96 cells, 3% agents (about 70), exclusion on, Jones settings with SD 5.
- **Paddle:** the row where agents are densest (9-row box blur). It reads the organism itself, not the trail, because the trail also contains the projected food.
- **Field:** 160 wide, same height as the lane. The ball bounces off the top, bottom and left walls.
- **Scoring:** a ball reaching the right edge within 7 px of the paddle is returned (+1); otherwise it's lost (−1) and a new ball is served.
- **Action:** where to put the single food source, one of 16 heights. Each action lasts 8 simulation steps.
- **Observation:** ball position and velocity, paddle and food height, the spread of the body, and a 12-bin histogram of agents along the lane.
- **Episode:** 600 actions.

**Why it's set up like this.** `npm run tracking` measures how well the slime follows moving food. With a full Jones network, the body barely follows at all: the trail does, but only because of the food's own chemical. A sparse population gathers almost completely on a food source left in place (96–100% of agents). It then follows the food closely if the food moves slower than about 0.25 px per step, but takes 300–700 steps to relocate after a jump. The ball speed (0.75) is set so that chasing the ball fails and anticipating it pays.

**Running it**

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python -m pip install -r python/requirements.txt
```

```bash
.venv/Scripts/python python/train.py --steps 1000000 --envs 12 --out runs/pong-ppo
```

```bash
.venv/Scripts/python python/evaluate.py --model runs/pong-ppo/model --episodes 20
```

```bash
npm run pong-eval -- --episodes 10
```

- `train.py` trains PPO (stable-baselines3) on parallel environments. Each one is a Node process running the TypeScript environment, talking JSON lines (`scripts/pong-server.ts`).
- `evaluate.py` scores the policy and the hand-coded baselines on the same held-out seeds, and writes `replay-<policy>.json`.
- `npm run pong-eval` scores the baselines quickly, without Python.
- On `/pong.html`, load a replay file to rewatch an evaluated episode exactly. The page checks that the replayed score matches. It can also play the baselines live.

**Results**

20 held-out episodes (seeds 900001–900020), default config:

| Policy | Hit rate | Return / episode |
| --- | --- | --- |
| Parked paddle | 9.4% | −16.4 |
| Random | 14.5% | −13.7 |
| Food at the ball's height | 12.5% | −14.8 |
| PPO, 1M steps (7 min) | 33.4% | −5.6 |
| PPO, 4M steps (39 min) | 55.0% | +1.5 |
| PPO, 12M steps (4M run continued; final model) | 74.7% | +6.4 |
| **PPO, 4 stacked frames, γ 0.99, best checkpoint at 10M steps (2.4 h)** | **76.4%** | **+6.7** |
| PPO, 1M steps, also given the predicted arrival point (ablation) | 52.9% | +0.9 |
| Food at the predicted arrival point (hand-coded) | 90.6% | +9.5 |

- **PPO learns to anticipate.** From ball position and velocity alone, the best policy returns 76% of balls, six times as many as chasing the ball. It was still improving at 10M steps.
- **The packaged model** (`models/slime-pong/`) is the stacked-frames run's best checkpoint. It was chosen on 10 validation games (seeds 800001+, 80.5%) and then scored once on the 20 test games above. Policies still move by about ±5% between updates (that run's final model scored 71.3%), so the top candidates are within noise of each other.
- **It hasn't caught up with the hand-coded interceptor.** That controller uses the exact geometry of wall bounces; the learner has to discover it.
- **Prediction is part of the difficulty, but not all.** Given the predicted arrival point (`configs/pong-intercept-ablation.json`), PPO reaches the 4M result in a quarter of the steps, yet after 1M steps it is still far from 91%. Learning to steer the slime takes time too, because each action shows up in the reward only after about 27 ticks.

**Showcase page.** `showcase/` is a standalone page for a portfolio: the trained policy playing live in the browser, a toggle to compare it with the hand-coded controllers, and the results. It loads the packaged model from `models/slime-pong/`.

```bash
npm run showcase
```

```bash
npm run build:showcase
```

- `npm run showcase` serves it at http://localhost:5174 while you work on it.
- `npm run build:showcase` writes a static site to `dist-showcase/` with relative paths, so it works from any folder of a site. Add `?embed` to the URL to show only the game and its controls, for an `<iframe>`.

**Packaging a model.** `python/package_model.py` turns a training run into `models/slime-pong/`:

| File | What it is |
| --- | --- |
| `model.zip` | The stable-baselines3 model (`PPO.load`) |
| `policy.json` | The actor for the browser: base64 float32 weights, plus parity samples |
| `policy.web.json` | The same actor without the parity samples, loaded by the showcase |
| `config.json` | Pong settings the model was trained with (here `obsStack: 4`) |
| `results.json` | Test-set hit rates, learning curve and training facts, for the page's charts |
| `train.json` | Training settings and git commit |

`npm run policy-parity -- models/slime-pong/policy.json --episodes 20` checks the TypeScript forward pass against PyTorch's own decisions and replays the test games entirely in TypeScript.

**Not tried yet:** training beyond 10M steps, recurrent policies, reward shaping (`shaping`), and systematic tuning of PPO's settings.

## Slime Transit (Bay Area rail)

A slime grows a rail network between the Bay Area's population centres, and the result is scored against today's rail.

**Data** (`python/bayarea/fetch.py`, then `prepare.py`):
- **Population:** 2020 census centers of population per tract, from census.gov. 1,678 tracts and 7.44 million people fall in the map window.
- **Land:** 2020 cartographic tract boundaries, which are clipped to the shoreline, rasterised to a 0.4 km grid.
- **Water crossings:** water is a wall, except where a bridge or tunnel crosses today (the Golden Gate, Bay Bridge/Transbay Tube, San Mateo, Dumbarton and Richmond–San Rafael). The endpoints are hand-placed and checked to land on land.
- **Real rail:** BART, Caltrain, VTA, Muni Metro, SMART, ACE and the Capitol Corridor, from OpenStreetMap (© OpenStreetMap contributors, ODbL).
- **Food:** 30 population-weighted k-means centres of the tracts. Food strength scales with the square root of population.

**Models** (`src/bayarea/models.ts`):
- **Jones's agents:** 6% density, exclusion, SA = RA = 45°, 4,000 steps; the network is the trail above the automatic threshold.
- **Tero's flow model:** on a 0.8 km lattice of land, sigmoid response with μ 1.8, a random source each step and flux I₀ 16, 600 steps. Lower flux starves outlying centres, as in Tero 2010.

**Scoring** (`src/bayarea/score.ts`): every network is thinned to a 1-pixel skeleton and turned into a pixel graph. Diagonal links are added only where they don't form 3-pixel loops, so fault tolerance isn't inflated. A centre counts as served within 2 km.

```bash
npm run bayarea
```

`npm run bayarea` runs everything (about 8 minutes) and writes `data/bayarea/results.json`.

| | Rail today | Slime agents (5 seeds) | Tero flow model (3 seeds) |
| --- | --- | --- | --- |
| Length | 762 km | 709 km (677–760) | 817 km (782–875) |
| Centres within 2 km (of 30) | 17 | 29.8 (29–30) | 30 |
| Residents within 2 km | **61%** | 51% (49–53) | 49% (46–51) |
| Pairs of centres joined | 78% | **100%** | **100%** |
| Directness (route ÷ straight line) | 1.72 | 1.69 (1.46–1.94) | 1.67 (1.64–1.72) |
| Fault tolerance | 0.74 | 0.76 (0.62–0.91) | 0.51 (0.37–0.58) |

At about the same length, the slime reaches every centre and joins every pair, with similar directness and fault tolerance. Today's rail covers more residents, because it concentrates on the densest corridors.

The model sees only land and water. It ignores terrain, construction cost, ridership, buses and ferries, so treat the result as a picture of the region's demand, not a transit plan.

The showcase page `showcase/bayarea.html` grows the seed‑1 slime live in the browser. The CPU engine is deterministic, so it's exactly the network that was scored.

## Slime Battler (Pokémon Showdown)

Slimes make every decision in Pokémon battles: gen 9 random battles, singles, played on a **local** Showdown server and never the public one.

**The slime brain** (`src/brain/slime-brain.ts`):
- **The options:** ten food sites on a ring around a 96×96 slime; six switches and four moves. The slime never terastallizes.
- **Each decision:** the legal sites get food, the slime runs for a fixed number of steps, and the legal site with the most agents nearby is played.
- **Memory:** the slime persists between turns, so it has inertia.
- **Tuning:** with the default settings it follows a clear preference 93% of the time, and 80% on the first decision after the preference changes.

**Three ways to drive it:**
- **Network + slime.** A PPO network (`python/train_showdown.py`) outputs ten feeding strengths, and the slime decides. Training mixes random and max-power opponents.
- **Network alone.** The same network trained without a slime, deciding by arg-max. This is the control.
- **Evolved slime.** No network at all (`python/evolve_slime.py`). Fixed senses (`python/slime_showdown/sense.py`) turn the battle into food: expected damage at move sites, type matchup and health at switch sites. CMA-ES then evolved 24 numbers: physiology, the weight of each sense, and an optional inner wall with a gate per site. It ran 25 generations of 12, with 30 battles each against the max-power and heuristic bots, then re-tested the top 3 on 80 fresh battles each.

**Results** (100 games per opponent, networks after 500k decisions each):

| Opponent | Network, through the slime | Same network, slime removed | Network trained without a slime | Evolved slime alone | Its senses, slime removed | poke-env heuristic bot |
| --- | --- | --- | --- | --- | --- | --- |
| Random moves | 93% | 86% | 93% | 94% | 99% | 98% |
| Strongest move | 51% | 51% | 57% | **71%** | 80% | 82% |
| Heuristic bot | 10% | 14% | 15% | **17%** | 34% | 54% |

- **The evolved slime, with no network, beats both networks.** Its fixed senses already encode expected damage, which the networks must learn from scratch.
- **Evolution found a simple strategy:**
  - feed moves by damage and never switch by choice; all its switch sensitivities went negative;
  - build no walls;
  - when a faint forces a switch, every option gets zero food, so the slime's body alone picks who comes in.
- **The slime body costs something.** Without the slime, the same senses win more (80% and 34%). The slime goes against its senses' top option on about 45% of decisions, though that count includes forced switches where all options are tied.
- **The network trained with a slime learned to drive it.** The slime overrides it on 33% of decisions, against about 44% for a network that never trained with one. Against random play it does better with its slime than without.
- **More evolution is limited by the senses, not the body.** Fitness plateaued after about 12 generations. Richer senses, such as KO potential, speed and threats, would raise the ceiling.

**Running it**

```bash
npm run showdown
```

```bash
.venv/Scripts/python python/train_showdown.py --mode slime --steps 500000 --envs 8 --out runs/showdown-slime
```

```bash
.venv/Scripts/python python/evolve_slime.py --generations 25 --popsize 12 --workers 10 --out runs/evolve
```

- `npm run showdown` starts the local server on 127.0.0.1:8000, after `cd showdown && npm install`.
- `train_showdown.py` trains the network+slime agent; use `--mode direct` for the control.
- `evolve_slime.py` evolves the slime that plays alone.
- `eval_showdown.py`, `eval_evolved.py`, `record_showdown.py` and `package_showdown.py` evaluate, record replays, and package everything into `models/slime-showdown/` for the page.

The showcase page `showcase/battle.html` replays recorded battles for both slimes. The slime is regrown in the browser from each battle's seed and recorded feeding.

## Analysis (`src/analysis`)

All analysis code is CPU-only and deterministic.

```ts
import { extractGraph, fromTrailGraph, gridGraph, nearestNode, networkMetrics, networkStats, TeroSolver } from './src/analysis';

// Trail map -> network graph and summary statistics
const g = extractGraph(await engine.readTrail(), W, H, { minArea: 30, minSpur: 8 });
// g.nodes: {x, y, degree, kind: 'end' | 'junction' | 'loop'}
// g.edges: {a, b, length, meanTrail, path}
const { stats } = networkStats(trail, W, H, { walls });

// Tero's flow model, on a lattice (here a maze) or on an extracted graph
const fg = gridGraph(W, H, wallMask, 2);            // or fromTrailGraph(g)
const terms = foods.map((f) => nearestNode(fg, f.x, f.y));
const tero = new TeroSolver(fg, { terminals: terms, response: 'sigmoid', mu: 1.8, mode: 'random-source', I0: 2 });
tero.step(500);
const m = networkMetrics(fg, tero.kept(0.05 * Math.max(...tero.D)), terms);
// m: totalLength, relativeCost (vs terminal MST), connected, meanPath, routeFactor, faultTolerance
```

- **`extractGraph`** works in four stages:
  1. It applies a threshold, by default Otsu's method on `log(1 + trail)`, because trail maps are heavy-tailed.
  2. It drops specks.
  3. It thins the mask with Zhang–Suen.
  4. It classifies skeleton pixels by crossing number, traces the edges, prunes short spurs, and merges nodes of degree 2.

  It treats the map as non-wrapping.
- **`networkStats`** and **`thresholdSensitivity`** summarise the graph with the statistics in the table above, normalised by free (non-wall) area per 100×100 px.
- **`TeroSolver`** implements Tero, Kobayashi & Nakagaki (2007) and Tero et al. (2010). Each iteration solves Kirchhoff's equations with Jacobi-preconditioned conjugate gradient and then updates conductivity with `dD/dt = f(|Q|) − D`.
  - With μ = 1, routes of equal length are neutral. On a lattice, that leaves a band of shortest paths. With μ > 1, it collapses to a single path.
  - In the 2010 setup (sigmoid response, random source, many terminals), low `I0` starves distant sinks and the network disconnects.
- **`networkMetrics`** reports the measures from Tero 2010:
  - cost: total length, also relative to the Euclidean MST of the terminals
  - transport: shortest path between terminals compared with straight-line distance
  - fault tolerance: the fraction of links that can fail without disconnecting any terminal

## References

- J. Jones (2010). Characteristics of pattern formation and evolution in approximations of Physarum transport networks. *Artificial Life* 16(2):127–153.
- J. Jones (2011). Influences on the formation and evolution of Physarum polycephalum inspired emergent transport networks. *Natural Computing* 10:1345–1369.
- J. Jones, R. Mayne, A. Adamatzky (2015). Representation of shape mediated by environmental stimuli in Physarum polycephalum and a multi-agent model. arXiv:1511.05862.
- A. Tero, R. Kobayashi, T. Nakagaki (2007). A mathematical model for adaptive transport network in path finding by true slime mold. *J. Theor. Biol.* 244:553–564.
- A. Tero et al. (2010). Rules for biologically inspired adaptive network design. *Science* 327:439–442.
- M. Jarzynski, M. Olano (2020). Hash functions for GPU rendering. *JCGT* 9(3).

## Not done yet

- **Exact random-order exclusion on WebGPU.** Possible with ranked, multi-pass conflict resolution; until then the GPU differs as described above.
- **Real photo pipeline and physical units** for fitting to images of real *Physarum*.
- **Jones's optional extras:** random sensor offset per step, inertial movement, light-irradiation damping.
- **Interpolated sensing.** Sensors read a single cell and diffusion uses a square window, so directions along the grid and diagonals are slightly favoured.
- **Automated GPU tests.** WebGPU and WebGL2 are checked by hand in the browser (`/compare.html`).
- **Adaptive population on WebGL2.**
- **Multiple species.** The species word is used only for flags; every agent shares one trail map.
- **Edge bundling.** Graph extraction is the input it needs; the bundling step isn't built.
- **Wrapping in graph extraction.** On a torus, edges that cross the map border are cut.
- **Rust port of the CPU reference.**
- **Repellents for Pong.** The trail is unsigned, so a policy can only pull the slime, not push it. A signed trail or a separate repellent field would give it a second control.
