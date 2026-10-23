# Slime engine

Agent-based Physarum model (Jones 2010) with three interchangeable backends:

| Backend | File | Notes |
| --- | --- | --- |
| CPU reference | `src/engine/cpu.ts` | Deterministic and bit-identical across runs. Runs headless in Node. Use it to validate results. |
| WebGPU | `src/engine/webgpu.ts`, `src/engine/wgsl.ts` | Compute passes, with atomic fixed-point deposits into a storage buffer. One GPU device is shared by every engine. |
| WebGL2 | `src/engine/webgl2.ts` | Agents are kept in float textures. Deposits are drawn as `gl.POINTS` with additive blending. Needs `EXT_color_buffer_float`. |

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

## API

```ts
import { createEngine, makeMaze } from './src/engine';

const engine = await createEngine(canvas, {
  backend: 'auto',            // 'webgpu' | 'webgl2' | 'cpu' | 'auto' (tries them in that order)
  width: 640, height: 360,    // trail-map size
  agents: 200_000,
  seed: 1, spawn: 'random', wrap: true,
  exclusion: false,           // Jones's one-agent-per-cell rule
  population: false,          // true or {gw, gmin, gmax, gf, sw, smin, smax, sf}: birth and death
  capacity: undefined,        // agent slots when population is on (default: 30% of cells)
  params: { SA: 45, RA: 45, SD: 9, step: 1, deposit: 5, decay: 0.1, diffuse: 1 },
});

engine.setParams({ SD: 20 });
engine.setObstacles(maskOrImage);           // Uint8Array W*H mask, or an image (opaque dark pixels are walls)
engine.addFood(x, y, strength, radius);     // adds `strength` trail per step; 0 removes it
engine.step(n); engine.render();
const { rows, total } = await engine.readMass({ x, y, w, h });  // per-row sums, async readback
const trail = await engine.readTrail();     // whole map as Float32Array
const live = await engine.readPopulation(); // live agents (changes with adaptive population)
engine.destroy();
```

For headless runs, construct `new CpuEngine(opts)` directly without a canvas. It also exposes `readMassSync`, `readTrailSync` and `rawTrail()` (the fixed-point values) for exact comparisons.

## Model, per step

1. **Agent pass.** Each agent senses the trail at forward, left and right (distance `SD`, angle ±`SA`) and turns by `RA`: it goes straight if forward is strongest, turns randomly if both sides beat forward, and otherwise turns toward the stronger side. It then moves `step` px. If the move would enter a wall or leave a non-wrapping map, the agent stays put, picks a random heading, and deposits nothing. Otherwise it deposits `deposit` at its new cell. Randomness comes from a PCG hash of (agent id, frame, seed), and the same function is used in TS, WGSL and GLSL.
2. **Diffuse/decay pass.** A 3×3 mean over the non-wall neighbours is blended by `diffuse`, multiplied by `1 - decay`, and then food is added. Walls are forced to 0. The result goes to the other buffer, and the buffers swap.
3. **Render.** `1 - exp(-trail * gain)` is mapped through a colour ramp. Walls are grey and food is pink.

With `exclusion: true`, a move into an occupied cell fails in the same way as a move into a wall. This is the rule from Jones's paper. Keep occupancy at roughly 2–15% of cells. Above about 30%, agents gridlock and the trail turns into uniform noise.

### Adaptive population (birth and death)

With `population` set, the agent count changes over time. It can range from 0 up to `capacity` slots, and empty slots are flagged with a `DEAD` bit in the agent's species word. The checks run after diffusion:

- **Every `sf` steps:** an agent dies if the number of agents in the `sw`×`sw` window around it (itself included) is outside `[smin, smax]`.
- **Every `gf` steps:** if the count in the `gw`×`gw` window is within `[gmin, gmax]`, the agent puts a child in a random empty neighbouring cell. The child gets a random heading. If there is no empty neighbour, no child is created.

Both rules are synchronous: the window counts are taken for every agent first, then acted on. That makes the outcome independent of agent order, matching how movement works.

The defaults are `gw 9, gmin 0, gmax 10, gf 5, sw 5, smin 0, smax 24, sf 5`. These are the values commonly quoted from Jones's papers; check them against the paper you cite. With these defaults, growth stops once a 9×9 window holds about 10 agents, and agents die only when their 5×5 window is completely full.

Adaptive population is normally combined with `exclusion` and a small seed population. The demo sets both when you tick the box.

Support by backend:

- **CPU:** deterministic. Birth-cell conflicts go to the lower agent index.
- **WebGPU:** uses mark and apply passes, a free-slot stack and a birth queue. Agents claim cells atomically.
- **WebGL2:** not supported, because placing children needs a scatter into free slots. Construction throws, and `backend: 'auto'` falls back to the CPU.

From the same seed, the CPU and WebGPU populations follow each other statistically: within about 1% with deaths off, and within a few percent with the defaults.

On an open torus, diffusion conserves mass, so total trail converges to `N·deposit·(1-decay)/decay`. The tests check the CPU against this value, and the compare page checks every backend.

### Backend differences

- **CPU**: every agent senses the trail as it was at the start of the step, then all deposits are applied. The result doesn't depend on agent order. With exclusion on, conflicts are settled in agent-index order, so runs stay deterministic.
- **WebGL2**: has the same synchronous semantics. Its trail uses float instead of fixed point. After one step it matches the CPU on every cell. Exclusion is only approximate here. Without atomics, an agent only sees which cells were occupied at the start of the step, so two agents can move into the same empty cell in one step.
- **WebGPU**: deposits atomically into the buffer that other agents are sensing, as the design specified. A few agents therefore see deposits from the same frame, and runs are not bit-identical. After one step about 99.6% of cells match the CPU. Exclusion is exact: agents claim cells with `atomicCompareExchangeWeak` on an occupancy buffer, and the first agent to arrive wins.

All backends start from the same CPU-generated agents. Later runs diverge, because the model is chaotic, but they match statistically: steady-state mass agrees to within about 0.02%.

## Analysis (`src/analysis`)

All analysis code is CPU-only and deterministic.

```ts
import { extractGraph, fromTrailGraph, gridGraph, nearestNode, networkMetrics, TeroSolver } from './src/analysis';

// Trail map -> network graph
const g = extractGraph(await engine.readTrail(), W, H, { minArea: 30, minSpur: 8 });
// g.nodes: {x, y, degree, kind: 'end' | 'junction' | 'loop'}
// g.edges: {a, b, length, meanTrail, path}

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
- **`TeroSolver`** implements Tero, Kobayashi & Nakagaki (2007) and Tero et al. (2010). Each iteration solves Kirchhoff's equations with Jacobi-preconditioned conjugate gradient and then updates conductivity with `dD/dt = f(|Q|) − D`.
  - With μ = 1, routes of equal length are neutral. On a lattice, that leaves a band of shortest paths. With μ > 1, it collapses to a single path.
  - In the 2010 setup (sigmoid response, random source, many terminals), low `I0` starves distant sinks and the network disconnects.
- **`networkMetrics`** reports the measures from Tero 2010:
  - cost: total length, also relative to the Euclidean MST of the terminals
  - transport: shortest path between terminals compared with straight-line distance
  - fault tolerance: the fraction of links that can fail without disconnecting any terminal

## Not done yet

- **Adaptive population on WebGL2.** It isn't supported; see above.
- **Multiple species.** The agent struct has a `species: u32` field, but it is always 0 and every agent shares one trail map.
- **Edge bundling.** The graph extraction is the input it needs, but the bundling step itself isn't built.
- **Wrapping in graph extraction.** On a torus, edges that cross the map border are cut.
- **Rust port of the CPU reference.** The TypeScript version is deterministic and runs in Node.
- **Storage choice.** Obstacles and food are stored in storage buffers or textures, not sampled textures, because they are only ever read per texel.
