# Learning exercises

A guided path into this codebase. The exercises build on each other, and most of them leave behind something the project actually needs, so the work isn't throwaway.

**How to work**
- Make a branch per exercise (`git switch -c ex3-straightness`), commit as you go, and open a pull request when you're done so it can be reviewed.
- Run `npm test` before every commit. Exercises that change code say which test proves they work.
- Try each step yourself before asking for help. When you're stuck for more than about 20 minutes, ask, and say what you've tried.
- Answers to the "check yourself" questions are at the bottom. Don't peek until you've written your own.

---

## Part 1: Get a feel for it (no code)

### 1. Parameter safari
**Why:** fitting parameters is the main project. You need intuition for what each one does.

1. Run `npm run dev` and open the demo. Pick the **Random** scene, tick **One agent per cell**, and choose **20k** agents.
2. For each of `SD`, `SA`, `RA` and `decay`, **first write down a prediction**, then try a low and a high value and note what happens to the network: finer or coarser, stable or changing, branching or merging.
3. Press **Extract graph** at each setting and note the junction count and total length.

**Done when:** you have a table (parameter, value, prediction, what happened, junctions, length), plus two sentences on which parameter changed the network's scale most.

### 2. Read the model
**Why:** everything else is built around about 120 lines.

Read `agentPass` and `diffusePass` in `src/engine/cpu.ts`, then answer:

- **Q1.** An agent's left sensor reads 8, forward 3, right 8. What does it do, and where does that randomness come from?
- **Q2.** Why are deposits applied in a second loop after all agents have moved, instead of immediately?
- **Q3.** What does the `order` array do, and why is it only built when exclusion is on?
- **Q4.** With `wrap: false`, a cell next to the map edge loses trail faster than a cell in the middle. Which lines cause that, and why is it there?
- **Q5.** The trail is stored as `Uint32Array` scaled by 1024 instead of floats. Give one reason.

---

## Part 2: Small, real changes

### 3. A new statistic: edge straightness
**Why:** real *Physarum* tubes are fairly straight; simulated ones can be wiggly. Straightness may be a good fitting target.

Add `straightness` to `NetworkStats` in `src/analysis/stats.ts`: for each edge, (straight-line distance between its two nodes) ÷ (edge length), averaged over edges with distinct endpoints. A straight edge scores 1; a winding one less.

- **Read:** `graphStats` in `src/analysis/stats.ts`, and `GraphEdge` and `GraphNode` in `src/analysis/graph.ts`.
- **Test:** add a case to `tests/stats.test.ts`. On the 3×3 grid it should be very close to 1. Then draw a zig-zag and check it's clearly lower.
- **Then:** rerun `npm run batch -- configs/stat-selection.json` and `npm run stat-report -- runs/stat-selection/results.jsonl`. Where does straightness rank?

**Done when:** the tests pass, and the PR description says where it ranked and whether you'd use it.

### 4. Your first sweep
**Why:** this is exactly the loop the fitting project runs, just by hand.

1. Write `configs/decay-ra.json`: 160×160, the Jones preset (density 0.15, exclusion on, SA 22.5, SD 9), sweeping `decay` over [0.05, 0.1, 0.2] and `RA` over [22.5, 45, 67.5], with 3 seeds and 1,500 steps.
2. Run it and open `runs/decay-ra/results.csv` in a spreadsheet.
3. Make one chart: `lengthDensity` against `RA`, one line per `decay` value, with error bars from the seeds.

**Done when:** you have the chart, plus a paragraph on what `decay` and `RA` do to the network. Does it match what you predicted in exercise 1?

### 5. Fix a trap in the API
**Why:** `setObstacles()` doesn't move agents, so a script that forgets to call `reset()` afterwards starts with agents inside walls. The demo and the batch runner remember to; your own scripts may not.

Change `setObstacles` on **all three backends** (`cpu.ts`, `webgpu.ts`, `webgl2.ts`) so that agents found inside a wall are moved to a random free cell. Don't respawn everyone: callers who add a wall mid-run expect the rest to carry on.

- **Test:** in `tests/cpu.test.ts`, spawn, add a maze with `setObstacles` (no `reset`), and check no live agent sits in a wall.
- **Check the GPU versions** in the browser with `/compare.html` and the console (`await import('/src/engine/index.ts')`).

**Done when:** the test passes and the GPU behaviour matches.

---

## Part 3: Bigger pieces

### 6. Jones's random sensor offset
**Why:** Jones et al. (2015, section 7.1) pick the sensor offset at random from a range for each agent at each step, which removes artefacts in large blobs. It's part of the published model and we don't have it.

Add an optional `SDrange: [min, max]` parameter to the CPU engine. When set, each agent draws its sensor distance for the step from that range, using a **new random stream** (see `STREAM` in `src/engine/rng.ts` and how `move` and `birth` are used).

- **Test:** `SDrange: [9, 9]` must give exactly the same trail as `SD: 9`. Also check that a wide range changes the result.
- **Stretch:** add it to WebGPU too, and check its first-step trail still matches the CPU's.

### 7. Same numbers in Python
**Why:** the fitting code may end up in Python, and reproducibility means Python must be able to regenerate the engine's random numbers.

Port `pcg`, `hash3`, `streamKey` and `rand01` from `src/engine/rng.ts` to a small Python module (`tools/rng.py`). JavaScript's `Math.imul` and `>>> 0` mean 32-bit unsigned arithmetic, so mask with `& 0xFFFFFFFF` after every multiply and add.

- **Test:** print `hash3(i, i // 7, 99)` for i in 0..9 from both languages (in TypeScript, use a quick vitest case or `npx tsx -e`) and check they match exactly.

**Done when:** a Python test compares 1,000 values against a list exported from TypeScript.

### 8. Stretch: graph extraction on a torus
**Why:** on a wrapping map, strands crossing the border are cut in two, which inflates `ends` and distorts edge lengths.

Make `extractGraph` handle `wrap: true`: thinning and tracing must treat the left and right edges (and top and bottom) as neighbours. This one is hard. Start by writing a failing test with a ring that crosses the border.

---

## Check yourself: answers

<details>
<summary>Q1</summary>

Forward (3) is lower than both sides (8 and 8), so it turns randomly left or right by `RA`. The coin flip is `rand01(h) < 0.5`, where `h = hash3(i, frame, key)` and the key is the movement stream for this seed. The same agent at the same frame with the same seed always makes the same choice.
</details>

<details>
<summary>Q2</summary>

So every agent senses the same trail: the one from the start of the step. If deposits were applied straight away, agents processed later would see deposits from earlier agents in the same step, and the result would depend on processing order. Jones's scheduler senses for everyone before anyone deposits, and the GPU can only do it this way.
</details>

<details>
<summary>Q3</summary>

It's a random permutation of the agents, reshuffled every step, so they move in random order, as in Jones's scheduler. Order only matters when moves can conflict, which happens only with exclusion (two agents wanting the same cell). Without exclusion every agent's move is independent, so the shuffle would cost time and change nothing.
</details>

<details>
<summary>Q4</summary>

In `diffusePass`, the `n += 2 * r + 1` and `n++` branches for out-of-bounds neighbours: they count off-map cells in the mean without adding any trail, as if those cells held zero. Jones's fixed boundaries absorb chemoattractant at the edges, so this matches the published model.
</details>

<details>
<summary>Q5</summary>

Either reason is fine:
- On the GPU, many agents deposit into the same cell at once, which needs atomic adds, and WebGPU only has atomic adds for integers.
- Integer addition gives the same result in any order, so the totals don't depend on which agent deposits first. Floating-point addition does depend on order.

Using the same representation on the CPU keeps the backends comparable.
</details>
