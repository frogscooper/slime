"""Evolve a slime that battles on its own: no neural network, only the slime and fixed senses.

    .venv/Scripts/python python/evolve_slime.py --generations 25 --popsize 12 --workers 10 --out runs/evolve

The genome (24 numbers, CMA-ES in [0, 1]^24) sets the slime's physiology (sensor angle and
distance, rotation, decay, density, steps per decision, food scale), its shape (an inner wall
ring and one gate width per site) and the sensitivities of the fixed sensing rule
(slime_showdown/sense.py). Fitness per battle is a win (1) plus a quarter of the knockout
margin, averaged over battles against the max-base-power and heuristic bots.
Writes evals.csv (every evaluation), generations.csv, best.json and, after a re-test of the top
genomes on fresh battles, champion.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from slime_showdown.env import REPO
from slime_showdown.sense import SENSITIVITIES

# (name, low, high) for each gene; the genome lives in [0, 1] and is scaled to these ranges.
GENES = (
    [("SA", 0, 90), ("RA", 0, 90), ("SD", 2, 20), ("decay", 0.02, 0.4), ("density", 0.02, 0.12),
     ("steps", 30, 150), ("foodMax", 30, 300), ("wallRadius", 0, 0.3)]
    + [(f"gate{i}", 0, 14) for i in range(10)]
    + [("damage", 0, 2), ("status", 0, 1), ("switch_bias", -1, 1), ("matchup", -1, 2), ("health", -1, 1), ("rescue", -1, 1)]
)
assert [g[0] for g in GENES[-6:]] == SENSITIVITIES


def decode(x) -> dict:
    v = {name: lo + float(np.clip(xi, 0, 1)) * (hi - lo) for (name, lo, hi), xi in zip(GENES, x)}
    wall = v["wallRadius"] if v["wallRadius"] >= 0.08 else 0.0  # too small to matter: no wall
    brain = {
        "density": v["density"],
        "stepsPerDecision": int(round(v["steps"])),
        "foodMax": v["foodMax"],
        "wallRadius": wall,
        "gates": [v[f"gate{i}"] for i in range(10)],
        "params": {"SA": v["SA"], "RA": v["RA"], "SD": v["SD"], "decay": v["decay"]},
    }
    return {"brain": brain, "senses": {k: v[k] for k in SENSITIVITIES}, "genes": v}


def play(genome: dict, opponent: str, battles: int, slot: int, use_slime: bool = True) -> dict:
    """Play battles with a decoded genome. use_slime=False takes the strongest food instead."""
    from slime_showdown import SlimeShowdownEnv
    from slime_showdown.sense import food

    env = SlimeShowdownEnv(mode="slime" if use_slime else "direct", opponent=opponent, brain_config=genome["brain"], seed_offset=slot)
    wins = 0
    score = 0.0
    for _ in range(battles):
        env.reset()
        done = False
        info = {}
        while not done:
            strengths = food(env.inner_env.battle1, genome["senses"])
            _, _, term, trunc, info = env.step(strengths.astype(np.float32))
            done = term or trunc
        battle = env.inner_env.battle1
        won = bool(info.get("won", False))
        mine = sum(p.fainted for p in battle.team.values())
        theirs = sum(p.fainted for p in battle.opponent_team.values())
        wins += won
        score += won + 0.25 * (theirs - mine) / 6
    stats = dict(env.stats)
    env.close()
    return {"opponent": opponent, "battles": battles, "wins": wins, "score": score, "slime": stats}


def evaluate(args: tuple) -> dict:
    x, slot, battles = args
    g = decode(x)
    t0 = time.time()
    half = battles // 2
    parts = [play(g, "maxpower", half, slot), play(g, "heuristics", battles - half, slot + 50_000)]
    n = sum(p["battles"] for p in parts)
    return {
        "fitness": sum(p["score"] for p in parts) / n,
        "win_rate": sum(p["wins"] for p in parts) / n,
        "per_opponent": {p["opponent"]: p["wins"] / p["battles"] for p in parts},
        "seconds": round(time.time() - t0, 1),
    }


def main():
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=25)
    ap.add_argument("--popsize", type=int, default=12)
    ap.add_argument("--battles", type=int, default=30, help="per evaluation, split between the two opponents")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--retest", type=int, default=3, help="top genomes re-tested at the end")
    ap.add_argument("--retest-battles", type=int, default=80)
    ap.add_argument("--out", default="runs/evolve")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    es = cma.CMAEvolutionStrategy(
        [0.5] * len(GENES), 0.25,
        {"bounds": [0, 1], "popsize": args.popsize, "seed": args.seed, "verbose": -9},
    )
    evals = open(out / "evals.csv", "w", newline="")
    ew = csv.writer(evals)
    ew.writerow(["generation", "index", "fitness", "win_rate", "maxpower", "heuristics", "seconds", "genome"])
    gens = open(out / "generations.csv", "w", newline="")
    gw = csv.writer(gens)
    gw.writerow(["generation", "best_fitness", "mean_fitness", "best_win_rate", "minutes"])
    history: list[tuple[float, list[float]]] = []
    t0 = time.time()
    slot = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for gen in range(args.generations):
            xs = es.ask()
            jobs = [(x, slot + i, args.battles) for i, x in enumerate(xs)]
            slot += len(xs)
            res = list(pool.map(evaluate, jobs))
            # CMA-ES minimises, so pass negative fitness.
            es.tell(xs, [-r["fitness"] for r in res])
            for i, (x, r) in enumerate(zip(xs, res)):
                ew.writerow([gen, i, round(r["fitness"], 4), round(r["win_rate"], 4), r["per_opponent"]["maxpower"],
                             r["per_opponent"]["heuristics"], r["seconds"], json.dumps([round(float(v), 5) for v in x])])
                history.append((r["fitness"], list(map(float, x))))
            evals.flush()
            fits = [r["fitness"] for r in res]
            b = int(np.argmax(fits))
            gw.writerow([gen, round(fits[b], 4), round(float(np.mean(fits)), 4), round(res[b]["win_rate"], 4), round((time.time() - t0) / 60, 1)])
            gens.flush()
            best = max(history, key=lambda h: h[0])
            (out / "best.json").write_text(json.dumps({"fitness": best[0], "x": best[1], **decode(best[1])}, indent=2))
            print(f"gen {gen}: best {fits[b]:.3f} (wins {res[b]['win_rate']:.0%}), mean {np.mean(fits):.3f}, "
                  f"{(time.time() - t0) / 60:.0f} min", flush=True)

        # Winner's curse: re-test the top genomes on fresh battles and keep the best of those.
        top = sorted(history, key=lambda h: -h[0])[: args.retest]
        jobs = [(x, 900_000 + i * 1000, args.retest_battles) for i, (_, x) in enumerate(top)]
        retest = list(pool.map(evaluate, jobs))
    k = int(np.argmax([r["fitness"] for r in retest]))
    champ = {"fitness_search": top[k][0], "retest": retest[k], "x": top[k][1], **decode(top[k][1]),
             "retested": [{"fitness_search": t[0], **r} for t, r in zip(top, retest)],
             "minutes": round((time.time() - t0) / 60, 1)}
    (out / "champion.json").write_text(json.dumps(champ, indent=2))
    print(f"champion: re-test win rate {retest[k]['win_rate']:.0%} {retest[k]['per_opponent']}")


if __name__ == "__main__":
    main()
