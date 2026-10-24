"""Compare a trained policy with the hand-coded baselines on the same held-out seeds.

    .venv/Scripts/python python/evaluate.py --model runs/pong-ppo/model --episodes 20

Also writes replay files (seed, config and actions per episode) that the /pong.html page can
replay exactly, since the simulation is deterministic for a given seed and action sequence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from slime_pong import SlimePongEnv
from slime_pong.env import REPO

BASELINES = ["center", "random", "follow", "intercept"]
FIRST_SEED = 900_001  # held out: training seeds start at 1,000,000


def run(env: SlimePongEnv, seed: int, act) -> dict:
    obs, _ = env.reset(seed=seed)
    actions: list[int] = []
    done = False
    info = {}
    while not done:
        a = act(obs)
        actions.append(a)
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    return {"seed": seed, "hits": info["hits"], "misses": info["misses"], "actions": actions}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="trained model (omit to score baselines only)")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--config", help="JSON file with PongConfig overrides")
    ap.add_argument("--out", default=None, help="folder for results and replays (default: model folder)")
    ap.add_argument("--no-baselines", action="store_true", help="score only the trained model")
    args = ap.parse_args()

    config = json.loads(Path(args.config).read_text()) if args.config else {}
    env = SlimePongEnv(config)
    seeds = [FIRST_SEED + i for i in range(args.episodes)]
    policies = {} if args.no_baselines else {
        name: (lambda name: lambda obs: env.baseline_action(name))(name) for name in BASELINES
    }
    if args.model:
        model = PPO.load(args.model)
        policies["ppo"] = lambda obs: int(model.predict(obs, deterministic=True)[0])

    out = Path(args.out) if args.out else (Path(args.model).parent if args.model else REPO / "runs" / "pong-baselines")
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, act in policies.items():
        eps = [run(env, s, act) for s in seeds]
        hits = sum(e["hits"] for e in eps)
        misses = sum(e["misses"] for e in eps)
        rates = [e["hits"] / max(1, e["hits"] + e["misses"]) for e in eps]
        summary[name] = {
            "hit_rate": hits / max(1, hits + misses),
            "hit_rate_sd": float(np.std(rates)),
            "return_per_episode": (hits - misses) / len(eps),
        }
        print(f"{name:10s} hit rate {100 * summary[name]['hit_rate']:5.1f}%  "
              f"(per-episode sd {100 * summary[name]['hit_rate_sd']:4.1f})  return/ep {summary[name]['return_per_episode']:+.2f}")
        (out / f"replay-{name}.json").write_text(json.dumps({"policy": name, "config": env.config, "episodes": eps}))
    (out / "eval.json").write_text(json.dumps({"seeds": seeds, "config": env.config, "results": summary}, indent=2))
    env.close()


if __name__ == "__main__":
    main()
