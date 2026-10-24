"""Train a policy that battles on Pokémon Showdown through a slime (or, for comparison, without one).

    .venv/Scripts/python python/train_showdown.py --mode slime --steps 1000000 --envs 7 --out runs/showdown-slime

Needs the local server running:  node showdown/node_modules/pokemon-showdown/pokemon-showdown start --no-security 8000
Half the environments face the random bot and half the max-base-power bot. Saves the model,
a Monitor log with a "won" column, and the settings to --out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from slime_showdown import SlimeShowdownEnv
from slime_showdown.env import REPO


def make_env(i: int, mode: str, opponent: str):
    return lambda: SlimeShowdownEnv(mode=mode, opponent=opponent, seed_offset=i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["slime", "direct"], default="slime")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--envs", type=int, default=7)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opponents", default="random,maxpower", help="comma list, assigned round-robin to environments")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    opps = args.opponents.split(",")
    venv = VecMonitor(
        SubprocVecEnv([make_env(i, args.mode, opps[i % len(opps)]) for i in range(args.envs)]),
        str(out / "monitor"),
        info_keywords=("won",),
    )
    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=256,
        batch_size=512,
        n_epochs=8,
        gamma=0.99,
        gae_lambda=0.95,
        learning_rate=3e-4,
        ent_coef=0.005,
        policy_kwargs={"net_arch": [128, 128]},
        seed=args.seed,
        verbose=1,
    )
    t0 = time.time()
    checkpoints = [args.steps // 4, args.steps // 2, 3 * args.steps // 4]
    done = 0
    for c in checkpoints + [args.steps]:
        model.learn(total_timesteps=c - done, reset_num_timesteps=done == 0, progress_bar=False)
        done = c
        model.save(out / (f"model_{c}" if c != args.steps else "model"))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    (out / "train.json").write_text(json.dumps({
        "mode": args.mode, "steps": args.steps, "envs": args.envs, "opponents": opps, "seed": args.seed,
        "git_commit": commit, "git_dirty": dirty, "seconds": round(time.time() - t0, 1),
    }, indent=2))
    venv.close()
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
