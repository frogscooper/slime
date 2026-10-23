"""Train a PPO policy that plays slime Pong by placing food (model A).

    .venv/Scripts/python python/train.py --steps 1000000 --envs 12 --out runs/pong-ppo

Saves the model, the config and a Monitor log of episode returns to --out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from slime_pong import SlimePongEnv
from slime_pong.env import REPO


def make_env(i: int, config: dict):
    return lambda: SlimePongEnv(config, seed_offset=i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--envs", type=int, default=12)
    ap.add_argument("--out", default="runs/pong-ppo")
    ap.add_argument("--config", help="JSON file with PongConfig overrides")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(args.config).read_text()) if args.config else {}

    venv = VecMonitor(SubprocVecEnv([make_env(i, config) for i in range(args.envs)]), str(out / "monitor"))
    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=256,
        batch_size=512,
        n_epochs=8,
        gamma=0.98,
        gae_lambda=0.95,
        learning_rate=3e-4,
        ent_coef=0.01,
        policy_kwargs={"net_arch": [128, 128]},
        seed=args.seed,
        verbose=1,
    )
    t0 = time.time()
    model.learn(total_timesteps=args.steps, progress_bar=False)
    model.save(out / "model")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    (out / "train.json").write_text(
        json.dumps(
            {"steps": args.steps, "envs": args.envs, "seed": args.seed, "config": config,
             "git_commit": commit, "git_dirty": dirty, "seconds": round(time.time() - t0, 1)},
            indent=2,
        )
    )
    venv.close()
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
