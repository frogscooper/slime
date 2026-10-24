"""Train a PPO policy that plays slime Pong by placing food (model A).

    .venv/Scripts/python python/train.py --steps 1000000 --envs 12 --out runs/pong-ppo

Saves to --out: the final model, the best model on fixed validation seeds (best_model.zip),
validation scores over time (validation.csv), the config, and a Monitor log of episode returns.
Seeds: training episodes use 1,000,000+, validation 800,001+, and evaluate.py's test set 900,001+.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from slime_pong import SlimePongEnv
from slime_pong.env import REPO

VALIDATION_SEED = 800_001


def make_env(i: int, config: dict):
    return lambda: SlimePongEnv(config, seed_offset=i)


def hit_rate(model: PPO, env: SlimePongEnv, seeds: list[int]) -> float:
    hits = misses = 0
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        done = False
        info = {}
        while not done:
            obs, _, term, trunc, info = env.step(int(model.predict(obs, deterministic=True)[0]))
            done = term or trunc
        hits += info["hits"]
        misses += info["misses"]
    return hits / max(1, hits + misses)


class Validation(BaseCallback):
    """Score the deterministic policy on fixed seeds every `every` steps; keep the best model."""

    def __init__(self, config: dict, out: Path, every: int, episodes: int):
        super().__init__()
        self.env = SlimePongEnv(config)
        self.out = out
        self.every = every
        self.seeds = [VALIDATION_SEED + i for i in range(episodes)]
        self.best = -1.0
        self.next = every
        (out / "validation.csv").write_text("timesteps,hit_rate\n")

    def _on_training_start(self):
        # A resumed model starts counting from its earlier total, not from zero.
        self.next = self.num_timesteps + self.every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.next += self.every
            rate = hit_rate(self.model, self.env, self.seeds)
            with open(self.out / "validation.csv", "a") as f:
                f.write(f"{self.num_timesteps},{rate:.4f}\n")
            if rate > self.best:
                self.best = rate
                self.model.save(self.out / "best_model")
            print(f"validation @ {self.num_timesteps}: hit rate {100 * rate:.1f}% (best {100 * self.best:.1f}%)", flush=True)
        return True

    def _on_training_end(self):
        self.env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--envs", type=int, default=12)
    ap.add_argument("--out", default="runs/pong-ppo")
    ap.add_argument("--config", help="JSON file with PongConfig overrides")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-steps", type=int, default=256, help="rollout length per environment")
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--resume", help="continue training this model (its config must match)")
    ap.add_argument("--validate-every", type=int, default=500_000)
    ap.add_argument("--validate-episodes", type=int, default=10)
    args = ap.parse_args()

    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(args.config).read_text()) if args.config else {}

    venv = VecMonitor(SubprocVecEnv([make_env(i, config) for i in range(args.envs)]), str(out / "monitor"))
    if args.resume:
        model = PPO.load(args.resume, env=venv)
    else:
        model = PPO(
            "MlpPolicy",
            venv,
            n_steps=args.n_steps,
            batch_size=512,
            n_epochs=8,
            gamma=args.gamma,
            gae_lambda=0.95,
            learning_rate=3e-4,
            ent_coef=0.01,
            policy_kwargs={"net_arch": [128, 128]},
            seed=args.seed,
            verbose=1,
        )
    t0 = time.time()
    model.learn(
        total_timesteps=args.steps,
        callback=Validation(config, out, args.validate_every, args.validate_episodes),
        reset_num_timesteps=not args.resume,
        progress_bar=False,
    )
    model.save(out / "model")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    (out / "train.json").write_text(
        json.dumps(
            {"steps": args.steps, "envs": args.envs, "seed": args.seed, "config": config,
             "n_steps": args.n_steps, "gamma": args.gamma, "resumed_from": args.resume,
             "git_commit": commit, "git_dirty": dirty, "seconds": round(time.time() - t0, 1)},
            indent=2,
        )
    )
    venv.close()
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
