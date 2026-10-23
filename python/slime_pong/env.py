"""Gymnasium wrapper around the TypeScript Pong environment (src/pong/env.ts).

Each SlimePongEnv starts its own Node process (scripts/pong-server.ts) and talks to it in JSON
lines, so vectorised training gets one simulation process per environment for free.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

REPO = Path(__file__).resolve().parents[2]


class SlimePongEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: dict[str, Any] | None = None, seed_offset: int = 0):
        super().__init__()
        self._proc = subprocess.Popen(
            ["node", "--import", "tsx", "scripts/pong-server.ts"],
            cwd=REPO,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        info = self._call({"cmd": "make", "config": config or {}})
        self.config = info["config"]
        self.observation_space = gym.spaces.Box(-4.0, 4.0, shape=(info["obsSize"],), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(info["nActions"])
        self._seed_offset = seed_offset
        self._episode = 0
        self.last_seed: int | None = None

    def _call(self, msg: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin and self._proc.stdout
        self._proc.stdin.write(json.dumps(msg) + "\n")
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("pong server exited")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is None:
            # Deterministic episode seeds per environment instance, distinct across instances.
            seed = 1_000_000 * (self._seed_offset + 1) + self._episode
        self._episode += 1
        self.last_seed = int(seed)
        reply = self._call({"cmd": "reset", "seed": self.last_seed})
        return np.asarray(reply["obs"], dtype=np.float32), {"seed": self.last_seed}

    def step(self, action):
        r = self._call({"cmd": "step", "action": int(action)})
        obs = np.asarray(r["obs"], dtype=np.float32)
        return obs, float(r["reward"]), bool(r["terminated"]), bool(r["truncated"]), r["info"]

    def baseline_action(self, name: str) -> int:
        """Action a hand-coded policy (center, random, follow, intercept) would take now."""
        return int(self._call({"cmd": "baseline", "name": name})["action"])

    def close(self):
        if self._proc.poll() is None:
            try:
                self._call_nowait({"cmd": "close"})
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()

    def _call_nowait(self, msg: dict[str, Any]):
        assert self._proc.stdin
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()
