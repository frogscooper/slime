"""Pokémon Showdown with a slime making the decisions.

The policy outputs how strongly to feed each of 10 choices (6 switches, 4 moves). In "slime"
mode a slime simulation (src/brain/slime-brain.ts, one Node process per environment) turns that
into the actual choice: whichever legal food site gathers the most slime. In "direct" mode the
strongest legal feeding is chosen, which is the same policy without the slime, for comparison.
Battles run against a local Showdown server (showdown/), never the public one.
"""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from poke_env import AccountConfiguration, LocalhostServerConfiguration
from poke_env.environment import SingleAgentWrapper, SinglesEnv
from poke_env.player import MaxBasePowerPlayer, RandomPlayer, SimpleHeuristicsPlayer

from .features import N_FEATURES, features

REPO = Path(__file__).resolve().parents[2]
N_CHOICES = 10
OPPONENTS = {"random": RandomPlayer, "maxpower": MaxBasePowerPlayer, "heuristics": SimpleHeuristicsPlayer}


class BattleEnv(SinglesEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        space = gym.spaces.Box(-1.0, 2.0, shape=(N_FEATURES,), dtype=np.float32)
        self.observation_spaces = {agent: space for agent in self.possible_agents}

    def calc_reward(self, battle) -> float:
        return self.reward_computing_helper(battle, fainted_value=2.0, hp_value=1.0, victory_value=30.0)

    def embed_battle(self, battle):
        return features(battle)


class SlimeBrain:
    """Client for scripts/brain-server.ts."""

    def __init__(self, config: dict | None = None):
        self.proc = subprocess.Popen(
            ["node", "--import", "tsx", "scripts/brain-server.ts"],
            cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        self.config = self.call({"cmd": "make", "config": config or {}})["config"]

    def call(self, msg: dict) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(msg) + "\n")
        reply = json.loads(self.proc.stdout.readline())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def close(self):
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin
                self.proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


class SlimeShowdownEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, mode: str = "slime", opponent: str = "random", brain_config: dict | None = None, seed_offset: int = 0):
        super().__init__()
        assert mode in ("slime", "direct")
        self.mode = mode
        tag = f"{mode[0]}{seed_offset}{random.randint(0, 99999)}"
        self.inner_env = BattleEnv(
            account_configuration1=AccountConfiguration(f"slm{tag}a", None),
            account_configuration2=AccountConfiguration(f"slm{tag}b", None),
            battle_format="gen9randombattle",
            server_configuration=LocalhostServerConfiguration,
            strict=False,
        )
        self.opponent_name = opponent
        opp = OPPONENTS[opponent](battle_format="gen9randombattle", start_listening=False)
        self.inner = SingleAgentWrapper(self.inner_env, opp)
        self.observation_space = gym.spaces.Box(-1.0, 2.0, shape=(N_FEATURES,), dtype=np.float32)
        self.action_space = gym.spaces.Box(0.0, 1.0, shape=(N_CHOICES,), dtype=np.float32)
        self.brain = SlimeBrain(brain_config) if mode == "slime" else None
        self._seed_offset = seed_offset
        self._episode = 0
        self._mask = np.zeros(26, dtype=np.int8)
        self.stats = {"decisions": 0, "overridden": 0, "undecided": 0}

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        obs, info = self.inner.reset(seed=seed)
        if self.brain:
            # Each battle starts with a fresh slime.
            self.last_brain_seed = 1_000_000 * (self._seed_offset + 1) + self._episode
            self.brain.call({"cmd": "reset", "seed": self.last_brain_seed})
        self._episode += 1
        return self._unpack(obs), info

    def _unpack(self, obs) -> np.ndarray:
        # poke-env returns {"observation": features, "action_mask": 26 legal flags}.
        self._mask = np.asarray(obs["action_mask"])
        return np.asarray(obs["observation"], dtype=np.float32)

    def legal(self) -> list[bool]:
        battle = self.inner_env.battle1
        if battle is None or battle._wait:
            return [False] * N_CHOICES
        return [bool(self._mask[i]) for i in range(N_CHOICES)]

    def step(self, action):
        strengths = np.clip(np.asarray(action, dtype=np.float64), 0.0, 1.0)
        legal = self.legal()
        info: dict[str, Any] = {}
        if not any(legal):
            choice = -2  # waiting: send the default order
        else:
            best = max((i for i in range(N_CHOICES) if legal[i]), key=lambda i: strengths[i])
            if self.brain:
                d = self.brain.call({"cmd": "decide", "strengths": strengths.tolist(), "legal": legal})
                choice = d["choice"]
                self.stats["decisions"] += 1
                self.stats["overridden"] += int(choice != best)
                self.stats["undecided"] += int(d["undecided"])
                info["slime_counts"] = d["counts"]
            else:
                choice = best
            info["policy_choice"] = best
        info["choice"] = choice
        obs, reward, term, trunc, inner_info = self.inner.step(np.int64(choice))
        info.update(inner_info or {})
        if term or trunc:
            battle = self.inner_env.battle1
            info["won"] = bool(battle.won) if battle is not None else False
        return self._unpack(obs), float(reward), bool(term), bool(trunc), info

    def close(self):
        if self.brain:
            self.brain.close()
        try:
            self.inner_env.close()
        except Exception:
            pass
