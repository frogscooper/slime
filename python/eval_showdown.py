"""Evaluate a trained battler with and without the slime, and the built-in bots, on the local server.

    .venv/Scripts/python python/eval_showdown.py --model runs/showdown-slime/model --battles 100

For each opponent (random, max base power, simple heuristics) the same trained weights play
`--battles` games twice: deciding through the slime, and deciding directly (arg-max, no slime).
The slime is the only difference. Also reports how often the slime overrode the network.
poke-env's own bots are scored against the same opponents for reference. Writes eval.json
next to the model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from slime_showdown.env import OPPONENTS, REPO


def play(args: tuple[str, str, str, int, int]) -> dict:
    model_path, mode, opponent, battles, index = args
    from stable_baselines3 import PPO
    from slime_showdown import SlimeShowdownEnv

    model = PPO.load(model_path, device="cpu")
    env = SlimeShowdownEnv(mode=mode, opponent=opponent, seed_offset=900 + index)
    wins = 0
    turns = 0
    for _ in range(battles):
        obs, _ = env.reset()
        done = False
        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
            turns += 1
        wins += int(info.get("won", False))
    stats = dict(env.stats)
    env.close()
    return {"mode": mode, "opponent": opponent, "battles": battles, "wins": wins, "decisions": turns, "slime": stats}


async def bot_baselines(battles: int) -> dict:
    from poke_env import LocalhostServerConfiguration
    from poke_env.player import MaxBasePowerPlayer, RandomPlayer, SimpleHeuristicsPlayer

    out = {}
    for name, cls in (("random", RandomPlayer), ("maxpower", MaxBasePowerPlayer), ("heuristics", SimpleHeuristicsPlayer)):
        for opp_name, opp_cls in OPPONENTS.items():
            kw = dict(battle_format="gen9randombattle", server_configuration=LocalhostServerConfiguration, max_concurrent_battles=20)
            a, b = cls(**kw), opp_cls(**kw)
            await a.battle_against(b, n_battles=battles)
            out[f"{name} vs {opp_name}"] = a.n_won_battles / battles
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--battles", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    model = str(REPO / args.model) if not Path(args.model).is_absolute() else args.model
    jobs = []
    # Split each (mode, opponent) cell over two workers to finish sooner.
    for mode in ("slime", "direct"):
        for opponent in OPPONENTS:
            half = args.battles // 2
            jobs += [(model, mode, opponent, half, len(jobs)), (model, mode, opponent, args.battles - half, len(jobs) + 1)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        parts = list(pool.map(play, jobs))

    table: dict[str, dict] = {}
    for p in parts:
        key = f"{p['mode']} vs {p['opponent']}"
        t = table.setdefault(key, {"battles": 0, "wins": 0, "decisions": 0, "overridden": 0, "slime_decisions": 0})
        t["battles"] += p["battles"]
        t["wins"] += p["wins"]
        t["decisions"] += p["decisions"]
        t["overridden"] += p["slime"]["overridden"]
        t["slime_decisions"] += p["slime"]["decisions"]
    for key, t in table.items():
        t["win_rate"] = t["wins"] / t["battles"]
        if t["slime_decisions"]:
            t["override_rate"] = t["overridden"] / t["slime_decisions"]
        print(f"{key:24s} won {t['wins']}/{t['battles']} ({100 * t['win_rate']:.0f}%)"
              + (f"  slime overrode the network on {100 * t['override_rate']:.0f}% of decisions" if t.get("override_rate") is not None else ""))

    bots = asyncio.run(bot_baselines(args.battles))
    for k, v in bots.items():
        print(f"bot {k:20s} {100 * v:.0f}%")
    out = Path(model).parent / "eval.json"
    out.write_text(json.dumps({"model": args.model, "battles": args.battles, "trained": table, "bots": bots}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    random.seed(0)
    main()
