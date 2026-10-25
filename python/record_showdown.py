"""Record battles of a slime battler for the showcase page.

    .venv/Scripts/python python/record_showdown.py --model runs/showdown-slime/model --battles 6 --out runs/showdown-slime/battles.json
    .venv/Scripts/python python/record_showdown.py --genome runs/evolve/champion.json --battles 6 --out runs/evolve/battles.json

With --model, a trained network sets the food; with --genome, the evolved slime's fixed senses do
(and its own body: physiology, walls and gates).

Per decision: what the 10 food sites meant (team members, moves), the network's feeding
strengths, which sites were legal, what the slime chose and what the network alone would have
chosen. Per battle: the slime's seed and config, so the page can regrow the identical slime
decision by decision, plus the battle's protocol messages for a readable log.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from slime_showdown import SlimeShowdownEnv
from slime_showdown.env import REPO
from slime_showdown.sense import food


def labels(battle) -> list[str]:
    team = list(battle.team.values())
    out = [p.name or (p.species or "?").title() for p in team] + [""] * (6 - len(team))
    known = list(battle.active_pokemon.moves.values())[:4] if battle.active_pokemon else []
    out += [(m.entry or {}).get("name", m.id) for m in known] + [""] * (4 - len(known))
    return out


def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", help="trained network (PPO) that feeds the slime")
    group.add_argument("--genome", help="evolved slime (champion.json from evolve_slime.py)")
    ap.add_argument("--battles", type=int, default=6)
    ap.add_argument("--opponent", default="heuristics")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = PPO.load(str(REPO / args.model), device="cpu") if args.model else None
    genome = json.loads((REPO / args.genome).read_text()) if args.genome else None
    env = SlimeShowdownEnv(mode="slime", opponent=args.opponent, seed_offset=777,
                           brain_config=genome["brain"] if genome else None)
    battles = []
    for _ in range(args.battles):
        obs, _ = env.reset()
        rec = {"seed": env.last_brain_seed, "opponent": args.opponent, "decisions": []}
        done = False
        info = {}
        while not done:
            battle = env.inner_env.battle1
            legal = env.legal()
            if model is not None:
                action, _ = model.predict(obs, deterministic=True)
            else:
                action = food(battle, genome["senses"]).astype(np.float32)
            strengths = np.clip(np.asarray(action, dtype=np.float64), 0, 1)
            site_labels = labels(battle) if battle is not None else [""] * 10
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
            if any(legal):
                rec["decisions"].append({
                    "turn": battle.turn if battle is not None else 0,
                    "labels": site_labels,
                    "legal": legal,
                    "strengths": [round(float(s), 4) for s in strengths],
                    "choice": info.get("choice"),
                    "policyChoice": info.get("policy_choice"),
                    "counts": info.get("slime_counts"),
                })
        battle = env.inner_env.battle1
        rec["won"] = bool(info.get("won", False))
        # Protocol messages grouped by turn: everything after "|turn|N" up to the next marker is
        # what happened once both sides had chosen on turn N.
        log: dict[str, list[str]] = {}
        turn = 0
        for event in battle._build_replay_events() if battle is not None else []:
            parts = event.split("|")
            if len(parts) > 2 and parts[1] == "turn":
                turn = int(parts[2])
                continue
            log.setdefault(str(turn), []).append(event)
        rec["log"] = log
        rec["player"] = battle.player_role if battle is not None else "p1"
        battles.append(rec)
        print(f"battle {len(battles)}: {'won' if rec['won'] else 'lost'} in {len(rec['decisions'])} decisions")
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "kind": "network" if model is not None else "evolved",
        "brain": env.brain.config if env.brain else None,
        "battles": battles,
    }))
    env.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
