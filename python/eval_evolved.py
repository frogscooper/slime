"""Evaluate an evolved slime against the three opponents, with and without its slime body.

    .venv/Scripts/python python/eval_evolved.py --genome runs/evolve/champion.json --battles 100

"slime": the evolved senses feed the evolved slime, which decides.
"senses only": the same senses, but the strongest food is played directly (no slime).
Writes eval.json next to the genome.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from evolve_slime import play
from slime_showdown.env import OPPONENTS, REPO


def run(args: tuple) -> dict:
    genome, opponent, battles, slot, use_slime = args
    r = play(genome, opponent, battles, slot, use_slime)
    r["mode"] = "slime" if use_slime else "senses_only"
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", required=True)
    ap.add_argument("--battles", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    path = REPO / args.genome
    genome = json.loads(path.read_text())
    jobs = []
    for use_slime in (True, False):
        for opponent in OPPONENTS:
            half = args.battles // 2
            for n in (half, args.battles - half):
                jobs.append((genome, opponent, n, 700_000 + len(jobs) * 10, use_slime))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        parts = list(pool.map(run, jobs))

    table: dict[str, dict] = {}
    for p in parts:
        t = table.setdefault(f"{p['mode']} vs {p['opponent']}", {"battles": 0, "wins": 0, "overridden": 0, "slime_decisions": 0})
        t["battles"] += p["battles"]
        t["wins"] += p["wins"]
        t["overridden"] += p["slime"]["overridden"]
        t["slime_decisions"] += p["slime"]["decisions"]
    for key, t in table.items():
        t["win_rate"] = t["wins"] / t["battles"]
        if t["slime_decisions"]:
            t["override_rate"] = t["overridden"] / t["slime_decisions"]
        print(f"{key:28s} won {t['wins']}/{t['battles']} ({100 * t['win_rate']:.0f}%)"
              + (f"  slime overrode its senses on {100 * t['override_rate']:.0f}% of decisions" if "override_rate" in t else ""))
    out = path.parent / "eval.json"
    out.write_text(json.dumps({"genome": args.genome, "battles": args.battles, "results": table}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
