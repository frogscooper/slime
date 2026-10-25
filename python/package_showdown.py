"""Package the slime battlers for the showcase: models, win rates and recorded battles.

    .venv/Scripts/python python/package_showdown.py --slime runs/showdown-slime --direct runs/showdown-direct --evolved runs/evolve

Expects eval.json in each folder (eval_showdown.py for the networks, eval_evolved.py for the evolved
slime) and battles.json in the slime and evolved folders (record_showdown.py). Writes
models/slime-showdown/: results.json, battles.json (both battle sets), the two networks and the
champion genome.
"""

from __future__ import annotations

import argparse
import json
import shutil

from slime_showdown.env import REPO

OPPONENTS = [
    {"id": "random", "label": "Random moves"},
    {"id": "maxpower", "label": "Strongest move"},
    {"id": "heuristics", "label": "Heuristic bot"},
]


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slime", required=True)
    ap.add_argument("--direct", required=True)
    ap.add_argument("--evolved", help="evolution run folder with champion.json, eval.json and battles.json")
    ap.add_argument("--slime-model", default="model")
    ap.add_argument("--direct-model", default="model")
    args = ap.parse_args()

    slime_run, direct_run = REPO / args.slime, REPO / args.direct
    se = load(slime_run / "eval.json")
    de = load(direct_run / "eval.json")
    rate = lambda table, key: table["trained"][key]["win_rate"]

    columns = [
        {"id": "slime", "label": "Network, through the slime"},
        {"id": "slime_removed", "label": "Same network, slime removed"},
        {"id": "no_slime", "label": "Network trained without a slime"},
    ]
    rates = {
        "slime": {o["id"]: rate(se, f"slime vs {o['id']}") for o in OPPONENTS},
        "slime_removed": {o["id"]: rate(se, f"direct vs {o['id']}") for o in OPPONENTS},
        "no_slime": {o["id"]: rate(de, f"direct vs {o['id']}") for o in OPPONENTS},
    }
    over = [se["trained"][f"slime vs {o['id']}"] for o in OPPONENTS]
    override = sum(t["overridden"] for t in over) / max(1, sum(t["slime_decisions"] for t in over))

    out = REPO / "models" / "slime-showdown"
    out.mkdir(parents=True, exist_ok=True)
    sets = [{"id": "network", "label": "Network + slime", **load(slime_run / "battles.json")}]
    evolved_override = None
    if args.evolved:
        ev_run = REPO / args.evolved
        ee = load(ev_run / "eval.json")
        columns += [
            {"id": "evolved", "label": "Evolved slime alone"},
            {"id": "senses_only", "label": "Its senses, slime removed"},
        ]
        rates["evolved"] = {o["id"]: ee["results"][f"slime vs {o['id']}"]["win_rate"] for o in OPPONENTS}
        rates["senses_only"] = {o["id"]: ee["results"][f"senses_only vs {o['id']}"]["win_rate"] for o in OPPONENTS}
        eo = [ee["results"][f"slime vs {o['id']}"] for o in OPPONENTS]
        evolved_override = sum(t["overridden"] for t in eo) / max(1, sum(t["slime_decisions"] for t in eo))
        sets.append({"id": "evolved", "label": "Evolved slime alone", **load(ev_run / "battles.json")})
        shutil.copy(ev_run / "champion.json", out / "champion.json")
        if (ev_run / "generations.csv").exists():
            shutil.copy(ev_run / "generations.csv", out / "evolution.csv")
    columns.append({"id": "heuristic_bot", "label": "poke-env's heuristic bot"})
    rates["heuristic_bot"] = {o["id"]: se["bots"][f"heuristics vs {o['id']}"] for o in OPPONENTS}

    (out / "results.json").write_text(json.dumps({
        "battles": se["battles"],
        "opponents": OPPONENTS,
        "columns": columns,
        "rates": rates,
        "overrideRate": override,
        "evolvedOverrideRate": evolved_override,
        "train": {"slime": load(slime_run / "train.json"), "direct": load(direct_run / "train.json")},
    }, indent=2))
    (out / "battles.json").write_text(json.dumps({"sets": sets}))
    shutil.copy(slime_run / f"{args.slime_model}.zip", out / "slime_model.zip")
    shutil.copy(direct_run / f"{args.direct_model}.zip", out / "direct_model.zip")
    print(f"packaged -> {out}")
    for col, r in rates.items():
        print(f"  {col:15s} " + "  ".join(f"{k} {100 * v:.0f}%" for k, v in r.items()))
    print(f"  slime overrode the network on {100 * override:.0f}% of decisions")


if __name__ == "__main__":
    main()
