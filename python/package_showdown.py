"""Package the slime battler for the showcase: models, win rates and recorded battles.

    .venv/Scripts/python python/package_showdown.py --slime runs/showdown-slime --direct runs/showdown-direct

Expects eval.json in each run folder (python/eval_showdown.py) and battles.json in the slime
run folder (python/record_showdown.py). Writes models/slime-showdown/.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slime", required=True)
    ap.add_argument("--direct", required=True)
    ap.add_argument("--slime-model", default="model")
    ap.add_argument("--direct-model", default="model")
    args = ap.parse_args()

    slime_run, direct_run = REPO / args.slime, REPO / args.direct
    se = json.loads((slime_run / "eval.json").read_text())
    de = json.loads((direct_run / "eval.json").read_text())
    rate = lambda table, key: table["trained"][key]["win_rate"]

    rates = {
        "slime": {o["id"]: rate(se, f"slime vs {o['id']}") for o in OPPONENTS},
        "slime_removed": {o["id"]: rate(se, f"direct vs {o['id']}") for o in OPPONENTS},
        "no_slime": {o["id"]: rate(de, f"direct vs {o['id']}") for o in OPPONENTS},
        "heuristic_bot": {o["id"]: se["bots"][f"heuristics vs {o['id']}"] for o in OPPONENTS},
    }
    over = [se["trained"][f"slime vs {o['id']}"] for o in OPPONENTS]
    override = sum(t["overridden"] for t in over) / max(1, sum(t["slime_decisions"] for t in over))

    out = REPO / "models" / "slime-showdown"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({
        "battles": se["battles"],
        "opponents": OPPONENTS,
        "columns": [
            {"id": "slime", "label": "Through the slime"},
            {"id": "slime_removed", "label": "Same network, slime removed"},
            {"id": "no_slime", "label": "Trained without a slime"},
            {"id": "heuristic_bot", "label": "poke-env's heuristic bot"},
        ],
        "rates": rates,
        "overrideRate": override,
        "train": {
            "slime": json.loads((slime_run / "train.json").read_text()) if (slime_run / "train.json").exists() else None,
            "direct": json.loads((direct_run / "train.json").read_text()) if (direct_run / "train.json").exists() else None,
        },
    }, indent=2))
    shutil.copy(slime_run / f"{args.slime_model}.zip", out / "slime_model.zip")
    shutil.copy(direct_run / f"{args.direct_model}.zip", out / "direct_model.zip")
    shutil.copy(slime_run / "battles.json", out / "battles.json")
    print(f"packaged -> {out}")
    for col, r in rates.items():
        print(f"  {col:15s} " + "  ".join(f"{k} {100 * v:.0f}%" for k, v in r.items()))
    print(f"  slime overrode the network on {100 * override:.0f}% of decisions")


if __name__ == "__main__":
    main()
