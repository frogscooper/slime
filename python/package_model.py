"""Package a trained run into models/<name>/ for the showcase page and for safekeeping.

    .venv/Scripts/python python/package_model.py --run runs/pong-B-stack4 --model best_model --eval runs/pong-B-stack4/eval.json

Writes:
  model.zip     the stable-baselines3 model (load with PPO.load)
  policy.json   the actor for the browser, with a parity block (python/export_policy.py)
  policy.web.json  the same actor without the parity block, for the showcase page
  results.json  test-set hit rates, the learning curve and training facts, for the page's charts
  train.json    training settings and the git commit, copied from the run
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

from slime_pong.env import REPO

LABELS = {
    "ppo": "Trained policy",
    "intercept": "Predict the bounce (hand-coded)",
    "follow": "Chase the ball",
    "random": "Random",
    "center": "Stay put",
}


def curve(run: Path) -> dict:
    val = run / "validation.csv"
    if val.exists():
        rows = list(csv.DictReader(val.open()))
        return {"metric": "hit rate on validation games", "points": [[int(r["timesteps"]), float(r["hit_rate"])] for r in rows]}
    # Older runs: mean episode return from the Monitor log, in 40 buckets.
    lines = [l for l in (run / "monitor.monitor.csv").read_text().splitlines()[2:] if l]
    returns = [float(l.split(",")[0]) for l in lines]
    steps_per_ep = 600
    k = max(1, len(returns) // 40)
    pts = [[(i + k) * steps_per_ep, sum(returns[i:i + k]) / k] for i in range(0, len(returns) - k + 1, k)]
    return {"metric": "return per training episode", "points": pts}


def checkpoint_steps(run: Path, model: str, train: dict) -> int:
    """Training steps behind the packaged checkpoint (the best validation row for best_model)."""
    val = run / "validation.csv"
    if model == "best_model" and val.exists():
        rows = list(csv.DictReader(val.open()))
        best = max(rows, key=lambda r: float(r["hit_rate"]))  # first maximum, as the callback saves
        return int(best["timesteps"])
    return train["steps"] + train.get("previous_steps", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="best_model", help="model file in the run folder, without .zip")
    ap.add_argument("--eval", required=True, help="eval.json from python/evaluate.py for this model")
    ap.add_argument("--name", default="slime-pong")
    ap.add_argument("--extra-runs", nargs="*", default=[], help="eval.json files of other candidates, for the record")
    args = ap.parse_args()

    run = REPO / args.run
    out = REPO / "models" / args.name
    out.mkdir(parents=True, exist_ok=True)
    train = json.loads((run / "train.json").read_text())
    ev = json.loads((REPO / args.eval).read_text())
    config_file = None
    if train.get("config"):
        config_file = out / "config.json"
        config_file.write_text(json.dumps(train["config"], indent=2))

    # A resumed run's own train.json only counts its own steps and time; add the earlier run's.
    previous_steps = previous_seconds = 0
    if train.get("resumed_from"):
        prev = json.loads((REPO / Path(train["resumed_from"]).parent / "train.json").read_text())
        previous_steps, previous_seconds = prev["steps"], prev["seconds"]
    train["previous_steps"] = previous_steps
    train["seconds"] += previous_seconds

    shutil.copy(run / f"{args.model}.zip", out / "model.zip")
    shutil.copy(run / "train.json", out / "train.json")

    results = {
        "test": {
            "seeds": f"{ev['seeds'][0]}–{ev['seeds'][-1]}",
            "episodes": len(ev["seeds"]),
            "policies": [
                {"id": k, "label": LABELS.get(k, k), "hitRate": v["hit_rate"], "returnPerEpisode": v["return_per_episode"]}
                for k, v in sorted(ev["results"].items(), key=lambda kv: -kv[1]["hit_rate"])
            ],
        },
        "curve": curve(run),
        "train": {
            "steps": checkpoint_steps(run, args.model, train),
            "minutes": round(train["seconds"] / 60),
            "envs": train["envs"],
            "frameStack": (train.get("config") or {}).get("obsStack", 1),
            "gamma": train.get("gamma"),
            "gitCommit": train.get("git_commit"),
            "checkpoint": args.model,
        },
        "candidates": [json.loads((REPO / p).read_text()).get("results", {}).get("ppo") | {"eval": p} for p in args.extra_runs],
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))

    cmd = [sys.executable, str(REPO / "python" / "export_policy.py"), "--model", str(out / "model"),
           "--out", str(out / "policy.json"), "--meta", str(out / "results.json")]
    if config_file:
        cmd += ["--config", str(config_file)]
    subprocess.run(cmd, check=True, cwd=REPO / "python")
    # A lean copy for the web page: no parity samples or metadata.
    full = json.loads((out / "policy.json").read_text())
    lean = {k: full[k] for k in ("format", "config", "obsSize", "nActions", "layers")}
    (out / "policy.web.json").write_text(json.dumps(lean, separators=(",", ":")))
    print(f"packaged {run.name}/{args.model} -> {out}")


if __name__ == "__main__":
    main()
