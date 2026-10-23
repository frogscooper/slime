"""Export a trained PPO policy to JSON for the browser (src/pong/policy.ts).

    .venv/Scripts/python python/export_policy.py --model runs/x/best_model --config configs/x.json --out models/x/policy.json

Only the actor is exported: obs -> Linear -> tanh -> Linear -> tanh -> Linear -> argmax.
Weights are base64-encoded little-endian float32, row-major (out x in), exactly as trained.
A parity block of real observations with PyTorch's logits and actions lets the TypeScript
port check that it makes the same decisions.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from slime_pong import SlimePongEnv


def b64(t: torch.Tensor) -> str:
    return base64.b64encode(t.detach().cpu().numpy().astype("<f4").tobytes()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", help="JSON file with the PongConfig overrides the model was trained with")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parity-seed", type=int, default=800_001)
    ap.add_argument("--parity-samples", type=int, default=300)
    ap.add_argument("--meta", help="JSON file merged into the export's meta field (e.g. evaluation results)")
    args = ap.parse_args()

    config = json.loads(Path(args.config).read_text()) if args.config else {}
    model = PPO.load(args.model, device="cpu")
    policy = model.policy
    net = policy.mlp_extractor.policy_net
    linears = [m for m in net if isinstance(m, torch.nn.Linear)] + [policy.action_net]
    acts = [type(m).__name__.lower() for m in net if not isinstance(m, torch.nn.Linear)]
    layers = []
    for i, lin in enumerate(linears):
        layers.append({
            "rows": lin.out_features,
            "cols": lin.in_features,
            "w": b64(lin.weight),
            "b": b64(lin.bias),
            "act": acts[i] if i < len(acts) else "linear",
        })

    # Parity samples: observations from a real episode with the policy in control.
    env = SlimePongEnv(config)
    obs, _ = env.reset(seed=args.parity_seed)
    samples = []
    with torch.no_grad():
        for _ in range(args.parity_samples):
            t = torch.as_tensor(obs[None], dtype=torch.float32)
            logits = policy.action_net(policy.mlp_extractor.forward_actor(policy.extract_features(t, policy.pi_features_extractor)))[0]
            action = int(model.predict(obs, deterministic=True)[0])
            assert action == int(torch.argmax(logits)), "export mirrors the wrong network"
            samples.append({"obs": [float(x) for x in obs], "logits": [float(x) for x in logits], "action": action})
            obs, _, term, trunc, _ = env.step(action)
            if term or trunc:
                obs, _ = env.reset()
    full_config = env.config
    env.close()

    meta = json.loads(Path(args.meta).read_text()) if args.meta else {}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "format": "slime-pong-mlp-v1",
        "config": full_config,
        "obsSize": int(model.observation_space.shape[0]),
        "nActions": int(model.action_space.n),
        "layers": layers,
        "parity": samples,
        "meta": meta,
    }))
    params = sum(l["rows"] * l["cols"] + l["rows"] for l in layers)
    print(f"wrote {out} ({out.stat().st_size // 1024} KB, {params} parameters)")


if __name__ == "__main__":
    main()
