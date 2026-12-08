"""Evaluate a frozen checkpoint on explicitly disjoint held-out seeds."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

from .audit import audit_run
from .config import Scenario
from .dqn import DQN
from .env import HetNetEnv


def evaluate(binary, scenario, checkpoint, output, seeds, *, timeout=600):
    checkpoint = Path(checkpoint)
    provenance = json.loads(checkpoint.with_name("training.json").read_text(encoding="utf-8"))
    first = provenance["scenario"]["seed"]
    training_seeds = set(range(first, first + provenance["episodes"]))
    if scenario.split not in {"validation", "test"} or not seeds or set(seeds) & training_seeds:
        raise ValueError("Evaluation requires a held-out split and seeds disjoint from training")
    if len(seeds) != len(set(seeds)):
        raise ValueError("Evaluation seeds must be distinct")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != provenance["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from training manifest")
    configurations = [replace(scenario, seed=seed) for seed in seeds]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for cfg in configurations:
        with HetNetEnv(binary, cfg, output / f"seed-{cfg.seed}", timeout=timeout) as env:
            state, _ = env.reset(seed=cfg.seed)
            agent = DQN.load(checkpoint, cfg.features, cfg.sbs + 1, env.feature_names)
            done = False
            while not done:
                state, _, terminated, truncated, _ = env.step(agent.act(state))
                done = terminated or truncated
            records.append({"seed": cfg.seed, **audit_run(env.work, cfg), "gradient_updates": agent.updates})
    record = {
        "scenario": asdict(scenario),
        "checkpoint_sha256": digest,
        "training_seeds": sorted(training_seeds),
        "evaluation_seeds": seeds,
        "records": records,
        "scope": "frozen-policy software evaluation",
    }
    (output / "evaluation.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/native/hetnet"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(
                args.binary, Scenario.load(args.config), args.checkpoint, args.output, args.seeds, timeout=args.timeout
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
