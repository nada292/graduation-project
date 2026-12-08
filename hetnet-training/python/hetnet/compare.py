"""Run bounded parallel, paired-seed baseline comparisons with preserved raw data."""

import argparse
import hashlib
import json
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from .audit import audit_run
from .config import Scenario
from .runtime import launch


def compare(binary, scenario, output, seeds, policies=("always-on", "macro-only", "threshold", "random"), workers=2):
    if not seeds or len(set(seeds)) != len(seeds) or workers < 1 or workers > 16:
        raise ValueError("Use distinct seeds and 1..16 workers")
    if (
        not policies
        or len(set(policies)) != len(policies)
        or not set(policies) <= {"always-on", "macro-only", "threshold", "random"}
    ):
        raise ValueError("Invalid or duplicate policies")
    scenarios = [replace(scenario, seed=seed, split="test") for seed in seeds]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    def job(item):
        cfg, policy = item
        work = output / f"{policy}-seed{cfg.seed}"
        work.mkdir()
        args = cfg.arguments() + ["--episodes=1", "--prefix=hetnet", "--policy=" + policy]
        start = time.monotonic()
        record = {
            "policy": policy,
            "seed": cfg.seed,
            "exit_code": -1,
            "command": launch(binary, work, args),
        }
        try:
            result = subprocess.run(record["command"], cwd=work, capture_output=True, text=True, timeout=240)
            (work / "run.log").write_text(result.stdout + result.stderr, encoding="utf-8")
            record["exit_code"] = result.returncode
            if not result.returncode:
                record.update(audit_run(work, cfg))
                record["traffic_sha256"] = hashlib.sha256((work / "hetnet-traffic-events.csv").read_bytes()).hexdigest()
                record["topology_sha256"] = hashlib.sha256((work / "hetnet-topology.csv").read_bytes()).hexdigest()
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            record["exit_code"] = -1
            record["error"] = str(error)
            (work / "failure.log").write_text(str(error), encoding="utf-8")
        record["runtime_s"] = time.monotonic() - start
        return record

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(job, [(cfg, policy) for cfg in scenarios for policy in policies]))
    passed = all(r["exit_code"] == 0 for r in records)
    for seed in seeds:
        paired = [r for r in records if r["seed"] == seed and r["exit_code"] == 0]
        passed = passed and len({r["traffic_sha256"] for r in paired}) == 1
        passed = passed and len({r["topology_sha256"] for r in paired}) == 1
    summary = {}
    for policy in policies:
        selected = [r for r in records if r["policy"] == policy and r["exit_code"] == 0]
        summary[policy] = {"n": len(selected)}
        for metric in ("energy_wh", "qos_user_time", "full_demand_user_time", "delivery_ratio"):
            values = [r[metric] for r in selected]
            summary[policy][metric] = {
                "mean": statistics.mean(values) if values else None,
                "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
            }
    result = {
        "passed": passed,
        "scenario": asdict(scenario),
        "seeds": seeds,
        "records": records,
        "summary": summary,
        "binary_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
        "scope": "analytical software comparison; no physical validation or DQN-quality claim",
    }
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not passed:
        raise RuntimeError("Comparison failed; retained comparison.json and run logs")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/native/hetnet"))
    parser.add_argument("--config", type=Path, default=Path("configs/primary.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[12345, 12346, 12347])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    result = compare(args.binary, Scenario.load(args.config), args.output, args.seeds, workers=args.workers)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
