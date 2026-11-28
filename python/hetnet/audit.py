"""Independently reconcile exported user, cell, transition and episode evidence."""

import csv
import math
from collections import defaultdict
from pathlib import Path


def read_csv(path, *, allow_empty=False):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        result = list(csv.DictReader(stream))
    if (not result and not allow_empty) or any(
        None in row or any(value is None for value in row.values()) for row in result
    ):
        raise ValueError(f"Empty or malformed dataset: {path}")
    return result


def require(pass_, message):
    if not pass_:
        raise ValueError(message)


def near(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-7)


def audit_run(folder, scenario):
    folder = Path(folder)
    metrics = read_csv(folder / "hetnet-metrics.csv")
    transitions = read_csv(folder / "hetnet-transitions.csv")
    observations = {(r["episode"], r["step"]): r for r in read_csv(folder / "hetnet-observations.csv")}
    require(len(metrics) == len(transitions) == round(scenario.duration / scenario.dt), "Transition count mismatch")
    features = [key[2:] for key in transitions[0] if key.startswith("s_")]
    require(len(features) == scenario.features, "Feature count mismatch")
    for r in transitions:
        for key in features:
            require(near(r["s_" + key], observations[(r["episode"], r["step"])][key]), "Current state mismatch")
            require(
                near(r["next_" + key], observations[(r["episode"], str(int(r["step"]) + 1))][key]),
                "Next state mismatch",
            )
        require(all(math.isfinite(float(v)) for v in r.values()), "Nonfinite transition")
    require(sum(int(r["done"]) for r in transitions) == 1 and transitions[-1]["done"] == "1", "Terminal flags")
    for suffix in ("users", "post-users"):
        for r in read_csv(folder / f"hetnet-{suffix}.csv"):
            demand, delivered = float(r["demand_mbps"]), float(r["delivered_mbps"])
            require(0 <= delivered <= demand + 1e-8, "Delivered traffic exceeds demand")
            require(delivered <= float(r["capacity_mbps"]) + 1e-8, "Delivered traffic exceeds capacity")
            if int(r["serving_bs"]) < 0:
                require(int(r["allocated_rbs"]) == 0 and delivered == 0, "Disconnected user received service")
    for suffix in ("bs", "post-bs"):
        for r in read_csv(folder / f"hetnet-{suffix}.csv"):
            require(0 <= float(r["allocated_rbs"]) <= scenario.rbs, "Cell RB budget exceeded")
            require(near(float(r["allocated_rbs"]) / scenario.rbs, r["utilization"]), "Utilization mismatch")
            if r["on"] == "0":
                require(float(r["served_active_ues"]) == 0, "Sleeping or booting cell served users")
    cells = defaultdict(float)
    for r in read_csv(folder / "hetnet-bs-intervals.csv"):
        cells[(r["episode"], r["step"])] += float(r["energy_j"])
    offered, delivered = defaultdict(float), defaultdict(float)
    for r in read_csv(folder / "hetnet-ue-intervals.csv"):
        key = (r["episode"], r["step"])
        offered[key] += float(r["demand_mbit"])
        delivered[key] += float(r["delivered_mbit"])
    for r in metrics:
        key = (r["episode"], r["step"])
        require(near(float(r["end_s"]) - float(r["start_s"]), scenario.dt), "Interval duration")
        require(near(cells[key] + float(r["switch_energy_j"]), r["energy_j"]), "Energy conservation")
        require(near(offered[key], float(r["mean_demand_mbps"]) * scenario.dt), "Demand integral mismatch")
        require(near(delivered[key], float(r["mean_delivered_mbps"]) * scenario.dt), "Delivery integral mismatch")
        require(delivered[key] <= offered[key] + 1e-7, "Aggregate delivery exceeds demand")
        require(
            near(sum(float(r[k]) for k in ("power_reward", "qos_reward", "unmet_reward")), r["reward"]), "Reward terms"
        )
    summary = read_csv(folder / "hetnet-episodes.csv")[0]
    require(near(sum(float(r["energy_j"]) for r in metrics), summary["energy_j"]), "Episode energy mismatch")
    return {
        "transitions": len(transitions),
        "features": len(features),
        "energy_wh": float(summary["energy_j"]) / 3600,
        "mean_power_w": float(summary["mean_power_w"]),
        "qos_user_time": float(summary["user_time_qos_ratio"]),
        "full_demand_user_time": float(summary["full_demand_user_time_ratio"]),
        "delivery_ratio": float(summary["delivery_ratio"]),
    }
