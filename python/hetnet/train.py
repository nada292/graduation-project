"""Train in isolated runs; a successful smoke run is not a research performance result."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .config import Scenario
from .dqn import DQN
from .env import HetNetEnv


def train(binary, scenario, output, episodes=20, settings=None):
    if scenario.split != "train" or episodes < 1 or scenario.seed + episodes >= 4294944443:
        raise ValueError("Training requires a train split and a valid episode/seed range")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    env = HetNetEnv(binary, scenario, output / "environment")
    agent = DQN(scenario.features, scenario.sbs + 1, scenario.seed, settings)
    initial = [p.detach().clone() for p in agent.online.parameters()]
    losses, returns, transitions = [], [], 0
    try:
        for episode in range(episodes):
            state, _ = env.reset(seed=scenario.seed + episode)
            total = 0
            done = False
            while not done:
                epsilon = max(0.05, 1 - transitions / 2000)
                action = agent.act(state, epsilon)
                next_state, reward, terminated, truncated, _ = env.step(action)
                agent.remember(state, action, reward, next_state, terminated)
                loss = agent.update()
                if loss is not None:
                    losses.append(loss)
                state, done = next_state, terminated or truncated
                total += reward
                transitions += 1
            returns.append(total)
        agent.save(output / "policy.pt", env.feature_names)
    finally:
        env.close()
    record = {
        "scenario": asdict(scenario),
        "learner": asdict(agent.settings),
        "episodes": episodes,
        "transitions": transitions,
        "gradient_updates": agent.updates,
        "losses": losses,
        "episode_returns": returns,
        "weights_changed": any(not torch.equal(a, b) for a, b in zip(initial, agent.online.parameters(), strict=True)),
        "torch_version": str(torch.__version__),
        "binary_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256((output / "policy.pt").read_bytes()).hexdigest(),
        "scope": "software training execution; no policy-quality or physical-network validation",
    }
    (output / "training.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/native/hetnet"))
    parser.add_argument("--config", type=Path, default=Path("configs/primary.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    record = train(args.binary, Scenario.load(args.config), args.output, args.episodes)
    print(json.dumps({k: record[k] for k in ("transitions", "gradient_updates", "weights_changed")}))


if __name__ == "__main__":
    main()
