"""Train with configurable waits and complete, resumable episode checkpoints."""

import argparse
import json
import math
import random
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .checkpoint import atomic_json, load_latest, publish_exports, save_episode, sha256, training_lock
from .config import Scenario
from .dqn import DQN
from .env import HetNetEnv

PROTOCOL = {"format": 1, "epsilon_steps": 2000, "epsilon_floor": 0.05}


def source_hashes():
    folder = Path(__file__).parent
    return {name: sha256(folder / name) for name in ("train.py", "dqn.py", "env.py", "checkpoint.py", "config.py")}


def train(binary, scenario, output, episodes=20, settings=None, *, timeout=600, resume=False):
    """episodes is the total target, including episodes completed before resume."""
    if scenario.split != "train" or episodes < 1 or scenario.seed + episodes >= 4294944443:
        raise ValueError("Training requires a train split and a valid episode/seed range")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    binary = Path(binary).resolve()
    binary_hash, code_hashes = sha256(binary), source_hashes()
    output = Path(output)
    if resume:
        if not output.is_dir():
            raise FileNotFoundError(output)
    else:
        output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    with training_lock(output):
        return _train_locked(binary, binary_hash, code_hashes, scenario, output, episodes, settings, timeout, resume)


def _train_locked(binary, binary_hash, code_hashes, scenario, output, episodes, settings, timeout, resume):
    completed, transitions = 0, 0
    losses, returns, feature_names = [], [], []
    record = None
    if resume:
        payload, record, generation = load_latest(output)
        if record["scenario"] != asdict(scenario) or payload["scenario"] != asdict(scenario):
            raise ValueError("Resume scenario differs from checkpoint")
        if record["binary_sha256"] != binary_hash or record["source_sha256"] != code_hashes:
            raise ValueError("Resume binary or training code differs from checkpoint")
        if payload["protocol"] != PROTOCOL or record["torch_version"] != str(torch.__version__):
            raise ValueError("Resume training protocol or PyTorch version differs")
        if settings is not None and asdict(settings) != payload["agent"]["settings"]:
            raise ValueError("Resume learner settings differ from checkpoint")
        completed = payload["completed_episodes"]
        if episodes < completed:
            raise ValueError("episodes is the total target and cannot precede the last checkpoint")
        agent = DQN.from_training_state(payload["agent"], scenario.features, scenario.sbs + 1)
        initial = payload["initial_weights"]
        transitions = payload["transitions"]
        losses, returns = list(payload["losses"]), list(payload["episode_returns"])
        feature_names = list(payload["feature_names"])
        numpy_state = payload["numpy_rng"]
        np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
        random.setstate(payload["python_rng"])
        publish_exports(output, generation)
        if completed == episodes:
            atomic_json(
                output / "run-status.json",
                {
                    "status": "completed",
                    "completed_episodes": completed,
                    "target_episodes": episodes,
                    "transitions": transitions,
                    "timeout_s": timeout,
                },
            )
            return record
    else:
        agent = DQN(scenario.features, scenario.sbs + 1, scenario.seed, settings)
        initial = [p.detach().clone() for p in agent.online.parameters()]

    attempt = "attempt-" + uuid.uuid4().hex
    env = HetNetEnv(binary, scenario, output / "environment" / attempt, timeout=timeout)
    env.episode = completed
    atomic_json(
        output / "run-status.json",
        {
            "status": "running",
            "completed_episodes": completed,
            "target_episodes": episodes,
            "timeout_s": timeout,
            "attempt": attempt,
        },
    )
    try:
        for episode in range(completed, episodes):
            state, _ = env.reset(seed=scenario.seed + episode)
            if feature_names and env.feature_names != feature_names:
                raise ValueError("Resume observation feature names differ")
            feature_names = list(env.feature_names)
            total, done = 0, False
            while not done:
                epsilon = max(PROTOCOL["epsilon_floor"], 1 - transitions / PROTOCOL["epsilon_steps"])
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
            numpy_state = np.random.get_state()
            payload = {
                "format": 1,
                "protocol": PROTOCOL,
                "scenario": asdict(scenario),
                "completed_episodes": episode + 1,
                "transitions": transitions,
                "agent": agent.training_state(),
                "initial_weights": initial,
                "feature_names": feature_names,
                "losses": losses,
                "episode_returns": returns,
                "python_rng": random.getstate(),
                "numpy_rng": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
            }
            record = {
                "scenario": asdict(scenario),
                "learner": asdict(agent.settings),
                "episodes": episode + 1,
                "requested_episodes": episodes,
                "transitions": transitions,
                "gradient_updates": agent.updates,
                "losses": losses,
                "episode_returns": returns,
                "weights_changed": any(
                    not torch.equal(a, b) for a, b in zip(initial, agent.online.parameters(), strict=True)
                ),
                "torch_version": str(torch.__version__),
                "binary_sha256": binary_hash,
                "source_sha256": code_hashes,
                "timeout_s": timeout,
                "checkpoint_boundary": "completed_episode",
                "resumable": True,
                "scope": "software training execution; no policy-quality or physical-network validation",
            }
            record = save_episode(output, agent, feature_names, payload, record)
            completed = episode + 1
            atomic_json(
                output / "run-status.json",
                {
                    "status": "completed" if completed == episodes else "running",
                    "completed_episodes": completed,
                    "target_episodes": episodes,
                    "transitions": transitions,
                    "timeout_s": timeout,
                    "attempt": attempt,
                },
            )
            print(
                f"Episode {completed}/{episodes} saved; {transitions} transitions; {agent.updates} updates", flush=True
            )
    except BaseException as error:
        atomic_json(
            output / "run-status.json",
            {
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "completed_episodes": completed,
                "target_episodes": episodes,
                "timeout_s": timeout,
                "attempt": attempt,
                "error": type(error).__name__ + ": " + str(error),
            },
        )
        raise
    finally:
        env.close()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/native/hetnet"))
    parser.add_argument("--config", type=Path, default=Path("configs/primary.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--episodes", type=int, default=20, help="Total episodes, including completed ones when resuming"
    )
    parser.add_argument(
        "--timeout", type=float, default=600, help="Maximum real seconds waiting for each simulator reply"
    )
    parser.add_argument("--resume", action="store_true", help="Resume the last complete episode in --output")
    args = parser.parse_args()
    record = train(
        args.binary,
        Scenario.load(args.config),
        args.output,
        args.episodes,
        timeout=args.timeout,
        resume=args.resume,
    )
    print(json.dumps({k: record[k] for k in ("episodes", "transitions", "gradient_updates", "weights_changed")}))


if __name__ == "__main__":
    main()
