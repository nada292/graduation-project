from dataclasses import replace

import numpy as np
import pytest
import torch
from hetnet.compare import compare
from hetnet.dqn import DQN, LearnerSettings
from hetnet.env import HetNetEnv
from hetnet.evaluate import evaluate
from hetnet.train import train


def test_terminal_masks_bootstrap():
    settings = LearnerSettings(batch=1, gamma=0.5, target_interval=1)
    losses = []
    for terminal in (True, False):
        agent = DQN(2, 2, settings=settings)
        for p in agent.online.parameters():
            p.data.zero_()
        for p in agent.target.parameters():
            p.data.zero_()
        agent.target[-1].bias.data.fill_(2)
        agent.remember([0, 0], 0, 1, [0, 0], terminal)
        losses.append(agent.update())
        assert all(torch.equal(a, b) for a, b in zip(agent.online.parameters(), agent.target.parameters(), strict=True))
    assert losses == pytest.approx([0.5, 1.5])


@pytest.mark.parametrize("association", ["sinr", "sbs-first"])
def test_training_and_checkpoint_roundtrip(binary, small, tmp_path, association):
    small = replace(small, association=association)
    record = train(binary, small, tmp_path / "training", episodes=2, settings=LearnerSettings(batch=2))
    assert record["transitions"] == 8 and record["gradient_updates"] == 7
    assert record["weights_changed"] and np.isfinite(record["losses"]).all()
    evaluated = evaluate(
        binary, replace(small, split="test"), tmp_path / "training/policy.pt", tmp_path / "held-out", [999]
    )
    assert evaluated["records"][0]["gradient_updates"] == 0
    with pytest.raises(ValueError, match="disjoint"):
        evaluate(
            binary, replace(small, split="test"), tmp_path / "training/policy.pt", tmp_path / "leakage", [small.seed]
        )
    with HetNetEnv(binary, replace(small, seed=999, split="test"), tmp_path / "evaluation") as env:
        state, _ = env.reset(seed=999)
        model = tmp_path / "training/policy.pt"
        agent = DQN.load(model, small.features, small.sbs + 1, env.feature_names)
        before = [p.detach().clone() for p in agent.online.parameters()]
        for _ in range(4):
            state, _, _, _, _ = env.step(agent.act(state))
        assert agent.updates == 0
        assert all(torch.equal(a, b) for a, b in zip(before, agent.online.parameters(), strict=True))
        with pytest.raises(ValueError, match="schemas differ"):
            DQN.load(model, small.features + 1, small.sbs + 1, env.feature_names)


def test_train_split_and_collision(binary, small, tmp_path):
    with pytest.raises(ValueError):
        train(binary, replace(small, split="test"), tmp_path / "bad")
    with pytest.raises(FileExistsError):
        train(binary, small, tmp_path)


def test_paired_seeds_and_single_seed_sd(binary, small, tmp_path):
    record = compare(binary, small, tmp_path / "comparison", [22], policies=("always-on", "threshold"))
    assert record["passed"]
    assert record["summary"]["threshold"]["energy_wh"]["sample_sd"] is None
    with pytest.raises(ValueError):
        compare(binary, small, tmp_path / "duplicates", [22, 22])


def test_comparison_retains_failure_evidence(binary, small, tmp_path, monkeypatch):
    import importlib
    import json
    from subprocess import TimeoutExpired

    module = importlib.import_module("hetnet.compare")

    def timeout(*args, **kwargs):
        raise TimeoutExpired("test-controlled-timeout", 240)

    monkeypatch.setattr(module.subprocess, "run", timeout)
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="Comparison failed"):
        compare(binary, small, output, [77], policies=("always-on",))
    manifest = json.loads((output / "comparison.json").read_text())
    assert not manifest["passed"] and manifest["records"][0]["exit_code"] == -1
    assert (output / "always-on-seed77/failure.log").exists()
