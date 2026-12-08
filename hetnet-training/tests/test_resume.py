import json
from dataclasses import replace

import pytest
import torch
from hetnet import checkpoint
from hetnet.checkpoint import load_latest, training_lock
from hetnet.dqn import LearnerSettings
from hetnet.env import HetNetEnv, ProtocolError
from hetnet.train import train


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal_tree(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            equal_tree(x, y)
    else:
        assert a == b


@pytest.fixture
def resumable(small):
    return replace(small, association="sbs-first", wakeDelay=2)


@pytest.fixture
def learner():
    return LearnerSettings(hidden=8, batch=2, replay=5, target_interval=3)


def compare_runs(a, b):
    first, _, _ = load_latest(a)
    second, _, _ = load_latest(b)
    equal_tree(first["agent"], second["agent"])
    for key in ("transitions", "losses", "episode_returns", "completed_episodes", "initial_weights"):
        equal_tree(first[key], second[key])


def test_resume_equals_uninterrupted_training(binary, resumable, learner, tmp_path):
    whole, staged = tmp_path / "whole", tmp_path / "staged"
    train(binary, resumable, whole, episodes=3, settings=learner, timeout=7)
    train(binary, resumable, staged, episodes=1, settings=learner, timeout=7)
    record = train(binary, resumable, staged, episodes=3, timeout=9, resume=True)
    assert record["episodes"] == 3 and record["transitions"] == 12 and record["gradient_updates"] == 11
    assert record["timeout_s"] == 9
    assert len(list((staged / "checkpoints").glob("episode-*"))) == 3
    compare_runs(whole, staged)


def test_interruption_retains_last_episode_and_resumes_exactly(binary, resumable, learner, tmp_path, monkeypatch):
    whole, interrupted = tmp_path / "whole", tmp_path / "interrupted"
    train(binary, resumable, whole, episodes=3, settings=learner)
    original = HetNetEnv.step

    def fail_in_second_episode(self, action):
        if self.episode == 2 and self.step_index == 1:
            raise KeyboardInterrupt("test interruption")
        return original(self, action)

    monkeypatch.setattr(HetNetEnv, "step", fail_in_second_episode)
    with pytest.raises(KeyboardInterrupt):
        train(binary, resumable, interrupted, episodes=3, settings=learner)
    saved, _, _ = load_latest(interrupted)
    assert saved["completed_episodes"] == 1
    assert json.loads((interrupted / "run-status.json").read_text())["status"] == "interrupted"
    attempts_before = set((interrupted / "environment").iterdir())
    monkeypatch.setattr(HetNetEnv, "step", original)
    train(binary, resumable, interrupted, episodes=3, resume=True)
    assert attempts_before < set((interrupted / "environment").iterdir())
    compare_runs(whole, interrupted)


def test_resume_recovers_committed_generation_when_alias_publication_fails(
    binary, resumable, learner, tmp_path, monkeypatch
):
    whole, interrupted = tmp_path / "whole", tmp_path / "interrupted"
    train(binary, resumable, whole, episodes=3, settings=learner)
    original = checkpoint.publish_exports

    def fail_aliases(output, generation):
        if generation.name == "episode-000002":
            raise OSError("test interruption after directory commit")
        return original(output, generation)

    monkeypatch.setattr(checkpoint, "publish_exports", fail_aliases)
    with pytest.raises(OSError, match="directory commit"):
        train(binary, resumable, interrupted, episodes=3, settings=learner)
    assert load_latest(interrupted)[0]["completed_episodes"] == 2
    monkeypatch.setattr(checkpoint, "publish_exports", original)
    train(binary, resumable, interrupted, episodes=3, resume=True)
    compare_runs(whole, interrupted)


def test_corrupt_checkpoint_and_changed_scenario_are_rejected(binary, resumable, learner, tmp_path):
    output = tmp_path / "training"
    train(binary, resumable, output, episodes=1, settings=learner)
    with pytest.raises(ValueError, match="scenario"):
        train(binary, replace(resumable, seed=resumable.seed + 1), output, episodes=2, resume=True)
    with pytest.raises(ValueError):
        train(binary, resumable, output, episodes=0, resume=True)
    _, _, generation = load_latest(output)
    with (generation / "state.pt").open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="hash mismatch"):
        train(binary, resumable, output, episodes=2, resume=True)


def test_resume_lock_prevents_parallel_writers(binary, resumable, learner, tmp_path):
    output = tmp_path / "training"
    train(binary, resumable, output, episodes=1, settings=learner)
    with training_lock(output), pytest.raises(RuntimeError, match="already in use"):
        train(binary, resumable, output, episodes=2, resume=True)


def fake_simulator(path, features, delay):
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import sys,time\n"
        f"n={features}\n"
        "with open('hetnet-schema.csv','w') as f:\n"
        " f.write('feature_name\\n'+''.join('f%d\\n'%i for i in range(n)))\n"
        "values=','.join('0' for _ in range(n))\n"
        "print('OBS,0,0,'+values,flush=True)\n"
        "action=sys.stdin.readline()\n"
        f"time.sleep({delay})\n"
        "print('RESULT,0,0,0,1,'+values,flush=True)\n"
    )
    path.chmod(0o755)
    return path


def test_reply_longer_than_old_30_second_limit_is_accepted(small, tmp_path):
    scenario = replace(small, duration=1)
    binary = fake_simulator(tmp_path / "slow-simulator", scenario.features, 31)
    with HetNetEnv(binary, scenario, tmp_path / "long-response") as env:
        assert env.timeout == 600
        env.reset(seed=1)
        _, _, terminated, _, _ = env.step(0)
        assert terminated


def test_configured_short_timeout_still_stops_an_unresponsive_step(small, tmp_path):
    scenario = replace(small, duration=1)
    binary = fake_simulator(tmp_path / "slow-simulator", scenario.features, 0.5)
    with HetNetEnv(binary, scenario, tmp_path / "timeout", timeout=0.15) as env:
        env.reset(seed=1)
        with pytest.raises(ProtocolError, match="Timed out waiting for RESULT"):
            env.step(0)
        assert env.process is None


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_timeout_is_rejected(binary, small, tmp_path, timeout):
    with pytest.raises(ValueError, match="timeout"):
        HetNetEnv(binary, small, tmp_path / "env", timeout=timeout)
    with pytest.raises(ValueError, match="timeout"):
        train(binary, small, tmp_path / "training", timeout=timeout)
