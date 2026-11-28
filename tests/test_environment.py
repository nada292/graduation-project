import csv
import subprocess
from dataclasses import replace

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from hetnet.audit import audit_run, read_csv
from hetnet.config import Scenario
from hetnet.env import HetNetEnv, ProtocolError
from hetnet.runtime import launch


def complete(env, seed=12345, action=0):
    state, _ = env.reset(seed=seed)
    states = [state]
    rewards = []
    done = False
    while not done:
        state, reward, done, truncated, _ = env.step(action)
        assert not truncated
        states.append(state)
        rewards.append(reward)
    return np.array(states), rewards


def test_gym_contract(env):
    check_env(env, skip_render_check=True)


def test_reset_is_reproducible_and_outputs_are_isolated(env):
    first, rewards = complete(env, seed=77)
    folder = env.work
    second, next_rewards = complete(env, seed=77)
    assert np.array_equal(first, second)
    assert rewards == next_rewards
    assert folder != env.work and folder.exists()


@pytest.mark.parametrize("action", [-1, 4, 1.5, True, "1"])
def test_invalid_actions_are_rejected_without_advancing(env, action):
    env.reset(seed=1)
    with pytest.raises(ValueError):
        env.step(action)
    assert env.step_index == 0


def test_terminal_and_early_close(env):
    complete(env)
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(seed=3)
    process = env.process
    env.close()
    env.close()
    assert process.poll() is not None


def test_protocol_timeout_and_malformed_observation(env):
    import queue

    env.messages = queue.Queue()
    env.timeout = 0.01
    with pytest.raises(ProtocolError, match="Timed out"):
        env._read("OBS")
    with pytest.raises(ProtocolError, match="dimension"):
        env._observation([1, 2])
    with pytest.raises(ProtocolError, match="Non-numeric"):
        env._observation(["bad"])


def test_native_output_collision_is_rejected(binary, small, tmp_path):
    args = small.arguments() + ["--episodes=1", "--policy=always-on"]
    first = subprocess.run(launch(binary, tmp_path, args), cwd=tmp_path, capture_output=True, timeout=30)
    assert first.returncode == 0
    file = tmp_path / "hetnet-metrics.csv"
    original = file.read_bytes()
    repeated = subprocess.run(launch(binary, tmp_path, args), cwd=tmp_path, capture_output=True, timeout=30)
    assert repeated.returncode != 0 and file.read_bytes() == original


@pytest.mark.parametrize("wake_delay", [0, 2])
def test_builtin_selftest_accepts_boot_configuration(binary, tmp_path, wake_delay):
    args = ["--selfTest=1", "--sbs=3", "--ues=8", f"--wakeDelay={wake_delay}"]
    result = subprocess.run(launch(binary, tmp_path, args), cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "Self-tests passed" in result.stdout


@pytest.mark.parametrize("mode", ["compact", "full"])
def test_state_and_integral_audit(binary, small, tmp_path, mode):
    cfg = replace(small, stateMode=mode)
    with HetNetEnv(binary, cfg, tmp_path / mode) as env:
        complete(env, action=1)
        result = audit_run(env.work, cfg)
        assert result["features"] == cfg.features


@pytest.mark.parametrize("policy", ["always-on", "macro-only", "random", "threshold"])
def test_native_policies(binary, small, tmp_path, policy):
    work = tmp_path / policy
    work.mkdir()
    result = subprocess.run(
        launch(binary, work, small.arguments() + ["--episodes=1", "--policy=" + policy]),
        cwd=work,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    audit_run(work, small)
    if policy == "macro-only":
        assert all(int(r["serving_bs"]) <= 0 for r in read_csv(work / "hetnet-users.csv"))


def test_admission_reference(binary, small, tmp_path):
    cfg = replace(small, association="admission", rbs=2, minDemand=10, maxDemand=10)
    with HetNetEnv(binary, cfg, tmp_path / "admission") as env:
        complete(env)
        audit_run(env.work, cfg)
        for row in read_csv(env.work / "hetnet-users.csv"):
            if float(row["demand_mbps"]) > 0 and int(row["serving_bs"]) >= 0:
                assert float(row["delivered_mbps"]) >= 1 - 1e-8


@pytest.mark.parametrize("sbs", [3, 40, 50])
def test_sbs_first_schema_and_service(binary, small, tmp_path, sbs):
    cfg = replace(small, sbs=sbs, association="sbs-first", stateMode="compact")
    with HetNetEnv(binary, cfg, tmp_path / f"sbs-first-{sbs}") as env:
        complete(env)
        audit_run(env.work, cfg)
        for row in read_csv(env.work / "hetnet-post-users.csv"):
            if float(row["demand_mbps"]) > 0 and int(row["serving_bs"]) >= 0:
                assert float(row["delivered_mbps"]) + 1e-8 >= min(cfg.minQos, float(row["demand_mbps"]))


def test_boot_cooldown_and_charges(binary, small, tmp_path):
    cfg = replace(small, initialMode="off", wakeDelay=2, wakePower=20)
    with HetNetEnv(binary, cfg, tmp_path / "wake") as env:
        complete(env, action=1)
        audit_run(env.work, cfg)
        actions = read_csv(env.work / "hetnet-actions.csv")
        assert actions[0]["executed_action_id"] == "1"
        assert actions[1]["action_blocked"] == "1"
        assert actions[2]["executed_action_id"] == "1", "A wake completing at the decision time must be processed first"
        assert float(actions[0]["switch_energy_j"]) == cfg.switchingJ
        boot_rows = [r for r in read_csv(env.work / "hetnet-post-bs.csv") if r["bs"] == "1" and r["waking"] == "1"]
        assert boot_rows
        assert all(r["on"] == "0" and r["served_active_ues"] == "0" and float(r["power_w"]) == 20 for r in boot_rows)


@pytest.mark.parametrize(
    "options",
    [
        {"dt": 0},
        {"duration": 1.5},
        {"wakeDelay": -1},
        {"seed": 0},
        {"sbs": 0},
        {"sbs": True},
        {"maxDemand": 0.5},
        {"association": "wrong"},
        {"association": "admission"},
        {"duration": float("nan")},
    ],
)
def test_invalid_configuration(options):
    with pytest.raises((ValueError, TypeError)):
        Scenario(**options)


@pytest.mark.parametrize("option", ["--dt=0", "--duration=1.5", "--wakeDelay=-1", "--seed=0", "--policy=wrong"])
def test_cpp_rejects_invalid_inputs(binary, tmp_path, option):
    result = subprocess.run(launch(binary, tmp_path, [option]), cwd=tmp_path, capture_output=True, timeout=20)
    assert result.returncode != 0


def test_auditor_detects_corruption(env):
    complete(env)
    file = env.work / "hetnet-metrics.csv"
    data = read_csv(file)
    data[0]["energy_j"] = "-999"
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    with pytest.raises(ValueError, match="Energy conservation"):
        audit_run(env.work, env.scenario)


def test_original_omar_compatibility(binary, small, tmp_path):
    reference = binary.parent / "hetnet_reference_omar"
    reference_work = tmp_path / "reference"
    reference_work.mkdir()
    cfg = replace(small, initialMode="on")
    args = [a for a in cfg.arguments() if not a.startswith(("--wakeDelay=", "--wakePower="))]
    result = subprocess.run(
        launch(reference, reference_work, args + ["--episodes=1", "--policy=always-on"]),
        cwd=reference_work,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0
    merged_work = tmp_path / "merged"
    merged_work.mkdir()
    result = subprocess.run(
        launch(binary, merged_work, cfg.arguments() + ["--episodes=1", "--policy=always-on"]),
        cwd=merged_work,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0
    for suffix in ("traffic-events", "topology", "channels", "metrics", "users"):
        old = read_csv(reference_work / f"hetnet-{suffix}.csv", allow_empty=suffix == "traffic-events")
        new = read_csv(merged_work / f"hetnet-{suffix}.csv", allow_empty=suffix == "traffic-events")
        assert len(old) == len(new)
        for a, b in zip(old, new, strict=True):
            assert all(a[key] == b[key] for key in a), (suffix, a, b)
