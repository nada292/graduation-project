import os
from pathlib import Path

import pytest
from hetnet.config import Scenario
from hetnet.env import HetNetEnv


@pytest.fixture(scope="session")
def binary():
    path = Path(os.environ.get("HETNET_BINARY", "build/native/hetnet")).resolve()
    if not path.is_file():
        pytest.fail("Build the simulator before running QA; HETNET_BINARY may override its path")
    return path


@pytest.fixture
def small():
    return Scenario(sbs=3, ues=8, duration=4, warmup=3, minSwitchInterval=0)


@pytest.fixture
def env(binary, small, tmp_path):
    instance = HetNetEnv(binary, small, tmp_path / "bridge")
    yield instance
    instance.close()
