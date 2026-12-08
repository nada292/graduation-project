"""Gymnasium bridge to the NS-3 analytical process; no shell commands are constructed."""

import csv
import math
import queue
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np

from .config import Scenario
from .runtime import launch


class ProtocolError(RuntimeError):
    pass


class HetNetEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, binary, scenario=None, output_dir=None, timeout=600):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self.binary = Path(binary).resolve()
        self.scenario = scenario or Scenario()
        self.output_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="hetnet-"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = float(timeout)
        self.action_space = gym.spaces.Discrete(self.scenario.sbs + 1)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.scenario.features,), dtype=np.float64)
        self.process = None
        self.episode = 0
        self.done = True
        self.feature_names = []
        self.log = deque(maxlen=64)

    def _pump(self, process, messages):
        try:
            for line in process.stdout:
                messages.put(line.rstrip())
        finally:
            messages.put(None)

    def _read(self, kind):
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                line = self.messages.get(timeout=max(0.001, deadline - time.monotonic()))
            except queue.Empty as error:
                self.close()
                raise ProtocolError(f"Timed out waiting for {kind}") from error
            if line is None:
                self.close()
                raise ProtocolError("Simulator exited before " + kind + ": " + "\n".join(self.log))
            self.log.append(line)
            if line.startswith(kind + ","):
                return line.split(",")
            if time.monotonic() >= deadline:
                self.close()
                raise ProtocolError(f"Timed out waiting for {kind}")

    def _observation(self, fields):
        try:
            observation = np.array(fields, dtype=np.float64)
        except ValueError as error:
            self.close()
            raise ProtocolError("Non-numeric observation") from error
        if observation.shape != self.observation_space.shape or not np.isfinite(observation).all():
            self.close()
            raise ProtocolError("Invalid observation dimension or values")
        return observation

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError("Use Scenario for experiment settings")
        self.close()
        if seed is None and self.episode == 0:
            seed = self.scenario.seed
        super().reset(seed=seed)
        seed = int(seed if seed is not None else self.np_random.integers(1, 4294944443))
        scenario = replace(self.scenario, seed=seed)
        self.work = self.output_dir / f"episode-{self.episode:04d}"
        self.work.mkdir(exist_ok=False)
        self.episode += 1
        args = scenario.arguments() + ["--episodes=1", "--policy=stdin", "--prefix=hetnet"]
        self.process = subprocess.Popen(
            launch(self.binary, self.work, args),
            cwd=self.work,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.messages = queue.Queue()
        self.reader = threading.Thread(target=self._pump, args=(self.process, self.messages), daemon=True)
        self.reader.start()
        fields = self._read("OBS")
        if fields[1:3] != ["0", "0"]:
            self.close()
            raise ProtocolError("Unexpected initial episode/step")
        with (self.work / "hetnet-schema.csv").open(newline="") as stream:
            self.feature_names = [row["feature_name"] for row in csv.DictReader(stream)]
        if len(set(self.feature_names)) != scenario.features:
            self.close()
            raise ProtocolError("Feature schema mismatch")
        self.current_seed, self.step_index, self.done = seed, 0, False
        return self._observation(fields[3:]), {"seed": seed, "step": 0}

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset before step or after termination")
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            raise ValueError("Action must be an integer in [0, SBS]")
        try:
            self.process.stdin.write(str(int(action)) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            self.close()
            raise ProtocolError("Simulator input closed") from error
        fields = self._read("RESULT")
        if fields[1:3] != ["0", str(self.step_index)] or fields[4] not in {"0", "1"}:
            self.close()
            raise ProtocolError("Unexpected transition sequence")
        reward = float(fields[3])
        observation = self._observation(fields[5:])
        if not np.isfinite(reward):
            self.close()
            raise ProtocolError("Nonfinite reward")
        self.done = fields[4] == "1"
        self.step_index += 1
        if not self.done:
            ready = self._read("OBS")
            if ready[1:3] != ["0", str(self.step_index)] or not np.array_equal(
                observation, self._observation(ready[3:])
            ):
                self.close()
                raise ProtocolError("Next state differs from following observation")
        else:
            try:
                status = self.process.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired as error:
                self.close()
                raise ProtocolError("Simulator failed to finish") from error
            if status != 0:
                self.close()
                raise ProtocolError(f"Simulator failed with exit {status}")
        return observation, reward, self.done, False, {"seed": self.current_seed, "step": self.step_index}

    def close(self):
        self.done = True
        process = self.process
        if process is None:
            return
        if process.stdin:
            process.stdin.close()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        if hasattr(self, "reader"):
            self.reader.join(timeout=2)
        if process.stdout:
            process.stdout.close()
        self.process = None
