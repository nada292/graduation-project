"""Explicit experiment choices; these are reconstruction assumptions."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Scenario:
    sbs: int = 40
    ues: int = 150
    rbs: int = 60
    duration: float = 120
    dt: float = 1
    warmup: float = 30
    seed: int = 12345
    run: int = 1
    bandwidth: float = 15e6
    meanArrival: float = 10
    session: float = 5
    minDemand: float = 1
    maxDemand: float = 10
    minQos: float = 1
    sensitivity: float = -110
    association: str = "sinr"
    stateMode: str = "compact"
    initialMode: str = "on"
    split: str = "train"
    minSwitchInterval: float = 3
    switchingJ: float = 5
    wakeDelay: float = 0
    wakePower: float = 20

    def __post_init__(self):
        for key, limit in (("sbs", 1000), ("ues", 10000), ("rbs", 1000), ("seed", 4294944442), ("run", 2**63 - 1)):
            value = getattr(self, key)
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError(f"{key} must be an integer in [1, {limit}]")
        for key in ("duration", "dt", "bandwidth", "meanArrival", "session", "minDemand", "maxDemand", "minQos"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        for key in ("warmup", "minSwitchInterval", "switchingJ", "wakeDelay", "wakePower"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if not math.isfinite(self.sensitivity) or self.maxDemand < self.minDemand:
            raise ValueError("Invalid demand or coverage setting")
        steps = self.duration / self.dt
        if not 1 <= steps <= 1_000_000 or abs(steps - round(steps)) > 1e-8:
            raise ValueError("duration must be an integer multiple of dt")
        for key, choices in {
            "association": {"rx", "sinr", "admission", "sbs-first"},
            "stateMode": {"compact", "full"},
            "initialMode": {"on", "off", "random"},
            "split": {"train", "validation", "test"},
        }.items():
            if getattr(self, key) not in choices:
                raise ValueError(f"Invalid {key}")
        if self.association == "admission" and (self.sbs > 16 or self.ues > 32):
            raise ValueError("Protected admission is limited to SBS<=16, UEs<=32")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def arguments(self):
        return [f"--{key}={value}" for key, value in asdict(self).items()]

    @property
    def features(self):
        if self.stateMode == "compact":
            return 8 + 14 * (self.sbs + 1) + 2 * self.sbs
        return 6 + 5 * (self.sbs + 1) + self.ues * (self.sbs + 3) + 2 * self.sbs
