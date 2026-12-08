"""Small linear-action Double DQN; all settings are explicit reconstruction choices."""

import random
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class LearnerSettings:
    hidden: int = 64
    batch: int = 32
    replay: int = 10000
    gamma: float = 0.99
    learning_rate: float = 0.001
    target_interval: int = 50

    def __post_init__(self):
        if min(self.hidden, self.batch, self.replay, self.target_interval) < 1 or self.replay < self.batch:
            raise ValueError("Invalid replay or network sizes")
        if not 0 <= self.gamma <= 1 or not 0 < self.learning_rate < float("inf"):
            raise ValueError("Invalid learning settings")


class DQN:
    def __init__(self, features, actions, seed=12345, settings=None):
        self.settings = settings or LearnerSettings()
        self.features, self.actions = features, actions
        self.rng = random.Random(seed)
        torch.manual_seed(seed)
        self.online = nn.Sequential(
            nn.Linear(features, self.settings.hidden),
            nn.ReLU(),
            nn.Linear(self.settings.hidden, self.settings.hidden),
            nn.ReLU(),
            nn.Linear(self.settings.hidden, actions),
        )
        self.target = nn.Sequential(
            nn.Linear(features, self.settings.hidden),
            nn.ReLU(),
            nn.Linear(self.settings.hidden, self.settings.hidden),
            nn.ReLU(),
            nn.Linear(self.settings.hidden, actions),
        )
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.settings.learning_rate)
        self.memory = deque(maxlen=self.settings.replay)
        self.updates = 0

    def act(self, observation, epsilon=0):
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0,1]")
        if epsilon and self.rng.random() < epsilon:
            return self.rng.randrange(self.actions)
        with torch.no_grad():
            values = self.online(torch.as_tensor(observation, dtype=torch.float32))
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite Q values")
        return int(values.argmax().item())

    def remember(self, state, action, reward, next_state, terminated):
        self.memory.append(
            (np.array(state, copy=True), int(action), float(reward), np.array(next_state, copy=True), bool(terminated))
        )

    def update(self):
        if len(self.memory) < self.settings.batch:
            return None
        states, actions, rewards, following, terminal = zip(
            *self.rng.sample(list(self.memory), self.settings.batch), strict=True
        )
        states = torch.as_tensor(np.array(states), dtype=torch.float32)
        following = torch.as_tensor(np.array(following), dtype=torch.float32)
        actions = torch.tensor(actions, dtype=torch.int64).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        terminal = torch.tensor(terminal, dtype=torch.float32)
        predicted = self.online(states).gather(1, actions).squeeze(1)
        with torch.no_grad():
            selected = self.online(following).argmax(dim=1, keepdim=True)
            future = self.target(following).gather(1, selected).squeeze(1)
            expected = rewards + self.settings.gamma * (1 - terminal) * future
        loss = nn.functional.smooth_l1_loss(predicted, expected)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.settings.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path, feature_names):
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        torch.save(
            {
                "format": 1,
                "features": self.features,
                "actions": self.actions,
                "hidden": self.settings.hidden,
                "feature_names": list(feature_names),
                "weights": self.online.state_dict(),
            },
            path,
        )

    def training_state(self):
        """CPU tensors and primitive types keep weights_only loading available."""
        return {
            "format": 1,
            "features": self.features,
            "actions": self.actions,
            "settings": asdict(self.settings),
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
            "memory": [
                (torch.from_numpy(s.copy()), a, r, torch.from_numpy(n.copy()), t) for s, a, r, n, t in self.memory
            ],
            "rng": self.rng.getstate(),
            "torch_rng": torch.get_rng_state(),
        }

    @classmethod
    def from_training_state(cls, state, features, actions):
        if (state["format"], state["features"], state["actions"]) != (1, features, actions):
            raise ValueError("Training checkpoint and environment schemas differ")
        agent = cls(features, actions, settings=LearnerSettings(**state["settings"]))
        agent.online.load_state_dict(state["online"])
        agent.target.load_state_dict(state["target"])
        agent.optimizer.load_state_dict(state["optimizer"])
        agent.updates = int(state["updates"])
        if agent.updates < 0 or len(state["memory"]) > agent.settings.replay:
            raise ValueError("Invalid training checkpoint counters")
        for s, a, r, n, t in state["memory"]:
            if s.shape != (features,) or n.shape != (features,) or not 0 <= a < actions:
                raise ValueError("Invalid replay transition in training checkpoint")
            agent.remember(s.numpy(), a, r, n.numpy(), t)
        agent.rng.setstate(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        return agent

    @classmethod
    def load(cls, path, features, actions, feature_names):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (payload["format"], payload["features"], payload["actions"], payload["feature_names"]) != (
            1,
            features,
            actions,
            list(feature_names),
        ):
            raise ValueError("Checkpoint and environment schemas differ")
        agent = cls(features, actions, settings=LearnerSettings(hidden=payload["hidden"]))
        agent.online.load_state_dict(payload["weights"])
        agent.target.load_state_dict(payload["weights"])
        agent.online.eval()
        return agent
