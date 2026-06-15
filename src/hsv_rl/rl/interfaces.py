from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch


@dataclass
class ActionBatch:
    actions: np.ndarray
    values: np.ndarray | None = None
    log_probs: np.ndarray | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchedEnvStep:
    states: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    infos: dict[str, torch.Tensor] = field(default_factory=dict)


@runtime_checkable
class RLEnvironment(Protocol):
    def reset(self, episode_index: int = 0) -> np.ndarray:
        ...

    def step(self, action: Any) -> tuple[Any, ...]:
        ...

    def get_episode_metrics(self) -> Any:
        ...


@runtime_checkable
class RLAgent(Protocol):
    def select_action(self, state: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        ...

    def save(self, directory: str) -> None:
        ...

    def load(self, directory: str) -> None:
        ...
