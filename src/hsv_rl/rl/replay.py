"""Replay storage shared by off-policy RL algorithms."""

from __future__ import annotations

import torch


class ReplayBuffer:
    """Fixed-size circular replay buffer for single or batched rollouts."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        capacity: int = 1_000_000,
        storage_device: str | torch.device = "cpu",
        sample_device: str | torch.device | None = None,
    ) -> None:
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.storage_device = torch.device(storage_device)
        self.sample_device = torch.device(sample_device) if sample_device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.states = torch.zeros((self.capacity, self.state_dim), dtype=torch.float32, device=self.storage_device)
        self.actions = torch.zeros((self.capacity, self.action_dim), dtype=torch.float32, device=self.storage_device)
        self.rewards = torch.zeros((self.capacity, 1), dtype=torch.float32, device=self.storage_device)
        self.next_states = torch.zeros((self.capacity, self.state_dim), dtype=torch.float32, device=self.storage_device)
        self.dones = torch.zeros((self.capacity, 1), dtype=torch.float32, device=self.storage_device)
        self.position = 0
        self.size = 0

    def push(self, state, action, reward: float, next_state, done: bool) -> None:
        self.states[self.position] = torch.as_tensor(state, dtype=torch.float32, device=self.storage_device)
        self.actions[self.position] = torch.as_tensor(action, dtype=torch.float32, device=self.storage_device)
        self.rewards[self.position, 0] = float(reward)
        self.next_states[self.position] = torch.as_tensor(next_state, dtype=torch.float32, device=self.storage_device)
        self.dones[self.position, 0] = float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def push_many(self, states, actions, rewards, next_states, dones) -> None:
        """Append one vector step of transitions from a batched backend."""
        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.storage_device).reshape(-1, self.state_dim)
        actions_t = torch.as_tensor(actions, dtype=torch.float32, device=self.storage_device).reshape(-1, self.action_dim)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.storage_device).reshape(-1, 1)
        next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=self.storage_device).reshape(-1, self.state_dim)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.storage_device).reshape(-1, 1)
        count = int(states_t.shape[0])
        if count == 0:
            return
        if count > self.capacity:
            states_t = states_t[-self.capacity :]
            actions_t = actions_t[-self.capacity :]
            rewards_t = rewards_t[-self.capacity :]
            next_states_t = next_states_t[-self.capacity :]
            dones_t = dones_t[-self.capacity :]
            count = self.capacity
        indices = (torch.arange(count, device=self.storage_device) + self.position) % self.capacity
        self.states.index_copy_(0, indices, states_t)
        self.actions.index_copy_(0, indices, actions_t)
        self.rewards.index_copy_(0, indices, rewards_t)
        self.next_states.index_copy_(0, indices, next_states_t)
        self.dones.index_copy_(0, indices, dones_t)
        self.position = (self.position + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        indices = torch.randint(0, self.size, (int(batch_size),), device=self.storage_device)
        return (
            self.states.index_select(0, indices).to(self.sample_device),
            self.actions.index_select(0, indices).to(self.sample_device),
            self.rewards.index_select(0, indices).to(self.sample_device),
            self.next_states.index_select(0, indices).to(self.sample_device),
            self.dones.index_select(0, indices).to(self.sample_device),
        )

    def __len__(self) -> int:
        return self.size
