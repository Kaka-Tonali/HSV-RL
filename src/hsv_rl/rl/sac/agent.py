"""Soft Actor-Critic networks, replay storage, and update logic.

This module is intentionally self-contained: the trainer owns environment
interaction, while the agent owns policy/value networks, replay sampling,
temperature learning, checkpoint IO, and action selection.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_global_seeds(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fanin_init(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.constant_(module.bias, 0.0)


class ReplayBuffer:
    """Fixed-size circular replay buffer for single or batched SAC rollouts."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        capacity: int = 1_000_000,
        storage_device: str | torch.device = "cpu",
    ) -> None:
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.storage_device = torch.device(storage_device)
        self.states = torch.zeros((self.capacity, self.state_dim), dtype=torch.float32, device=self.storage_device)
        self.actions = torch.zeros((self.capacity, self.action_dim), dtype=torch.float32, device=self.storage_device)
        self.rewards = torch.zeros((self.capacity, 1), dtype=torch.float32, device=self.storage_device)
        self.next_states = torch.zeros((self.capacity, self.state_dim), dtype=torch.float32, device=self.storage_device)
        self.dones = torch.zeros((self.capacity, 1), dtype=torch.float32, device=self.storage_device)
        self.position = 0
        self.size = 0

    def push(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray, done: bool) -> None:
        self.states[self.position] = torch.as_tensor(state, dtype=torch.float32, device=self.storage_device)
        self.actions[self.position] = torch.as_tensor(action, dtype=torch.float32, device=self.storage_device)
        self.rewards[self.position, 0] = float(reward)
        self.next_states[self.position] = torch.as_tensor(next_state, dtype=torch.float32, device=self.storage_device)
        self.dones[self.position, 0] = float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def push_many(
        self,
        states: np.ndarray | torch.Tensor,
        actions: np.ndarray | torch.Tensor,
        rewards: np.ndarray | torch.Tensor,
        next_states: np.ndarray | torch.Tensor,
        dones: np.ndarray | torch.Tensor,
    ) -> None:
        """Append one vector step of transitions from the GPU batch backend."""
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
            self.states.index_select(0, indices).to(device),
            self.actions.index_select(0, indices).to(device),
            self.rewards.index_select(0, indices).to(device),
            self.next_states.index_select(0, indices).to(device),
            self.dones.index_select(0, indices).to(device),
        )

    def __len__(self) -> int:
        return self.size


class SquashedGaussianActor(nn.Module):
    """Gaussian policy with tanh squashing for normalized surface commands."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)
        self.net.apply(fanin_init)
        fanin_init(self.mean)
        fanin_init(self.log_std)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.net(state)
        mean = self.mean(x)
        log_std = torch.clamp(self.log_std(x), -20.0, 2.0)
        return mean, log_std

    def sample(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        raw_action = normal.rsample()
        action = torch.tanh(raw_action)
        log_prob = normal.log_prob(raw_action) - torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob

    def deterministic(self, state: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(state)
        return torch.tanh(mean)


class QNetwork(nn.Module):
    """State-action value network used by SAC's twin-critic update."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.net.apply(fanin_init)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, action], dim=-1))


@dataclass
class SACUpdateStats:
    actor_loss: float = 0.0
    critic_loss: float = 0.0
    alpha_loss: float = 0.0
    alpha: float = 0.0
    q1: float = 0.0
    q2: float = 0.0


class SACAgent:
    """Owns SAC model components and implements the standard update equations."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 3,
        hidden_dim: int = 256,
        replay_size: int = 1_000_000,
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        lr_alpha: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        target_entropy: float | None = None,
        replay_storage_device: str | torch.device = "cpu",
        seed: int | None = None,
    ) -> None:
        set_global_seeds(seed)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.target_entropy = float(target_entropy) if target_entropy is not None else -float(action_dim)

        self.actor = SquashedGaussianActor(state_dim, action_dim, hidden_dim).to(device)
        self.critic1 = QNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.critic2 = QNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.target_critic1 = QNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.target_critic2 = QNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=lr_critic)
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=lr_critic)
        self.log_alpha = torch.zeros(1, dtype=torch.float32, requires_grad=True, device=device)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=lr_alpha)
        self.replay_buffer = ReplayBuffer(state_dim, action_dim, replay_size, storage_device=replay_storage_device)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                action = self.actor.deterministic(state_tensor)
            else:
                action, _ = self.actor.sample(state_tensor)
        return action.squeeze(0).cpu().numpy().astype(np.float32)

    def select_action_batch(self, states: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        state_tensor = torch.as_tensor(states, dtype=torch.float32, device=device)
        with torch.no_grad():
            if deterministic:
                action = self.actor.deterministic(state_tensor)
            else:
                action, _ = self.actor.sample(state_tensor)
        return action

    def update(self, batch_size: int) -> dict[str, float]:
        if len(self.replay_buffer) < batch_size:
            return SACUpdateStats(alpha=float(self.alpha.item())).__dict__

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        not_done = 1.0 - dones
        # The entropy term is part of the target value, so alpha is detached here
        # and optimized separately through alpha_loss below.
        with torch.no_grad():
            next_actions, next_log_probs = self.actor.sample(next_states)
            target_q1 = self.target_critic1(next_states, next_actions)
            target_q2 = self.target_critic2(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2) - self.alpha.detach() * next_log_probs
            q_target = rewards + not_done * self.gamma * target_q

        current_q1 = self.critic1(states, actions)
        current_q2 = self.critic2(states, actions)
        critic1_loss = F.mse_loss(current_q1, q_target)
        critic2_loss = F.mse_loss(current_q2, q_target)

        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic1.parameters(), 1.0)
        self.critic1_optimizer.step()

        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic2.parameters(), 1.0)
        self.critic2_optimizer.step()

        # Actor improvement uses newly sampled actions from the current policy.
        new_actions, log_probs = self.actor.sample(states)
        q1_new = self.critic1(states, new_actions)
        q2_new = self.critic2(states, new_actions)
        q_new = torch.min(q1_new, q2_new)
        actor_loss = (self.alpha.detach() * log_probs - q_new).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()

        # Automatic entropy tuning keeps exploration pressure tied to action dim.
        alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        self._soft_update(self.critic1, self.target_critic1)
        self._soft_update(self.critic2, self.target_critic2)

        stats = SACUpdateStats(
            actor_loss=float(actor_loss.item()),
            critic_loss=float((critic1_loss.item() + critic2_loss.item()) * 0.5),
            alpha_loss=float(alpha_loss.item()),
            alpha=float(self.alpha.item()),
            q1=float(current_q1.mean().item()),
            q2=float(current_q2.mean().item()),
        )
        return stats.__dict__

    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        with torch.no_grad():
            for source_param, target_param in zip(source.parameters(), target.parameters()):
                target_param.data.mul_(1.0 - self.tau)
                target_param.data.add_(self.tau * source_param.data)

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        torch.save(self.actor.state_dict(), f"{directory}/actor.pt")
        torch.save(self.critic1.state_dict(), f"{directory}/critic1.pt")
        torch.save(self.critic2.state_dict(), f"{directory}/critic2.pt")
        torch.save(self.target_critic1.state_dict(), f"{directory}/target_critic1.pt")
        torch.save(self.target_critic2.state_dict(), f"{directory}/target_critic2.pt")
        torch.save({"log_alpha": self.log_alpha.detach().cpu()}, f"{directory}/temperature.pt")

    def load(self, directory: str) -> None:
        actor_path = f"{directory}/actor.pt"
        self.actor.load_state_dict(torch.load(actor_path, map_location=device))
        critic1_path = f"{directory}/critic1.pt"
        critic2_path = f"{directory}/critic2.pt"
        if os.path.exists(critic1_path):
            self.critic1.load_state_dict(torch.load(critic1_path, map_location=device))
            self.target_critic1.load_state_dict(self.critic1.state_dict())
        if os.path.exists(critic2_path):
            self.critic2.load_state_dict(torch.load(critic2_path, map_location=device))
            self.target_critic2.load_state_dict(self.critic2.state_dict())
        temperature_path = f"{directory}/temperature.pt"
        if os.path.exists(temperature_path):
            state = torch.load(temperature_path, map_location=device)
            self.log_alpha.data.copy_(state["log_alpha"].to(device))
