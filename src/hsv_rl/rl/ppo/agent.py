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


def orthogonal_init(module: nn.Module, gain: float = np.sqrt(2.0)) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        nn.init.constant_(module.bias, 0.0)


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_dim // 2, action_dim)

        init_log_std = torch.tensor([-1.0, -1.0, -2.0, -2.0, -2.0], dtype=torch.float32)
        if action_dim != 5:
            init_log_std = torch.full((action_dim,), -1.25, dtype=torch.float32)
        self.log_std = nn.Parameter(init_log_std)

        self.backbone.apply(orthogonal_init)
        orthogonal_init(self.mean_head, gain=0.01)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.backbone(state)
        mean = torch.tanh(self.mean_head(x))
        log_std = torch.clamp(self.log_std, min=-4.0, max=0.5)
        std = torch.exp(log_std).expand_as(mean)
        return mean, std


class Critic(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.net.apply(orthogonal_init)
        orthogonal_init(self.net[-1], gain=1.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


@dataclass
class RolloutBatch:
    states: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    values: torch.Tensor


class RolloutBuffer:
    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.rewards: list[float] = []
        self.values: list[float] = []
        self.log_probs: list[float] = []
        self.dones: list[bool] = []

    def push(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
    ) -> None:
        self.states.append(np.asarray(state, dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.log_probs.append(float(log_prob))
        self.dones.append(bool(done))

    def __len__(self) -> int:
        return len(self.states)

    def build_batch(self, gamma: float, gae_lambda: float, last_value: float, torch_device: torch.device) -> RolloutBatch:
        rewards = np.asarray(self.rewards, dtype=np.float32)
        values = np.asarray(self.values + [last_value], dtype=np.float32)
        dones = np.asarray(self.dones, dtype=np.float32)

        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for step in reversed(range(len(rewards))):
            non_terminal = 1.0 - dones[step]
            delta = rewards[step] + gamma * values[step + 1] * non_terminal - values[step]
            gae = delta + gamma * gae_lambda * non_terminal * gae
            advantages[step] = gae
        returns = advantages + values[:-1]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return RolloutBatch(
            states=torch.as_tensor(np.asarray(self.states), dtype=torch.float32, device=torch_device),
            actions=torch.as_tensor(np.asarray(self.actions), dtype=torch.float32, device=torch_device),
            old_log_probs=torch.as_tensor(np.asarray(self.log_probs), dtype=torch.float32, device=torch_device).unsqueeze(-1),
            returns=torch.as_tensor(returns, dtype=torch.float32, device=torch_device).unsqueeze(-1),
            advantages=torch.as_tensor(advantages, dtype=torch.float32, device=torch_device).unsqueeze(-1),
            values=torch.as_tensor(np.asarray(self.values), dtype=torch.float32, device=torch_device).unsqueeze(-1),
        )


class BatchedRolloutBuffer:
    def __init__(self, rollout_steps: int, num_envs: int, torch_device: torch.device) -> None:
        self.rollout_steps = int(rollout_steps)
        self.num_envs = int(num_envs)
        self.device = torch_device
        self.clear()

    def clear(self) -> None:
        self.states: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []
        self.rewards: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []
        self.log_probs: list[torch.Tensor] = []
        self.dones: list[torch.Tensor] = []

    def push(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        values: torch.Tensor,
        log_probs: torch.Tensor,
        dones: torch.Tensor,
    ) -> None:
        self.states.append(states.detach().to(self.device))
        self.actions.append(actions.detach().to(self.device))
        self.rewards.append(rewards.detach().to(self.device))
        self.values.append(values.detach().to(self.device))
        self.log_probs.append(log_probs.detach().to(self.device))
        self.dones.append(dones.detach().to(self.device, dtype=torch.bool))

    def __len__(self) -> int:
        return len(self.states)

    def is_full(self) -> bool:
        return len(self) >= self.rollout_steps

    def build_batch(self, gamma: float, gae_lambda: float, last_values: torch.Tensor) -> RolloutBatch:
        if len(self) == 0:
            raise ValueError("Cannot build PPO batch from an empty rollout buffer")

        states = torch.stack(self.states, dim=0)
        actions = torch.stack(self.actions, dim=0)
        rewards = torch.stack(self.rewards, dim=0)
        values = torch.stack(self.values, dim=0)
        log_probs = torch.stack(self.log_probs, dim=0)
        dones = torch.stack(self.dones, dim=0).to(dtype=torch.float32)
        last_values = last_values.detach().to(self.device).reshape(1, self.num_envs)
        values_with_bootstrap = torch.cat((values, last_values), dim=0)

        advantages = torch.zeros_like(rewards)
        gae = torch.zeros(self.num_envs, device=self.device, dtype=rewards.dtype)
        for step in reversed(range(rewards.shape[0])):
            non_terminal = 1.0 - dones[step]
            delta = rewards[step] + gamma * values_with_bootstrap[step + 1] * non_terminal - values_with_bootstrap[step]
            gae = delta + gamma * gae_lambda * non_terminal * gae
            advantages[step] = gae
        returns = advantages + values
        flat_advantages = advantages.reshape(-1)
        flat_advantages = (flat_advantages - flat_advantages.mean()) / (flat_advantages.std() + 1e-8)

        return RolloutBatch(
            states=states.reshape(-1, states.shape[-1]),
            actions=actions.reshape(-1, actions.shape[-1]),
            old_log_probs=log_probs.reshape(-1, 1),
            returns=returns.reshape(-1, 1),
            advantages=flat_advantages.reshape(-1, 1),
            values=values.reshape(-1, 1),
        )


class PPOAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        lr_actor: float = 3e-4,
        lr_critic: float = 1e-3,
        gamma: float = 0.995,
        gae_lambda: float = 0.97,
        clip_epsilon: float = 0.15,
        entropy_coef: float = 0.005,
        batch_size: int = 256,
        ppo_epochs: int = 10,
        seed: int | None = None,
        torch_device: torch.device | str | None = None,
    ) -> None:
        set_global_seeds(seed)

        self.device = torch.device(torch_device) if torch_device is not None else device
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.batch_size = batch_size
        self.ppo_epochs = ppo_epochs

        self.actor = Actor(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic = Critic(state_dim, hidden_dim).to(self.device)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        self.rollout_buffer = RolloutBuffer()

    def _distribution(self, states: torch.Tensor) -> tuple[torch.distributions.Normal, torch.Tensor]:
        mean, std = self.actor(states)
        dist = torch.distributions.Normal(mean, std)
        value = self.critic(states)
        return dist, value

    def select_action(self, state: np.ndarray, add_noise: bool = True) -> tuple[np.ndarray, float, float]:
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            dist, value = self._distribution(state_tensor)
            action = dist.sample() if add_noise else dist.mean
            action = torch.clamp(action, -1.0, 1.0)
            log_prob = dist.log_prob(action).sum(dim=-1)
        return action.squeeze(0).cpu().numpy(), float(value.item()), float(log_prob.item())

    def select_action_batch(self, states: torch.Tensor, add_noise: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state_tensor = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            dist, values = self._distribution(state_tensor)
            actions = dist.sample() if add_noise else dist.mean
            actions = torch.clamp(actions, -1.0, 1.0)
            log_probs = dist.log_prob(actions).sum(dim=-1)
        return actions, values.squeeze(-1), log_probs

    def value(self, state: np.ndarray) -> float:
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return float(self.critic(state_tensor).item())

    def value_batch(self, states: torch.Tensor) -> torch.Tensor:
        state_tensor = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            return self.critic(state_tensor).squeeze(-1)

    def update(self, last_value: float) -> dict[str, float]:
        if len(self.rollout_buffer) == 0:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}

        batch = self.rollout_buffer.build_batch(self.gamma, self.gae_lambda, last_value, self.device)
        stats = self.update_from_batch(batch)
        self.rollout_buffer.clear()
        return stats

    def update_from_batch(self, batch: RolloutBatch) -> dict[str, float]:
        actor_losses: list[float] = []
        critic_losses: list[float] = []
        entropies: list[float] = []

        batch = RolloutBatch(
            states=batch.states.to(self.device),
            actions=batch.actions.to(self.device),
            old_log_probs=batch.old_log_probs.to(self.device),
            returns=batch.returns.to(self.device),
            advantages=batch.advantages.to(self.device),
            values=batch.values.to(self.device),
        )
        num_samples = batch.states.size(0)
        for _ in range(self.ppo_epochs):
            indices = torch.randperm(num_samples, device=self.device)
            for start in range(0, num_samples, self.batch_size):
                batch_idx = indices[start:start + self.batch_size]

                states = batch.states.index_select(0, batch_idx)
                actions = batch.actions.index_select(0, batch_idx)
                old_log_probs = batch.old_log_probs.index_select(0, batch_idx)
                returns = batch.returns.index_select(0, batch_idx)
                advantages = batch.advantages.index_select(0, batch_idx)

                dist, values = self._distribution(states)
                new_log_probs = dist.log_prob(actions).sum(dim=-1, keepdim=True)
                ratios = torch.exp(new_log_probs - old_log_probs)

                unclipped = ratios * advantages
                clipped = torch.clamp(ratios, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
                actor_loss = -torch.min(unclipped, clipped).mean()
                entropy = dist.entropy().sum(dim=-1).mean()
                actor_loss = actor_loss - self.entropy_coef * entropy
                critic_loss = F.mse_loss(values, returns)

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()

                actor_losses.append(float(actor_loss.item()))
                critic_losses.append(float(critic_loss.item()))
                entropies.append(float(entropy.item()))

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
        }

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        torch.save(self.actor.state_dict(), f"{directory}/actor.pt")
        torch.save(self.critic.state_dict(), f"{directory}/critic.pt")

    def load(self, directory: str) -> None:
        actor_path = f"{directory}/actor.pt"
        critic_path = f"{directory}/critic.pt"
        self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
        self.critic.load_state_dict(torch.load(critic_path, map_location=self.device))
