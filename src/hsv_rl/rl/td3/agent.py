"""Twin Delayed DDPG agent used by the Residual-TD3 controller."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from hsv_rl.rl.replay import ReplayBuffer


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


class DeterministicActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 3, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )
        self.net.apply(fanin_init)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 3, hidden_dim: int = 256) -> None:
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
        return self.net(torch.cat((state, action), dim=-1))


@dataclass
class TD3UpdateStats:
    actor_loss: float = 0.0
    critic_loss: float = 0.0
    q1: float = 0.0
    q2: float = 0.0


class TD3Agent:
    """Owns TD3 networks, target updates, replay storage, and checkpoint IO."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 3,
        hidden_dim: int = 256,
        replay_size: int = 1_000_000,
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        policy_delay: int = 2,
        replay_storage_device: str | torch.device = "cpu",
        seed: int | None = None,
    ) -> None:
        set_global_seeds(seed)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.policy_delay = max(1, int(policy_delay))
        self.update_step = 0

        self.actor = DeterministicActor(state_dim, action_dim, hidden_dim).to(device)
        self.actor_target = DeterministicActor(state_dim, action_dim, hidden_dim).to(device)
        self.critic1 = QNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.critic2 = QNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.critic1_target = QNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.critic2_target = QNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=lr_critic)
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=lr_critic)
        self.replay_buffer = ReplayBuffer(
            state_dim,
            action_dim,
            replay_size,
            storage_device=replay_storage_device,
            sample_device=device,
        )

    def select_action(self, state: np.ndarray, deterministic: bool = True) -> np.ndarray:
        del deterministic
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            action = self.actor(state_tensor)
        return action.squeeze(0).cpu().numpy().astype(np.float32)

    def select_action_batch(self, states: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        del deterministic
        state_tensor = torch.as_tensor(states, dtype=torch.float32, device=device)
        with torch.no_grad():
            return self.actor(state_tensor)

    def update(self, batch_size: int) -> dict[str, float]:
        if len(self.replay_buffer) < batch_size:
            return TD3UpdateStats().__dict__

        self.update_step += 1
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        not_done = 1.0 - dones
        with torch.no_grad():
            noise = torch.randn_like(actions) * self.policy_noise
            noise = torch.clamp(noise, -self.noise_clip, self.noise_clip)
            next_actions = torch.clamp(self.actor_target(next_states) + noise, -1.0, 1.0)
            target_q1 = self.critic1_target(next_states, next_actions)
            target_q2 = self.critic2_target(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)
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

        actor_loss_value = 0.0
        if self.update_step % self.policy_delay == 0:
            actor_actions = self.actor(states)
            actor_loss = -self.critic1(states, actor_actions).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()
            actor_loss_value = float(actor_loss.item())
            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic1, self.critic1_target)
            self._soft_update(self.critic2, self.critic2_target)

        return TD3UpdateStats(
            actor_loss=actor_loss_value,
            critic_loss=float((critic1_loss.item() + critic2_loss.item()) * 0.5),
            q1=float(current_q1.mean().item()),
            q2=float(current_q2.mean().item()),
        ).__dict__

    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        with torch.no_grad():
            for source_param, target_param in zip(source.parameters(), target.parameters()):
                target_param.data.mul_(1.0 - self.tau)
                target_param.data.add_(self.tau * source_param.data)

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        torch.save(self.actor.state_dict(), f"{directory}/actor.pt")
        torch.save(self.actor_target.state_dict(), f"{directory}/actor_target.pt")
        torch.save(self.critic1.state_dict(), f"{directory}/critic1.pt")
        torch.save(self.critic2.state_dict(), f"{directory}/critic2.pt")
        torch.save(self.critic1_target.state_dict(), f"{directory}/critic1_target.pt")
        torch.save(self.critic2_target.state_dict(), f"{directory}/critic2_target.pt")

    def load(self, directory: str) -> None:
        self.actor.load_state_dict(torch.load(f"{directory}/actor.pt", map_location=device))
        self.actor_target.load_state_dict(self.actor.state_dict())
        critic1_path = f"{directory}/critic1.pt"
        critic2_path = f"{directory}/critic2.pt"
        if os.path.exists(critic1_path):
            self.critic1.load_state_dict(torch.load(critic1_path, map_location=device))
            self.critic1_target.load_state_dict(self.critic1.state_dict())
        if os.path.exists(critic2_path):
            self.critic2.load_state_dict(torch.load(critic2_path, map_location=device))
            self.critic2_target.load_state_dict(self.critic2.state_dict())
