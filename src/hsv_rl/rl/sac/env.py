"""SAC CPU environment built on the shared direct-surface rollout logic."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hsv_rl.rl.base_env.direct_surface_env import (
    DirectSurfaceControlEnv,
    DirectSurfaceEpisodeMetrics,
    DirectSurfaceRewardConfig,
    ScenarioMode,
)


@dataclass
class SACRewardConfig(DirectSurfaceRewardConfig):
    """SAC-facing reward config with room for algorithm-specific fields."""


@dataclass
class SACEpisodeMetrics(DirectSurfaceEpisodeMetrics):
    """SAC-facing episode metrics."""


@dataclass
class SACSurfaceCommandContext:
    applied_deltas_rad: np.ndarray
    delta_rate_scalar: float


class SACControlEnv(DirectSurfaceControlEnv):
    """Direct surface controller where SAC outputs normalized surface positions."""

    reward_config_class = SACRewardConfig
    episode_metrics_class = SACEpisodeMetrics

    def _prepare_policy_action(self, action: np.ndarray) -> SACSurfaceCommandContext:
        clipped_action = self._clip_policy_action(action)
        target_deltas_rad = clipped_action.astype(np.float64) * self.delta_limit_rad
        applied_deltas_rad, delta_rate_scalar = self._apply_actuator_and_limits(target_deltas_rad)
        self.last_action = np.clip(applied_deltas_rad / self.delta_limit_rad, -1.0, 1.0).astype(np.float32)
        return SACSurfaceCommandContext(
            applied_deltas_rad=applied_deltas_rad,
            delta_rate_scalar=delta_rate_scalar,
        )

    def _apply_policy_action_for_control_step(
        self,
        action_context: SACSurfaceCommandContext,
        is_first_control_step: bool,
    ) -> tuple[np.ndarray, float]:
        del is_first_control_step
        return action_context.applied_deltas_rad, action_context.delta_rate_scalar


__all__ = [
    "SACControlEnv",
    "SACEpisodeMetrics",
    "SACRewardConfig",
    "ScenarioMode",
]
