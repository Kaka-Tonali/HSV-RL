from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hsv_rl.control.config import DEFAULT_PARAM_SCALES, default_controller_parameter_state
from hsv_rl.rl.ppo.parameter_adapter import FULL_DIRECT_PARAM_BOUNDS, FULL_DIRECT_PARAM_ORDER


@dataclass
class RewardConfig:
    error_penalty_weight: float = 0.35
    progress_weight: float = 8.0
    relative_tracking_weight: float = 1.0
    worsening_penalty_weight: float = 2.0
    parameter_penalty_weight: float = 0.08
    saturation_penalty: float = 0.05
    hold_bonus_per_step: float = 0.12
    relative_reward_clip: float = 1.0
    relative_reward_epsilon: float = 0.05
    task_scale_floor: float = 0.3
    step_reward_min: float = -10.0
    step_reward_max: float = 2.0
    eta_safe_span: float = 0.01


class RewardModel:
    def __init__(self, config: RewardConfig | None = None) -> None:
        self.config = config or RewardConfig()

    def parameter_deviation_penalty(self, parameter_state: dict[str, float]) -> float:
        cfg = self.config
        if all(key in parameter_state for key in FULL_DIRECT_PARAM_ORDER):
            default_state = default_controller_parameter_state()
            deviations = []
            for key in FULL_DIRECT_PARAM_ORDER:
                low, high = FULL_DIRECT_PARAM_BOUNDS[key]
                span = max(high - low, 1e-8)
                deviations.append(abs(float(parameter_state[key]) - default_state[key]) / span)
            return float(cfg.parameter_penalty_weight * sum(deviations))

        eta_deviation = (
            abs(parameter_state["A_a_eta"] - DEFAULT_PARAM_SCALES["A_a_eta"])
            + abs(parameter_state["B_a_eta"] - DEFAULT_PARAM_SCALES["B_a_eta"])
            + abs(parameter_state["M_a_eta"] - DEFAULT_PARAM_SCALES["M_a_eta"])
        ) / (3.0 * cfg.eta_safe_span)
        gain_deviation = abs(parameter_state["gain_scale"] - DEFAULT_PARAM_SCALES["gain_scale"])
        integral_deviation = abs(parameter_state["integral_scale"] - DEFAULT_PARAM_SCALES["integral_scale"])
        return float(cfg.parameter_penalty_weight * (gain_deviation + integral_deviation + 0.3 * eta_deviation))

    def tracking_relative_values(
        self,
        rl_error_norm: float,
        base_error_norm: float,
        reward_task_scale: float,
        baseline_reward_weight: float,
        use_baseline: bool,
    ) -> tuple[float, float]:
        if not use_baseline:
            return 0.0, 0.0
        cfg = self.config
        relative_reward_raw = (base_error_norm - rl_error_norm) / (reward_task_scale + cfg.relative_reward_epsilon)
        relative_improvement = (base_error_norm - rl_error_norm) / (abs(base_error_norm) + cfg.relative_reward_epsilon)
        clipped = baseline_reward_weight * np.clip(relative_reward_raw, -cfg.relative_reward_clip, cfg.relative_reward_clip)
        return float(clipped), float(relative_improvement)

    def compute_step_reward(
        self,
        rl_error_norm: float,
        base_error_norm: float,
        prev_error_norm: float,
        reward_task_scale: float,
        parameter_state: dict[str, float],
        saturated: bool,
        inside_success_band: bool,
        baseline_reward_weight: float = 1.0,
        use_baseline: bool = True,
    ) -> tuple[float, float, float]:
        cfg = self.config
        task_scale = max(reward_task_scale, cfg.task_scale_floor)
        normalized_error = rl_error_norm / task_scale
        normalized_progress = (prev_error_norm - rl_error_norm) / task_scale
        normalized_worsening = max(0.0, rl_error_norm - prev_error_norm) / task_scale
        relative_reward, relative_improvement = self.tracking_relative_values(
            rl_error_norm,
            base_error_norm,
            reward_task_scale,
            baseline_reward_weight,
            use_baseline,
        )
        reward = -cfg.error_penalty_weight * normalized_error
        reward += cfg.progress_weight * normalized_progress
        reward += cfg.relative_tracking_weight * relative_reward
        reward -= cfg.worsening_penalty_weight * normalized_worsening
        reward -= self.parameter_deviation_penalty(parameter_state)
        if saturated:
            reward -= cfg.saturation_penalty
        if inside_success_band:
            reward += cfg.hold_bonus_per_step
        return float(reward), relative_reward, relative_improvement

    def clip_training_reward(self, reward: float) -> float:
        return float(np.clip(reward, self.config.step_reward_min, self.config.step_reward_max))
