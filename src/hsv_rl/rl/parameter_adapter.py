from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from hsv_rl.control.config import DEFAULT_PARAM_SCALES


@dataclass
class ParameterAdapterConfig:
    param_base_values: dict[str, float] = field(
        default_factory=lambda: {
            "gain_scale": 1.0,
            "integral_scale": 1.0,
            "A_a_eta": DEFAULT_PARAM_SCALES["A_a_eta"],
            "B_a_eta": DEFAULT_PARAM_SCALES["B_a_eta"],
            "M_a_eta": DEFAULT_PARAM_SCALES["M_a_eta"],
        }
    )
    param_delta_bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "gain_delta": (-0.15, 0.25),
            "integral_delta": (-0.20, 0.10),
            "A_a_eta_delta": (-0.01, 0.01),
            "B_a_eta_delta": (-0.01, 0.01),
            "M_a_eta_delta": (-0.01, 0.01),
        }
    )
    smoothing_alpha: float = 0.2
    integral_gain_margin: float = 0.05


class ParameterAdapter:
    param_delta_order = [
        "gain_delta",
        "integral_delta",
        "A_a_eta_delta",
        "B_a_eta_delta",
        "M_a_eta_delta",
    ]
    delta_to_effective_key = {
        "gain_delta": "gain_scale",
        "integral_delta": "integral_scale",
        "A_a_eta_delta": "A_a_eta",
        "B_a_eta_delta": "B_a_eta",
        "M_a_eta_delta": "M_a_eta",
    }

    def __init__(self, config: ParameterAdapterConfig | None = None) -> None:
        self.config = config or ParameterAdapterConfig()

    def default_state(self) -> dict[str, float]:
        return self.clip(DEFAULT_PARAM_SCALES)

    def clip(self, parameter_state: dict[str, float]) -> dict[str, float]:
        return self.compose_state(self.delta_state_from_mapping(parameter_state))

    def delta_state_from_mapping(self, parameter_state: dict[str, float]) -> dict[str, float]:
        delta_state: dict[str, float] = {}
        for delta_key in self.param_delta_order:
            effective_key = self.delta_to_effective_key[delta_key]
            base_value = self.config.param_base_values[effective_key]
            if delta_key in parameter_state:
                value = float(parameter_state[delta_key])
            elif effective_key in parameter_state:
                value = float(parameter_state[effective_key]) - base_value
            else:
                value = 0.0
            low, high = self.config.param_delta_bounds[delta_key]
            delta_state[delta_key] = float(np.clip(value, low, high))
        return self.apply_integral_constraint(delta_state)

    def compose_state(self, delta_state: dict[str, float]) -> dict[str, float]:
        constrained_delta = self.apply_integral_constraint(dict(delta_state))
        state = dict(constrained_delta)
        for delta_key in self.param_delta_order:
            effective_key = self.delta_to_effective_key[delta_key]
            state[effective_key] = self.config.param_base_values[effective_key] + constrained_delta[delta_key]
        return state

    def apply_integral_constraint(self, delta_state: dict[str, float]) -> dict[str, float]:
        gain_scale = self.config.param_base_values["gain_scale"] + delta_state["gain_delta"]
        max_integral_scale = gain_scale + self.config.integral_gain_margin
        max_integral_delta = max_integral_scale - self.config.param_base_values["integral_scale"]
        low, high = self.config.param_delta_bounds["integral_delta"]
        delta_state["integral_delta"] = float(np.clip(delta_state["integral_delta"], low, min(high, max_integral_delta)))
        return delta_state

    def action_to_target_delta(self, delta_key: str, action_value: float) -> float:
        low, high = self.config.param_delta_bounds[delta_key]
        if action_value >= 0.0:
            return float(action_value * high)
        return float(action_value * abs(low))

    def normalized_delta(self, parameter_state: dict[str, float], delta_key: str) -> float:
        value = float(parameter_state[delta_key])
        low, high = self.config.param_delta_bounds[delta_key]
        denom = high if value >= 0.0 else abs(low)
        if denom <= 0.0:
            return 0.0
        return float(np.clip(value / denom, -1.0, 1.0))

    def apply_action_target(self, parameter_state: dict[str, float], action: np.ndarray) -> dict[str, float]:
        clipped_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        current_delta = {key: float(parameter_state[key]) for key in self.param_delta_order}
        for idx, key in enumerate(self.param_delta_order):
            target = self.action_to_target_delta(key, float(clipped_action[idx]))
            current_delta[key] += self.config.smoothing_alpha * (target - current_delta[key])
            low, high = self.config.param_delta_bounds[key]
            current_delta[key] = float(np.clip(current_delta[key], low, high))
        return self.compose_state(current_delta)
