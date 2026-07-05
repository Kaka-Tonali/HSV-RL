from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from hsv_rl.control.config import (
    CONTROLLER_PARAMETER_ORDER,
    DEFAULT_PARAM_SCALES,
    default_controller_parameter_state,
)


DIRECT_PARAM_BOUNDS = {
    "gain_scale": (0.85, 1.25),
    "integral_scale": (0.80, 1.10),
    "A_a_eta": (0.07, 0.09),
    "B_a_eta": (0.07, 0.09),
    "M_a_eta": (0.07, 0.09),
}
DIRECT_PARAM_ORDER = ["gain_scale", "integral_scale", "A_a_eta", "B_a_eta", "M_a_eta"]
FULL_DIRECT_PARAM_BOUNDS = {
    "A_a": (0.1, 10.0),
    "B_a": (0.1, 10.0),
    "M_a": (0.1, 10.0),
    "A_aL": (0.1, 10.0),
    "B_aL": (0.1, 10.0),
    "M_aL": (0.1, 10.0),
    "A_a_eta": (0.06, 0.10),
    "B_a_eta": (0.06, 0.10),
    "M_a_eta": (0.06, 0.10),
}
FULL_DIRECT_PARAM_ORDER = list(CONTROLLER_PARAMETER_ORDER)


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
    direct_param_bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DIRECT_PARAM_BOUNDS)
    )
    full_direct_param_bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(FULL_DIRECT_PARAM_BOUNDS)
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
    direct_param_order = DIRECT_PARAM_ORDER
    full_direct_param_order = FULL_DIRECT_PARAM_ORDER

    def __init__(self, config: ParameterAdapterConfig | None = None) -> None:
        self.config = config or ParameterAdapterConfig()

    def default_state(self) -> dict[str, float]:
        return self.clip(DEFAULT_PARAM_SCALES)

    def default_full_direct_state(self) -> dict[str, float]:
        return self.full_direct_state_from_mapping(default_controller_parameter_state())

    def action_dim_for_mode(self, parameter_action_mode: str) -> int:
        if parameter_action_mode == "full_direct":
            return len(self.full_direct_param_order)
        return len(self.param_delta_order)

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

    def action_to_direct_parameter_state(self, action: np.ndarray) -> dict[str, float]:
        clipped_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        values: dict[str, float] = {}
        for idx, key in enumerate(self.direct_param_order):
            low, high = self.config.direct_param_bounds[key]
            normalized = float(clipped_action[idx]) if idx < clipped_action.size else 0.0
            values[key] = float(low + 0.5 * (normalized + 1.0) * (high - low))
        values = self.apply_direct_integral_constraint(values)
        return self.clip(values)

    def apply_direct_integral_constraint(self, parameter_state: dict[str, float]) -> dict[str, float]:
        constrained = dict(parameter_state)
        max_integral = constrained["gain_scale"] + self.config.integral_gain_margin
        low, high = self.config.direct_param_bounds["integral_scale"]
        constrained["integral_scale"] = float(np.clip(constrained["integral_scale"], low, min(high, max_integral)))
        return constrained

    def normalized_direct_value(self, parameter_state: dict[str, float], key: str) -> float:
        low, high = self.config.direct_param_bounds[key]
        if high <= low:
            return 0.0
        value = float(parameter_state[key])
        return float(np.clip(2.0 * (value - low) / (high - low) - 1.0, -1.0, 1.0))

    def full_direct_state_from_mapping(self, parameter_state: dict[str, float]) -> dict[str, float]:
        defaults = default_controller_parameter_state()
        values: dict[str, float] = {}
        for key in self.full_direct_param_order:
            low, high = self.config.full_direct_param_bounds[key]
            value = float(parameter_state.get(key, defaults[key]))
            values[key] = float(np.clip(value, low, high))
        return values

    def action_to_full_direct_parameter_state(self, action: np.ndarray) -> dict[str, float]:
        action_array = np.asarray(action, dtype=np.float32).reshape(-1)
        if action_array.size < len(self.full_direct_param_order):
            raise ValueError(
                f"full_direct actions must have at least {len(self.full_direct_param_order)} values; "
                f"got {action_array.size}"
            )
        clipped_action = np.clip(action_array[: len(self.full_direct_param_order)], -1.0, 1.0)
        values: dict[str, float] = {}
        for idx, key in enumerate(self.full_direct_param_order):
            low, high = self.config.full_direct_param_bounds[key]
            values[key] = float(low + 0.5 * (float(clipped_action[idx]) + 1.0) * (high - low))
        return values

    def normalized_full_direct_value(self, parameter_state: dict[str, float], key: str) -> float:
        low, high = self.config.full_direct_param_bounds[key]
        if high <= low:
            return 0.0
        value = float(parameter_state[key])
        return float(np.clip(2.0 * (value - low) / (high - low) - 1.0, -1.0, 1.0))
