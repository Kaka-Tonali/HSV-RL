from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from hsv_rl.control.allocation import ControlAllocator
from hsv_rl.control.config import DEFAULT_PARAM_SCALES, controller_parameters_from_state
from hsv_rl.core.command import ReferenceCommand
from hsv_rl.simulation.config import TimeConfig
from hsv_rl.simulation.scenario import create_controller_state, create_vehicle_params, create_vehicle_state
from hsv_rl.simulation.stepper import SimulationStepper
from hsv_rl.rl.ppo.parameter_adapter import ParameterAdapter
from hsv_rl.rl.ppo.reward import RewardModel
from hsv_rl.rl.ppo.state_encoder import StateEncoder
from hsv_rl.rl.ppo.termination import TerminationMonitor


@dataclass
class EpisodeMetrics:
    total_reward: float = 0.0
    raw_total_reward: float = 0.0
    tracking_error_mean: float = 0.0
    base_tracking_error_mean: float = 0.0
    moment_error_mean: float = 0.0
    base_moment_error_mean: float = 0.0
    control_effort_mean: float = 0.0
    base_control_effort_mean: float = 0.0
    rl_cost_mean: float = 0.0
    base_cost_mean: float = 0.0
    relative_reward_mean: float = 0.0
    relative_improvement_mean: float = 0.0
    tracking_iae: float = 0.0
    base_tracking_iae: float = 0.0
    tracking_itae: float = 0.0
    base_tracking_itae: float = 0.0
    overshoot_deg: float = 0.0
    base_overshoot_deg: float = 0.0
    success: bool = False
    diverged: bool = False
    terminated_early: bool = False
    convergence_time: float | None = None
    done_reason: str = ""
    abnormal: bool = False


class PPOControlEnv:
    def __init__(
        self,
        max_rl_steps: int = 200,
        deterministic: bool = False,
        total_training_episodes: int = 12000,
        use_baseline_comparison: bool = True,
        initial_param_mode: Literal["base", "override"] = "base",
        baseline_reward_weight: float = 1.0,
        results_dir: str | None = None,
        save_abnormal_episodes: bool = True,
        time_config: TimeConfig | None = None,
        terminate_on_success: bool = True,
    ) -> None:
        self.time_config = time_config or TimeConfig()
        self.max_rl_steps = int(max_rl_steps)
        self.total_training_episodes = max(int(total_training_episodes), 1)
        self.deterministic = deterministic
        self.use_baseline_comparison = use_baseline_comparison
        self.initial_param_mode = initial_param_mode
        self.baseline_reward_weight = baseline_reward_weight
        self.results_dir = results_dir
        self.save_abnormal_episodes = save_abnormal_episodes
        self.terminate_on_success = terminate_on_success

        self.rad = 57.2958
        self.deg2rad = 1.0 / self.rad
        self.delta_limit_deg = 30.0
        self.delta_limit_rad = np.deg2rad(self.delta_limit_deg)
        self.rl_decision_interval = max(1, int(round(self.time_config.rl_dt / self.time_config.control_dt)))
        self.stable_hold_required = 20
        self.moment_error_fail_threshold = 2.0e9
        self.abnormal_config = {
            "raw_reward_min": -1000.0,
            "tracking_error_max": 100.0,
            "relative_improvement_min": -10.0,
        }
        self.abnormal_done_reasons = {"numerical_stop", "state_limit", "allocator_failure"}

        self.parameter_adapter = ParameterAdapter()
        self.reward_model = RewardModel()
        self.state_encoder = StateEncoder()
        self.termination_monitor = TerminationMonitor()

        self.vehicle_state = create_vehicle_state()
        self.controller_state = create_controller_state()
        self.vehicle_params = create_vehicle_params()
        self.base_vehicle_state = create_vehicle_state()
        self.base_controller_state = create_controller_state()
        self.base_vehicle_params = create_vehicle_params()
        self.reference = ReferenceCommand.from_degrees()
        self.stepper = self._build_stepper(self.vehicle_params)
        self.base_stepper = self._build_stepper(self.base_vehicle_params)

        self.history: dict[str, list[float | str]] = {}
        self.reset()

    def _build_stepper(self, vehicle_params):
        allocator = ControlAllocator(
            c_ref=vehicle_params.c_chord,
            b_ref=vehicle_params.b_span,
            s_ref=vehicle_params.S,
            delta_limit_deg=self.delta_limit_deg,
        )
        return SimulationStepper(
            vehicle_params=vehicle_params,
            allocator=allocator,
            dynamics_dt=self.time_config.dynamics_dt,
            control_dt=self.time_config.control_dt,
        )

    def _deterministic_scenario(self) -> tuple[float, float, float, float, float, float]:
        return (8.0, 0.0, 4.0, 0.0, 1.0, 0.0)

    @staticmethod
    def _sample_initial_with_bounded_delta(
        target_deg: float,
        min_delta_deg: float,
        max_delta_deg: float,
        lower_bound_deg: float,
        upper_bound_deg: float,
    ) -> float:
        delta_deg = float(np.random.uniform(min_delta_deg, max_delta_deg))
        signs = np.asarray([-1.0, 1.0], dtype=np.float64)
        np.random.shuffle(signs)
        for sign in signs:
            candidate = target_deg + float(sign) * delta_deg
            if lower_bound_deg <= candidate <= upper_bound_deg:
                return float(candidate)
        return float(np.clip(target_deg + float(signs[0]) * delta_deg, lower_bound_deg, upper_bound_deg))

    def _generate_random_scenario(self, episode_index: int) -> tuple[float, float, float, float, float, float]:
        del episode_index
        alpha_ref = float(np.random.uniform(6.0, 9.0))
        beta_ref = 0.0
        mu_ref = float(np.random.uniform(5.0, 6.0))
        alpha0 = float(np.random.uniform(0.0, 3.0))
        beta0 = float(np.random.uniform(-2.0, 2.0))
        mu0 = float(np.random.uniform(0.0, 2.0))
        return alpha_ref, beta_ref, mu_ref, alpha0, beta0, mu0

    def _sample_parameter_state(self) -> dict[str, float]:
        delta = {
            "gain_delta": float(np.random.uniform(-0.05, 0.10)),
            "integral_delta": float(np.random.uniform(-0.05, 0.05)),
            "A_a_eta_delta": float(np.random.uniform(-0.004, 0.004)),
            "B_a_eta_delta": float(np.random.uniform(-0.004, 0.004)),
            "M_a_eta_delta": float(np.random.uniform(-0.004, 0.004)),
        }
        return self.parameter_adapter.compose_state(delta)

    def reset(
        self,
        episode_index: int = 0,
        scenario_override: tuple[float, float, float, float, float, float] | None = None,
        parameter_state_override: dict[str, float] | None = None,
    ) -> np.ndarray:
        self.current_episode_index = episode_index
        self.rl_step_count = 0
        self.sim_step_count = 0
        self.stable_hold_count = 0
        self.base_saturation_count = 0
        self.base_large_moment_error_count = 0
        self.base_done = False
        self.base_done_reason: str | None = None
        self.done_reason: str | None = None
        self.success_step_index: int | None = None
        self.last_action = np.zeros(len(self.parameter_adapter.param_delta_order), dtype=np.float32)
        self.abnormal_episode_saved = False

        scenario = scenario_override or (self._deterministic_scenario() if self.deterministic else self._generate_random_scenario(episode_index))
        alpha_ref_deg, beta_ref_deg, mu_ref_deg, alpha0_deg, beta0_deg, mu0_deg = scenario
        self.reference = ReferenceCommand.from_degrees(alpha_ref_deg, beta_ref_deg, mu_ref_deg)

        self.vehicle_state = create_vehicle_state(alpha_deg=alpha0_deg, beta_deg=beta0_deg, mu_deg=mu0_deg)
        self.controller_state = create_controller_state()
        self.vehicle_params = create_vehicle_params()
        self.stepper = self._build_stepper(self.vehicle_params)

        self.base_vehicle_state = create_vehicle_state(alpha_deg=alpha0_deg, beta_deg=beta0_deg, mu_deg=mu0_deg)
        self.base_controller_state = create_controller_state()
        self.base_vehicle_params = create_vehicle_params()
        self.base_stepper = self._build_stepper(self.base_vehicle_params)

        if parameter_state_override is not None:
            self.current_param_state = self.parameter_adapter.clip(parameter_state_override)
        elif self.initial_param_mode == "base":
            self.current_param_state = self.parameter_adapter.clip(DEFAULT_PARAM_SCALES)
        else:
            self.current_param_state = self._sample_parameter_state()
        self.controller_state.current_param_state = dict(self.current_param_state)
        self.base_controller_state.current_param_state = self.parameter_adapter.clip(DEFAULT_PARAM_SCALES)

        self.prev_e_Alpha = self.reference.Alpha_Ref - self.vehicle_state.Alpha
        self.prev_e_Beta = self.reference.Beta_Ref - self.vehicle_state.Beta
        self.prev_e_Mu = self.reference.Mu_Ref - self.vehicle_state.Mu
        self.prev_error_norm = self.compute_tracking_error_norm(self.vehicle_state)
        self.initial_error_norm = self.prev_error_norm
        self.reward_task_scale = max(self.initial_error_norm, self.reward_model.config.task_scale_floor)

        self.tracking_errors: list[float] = []
        self.moment_errors: list[float] = []
        self.control_efforts: list[float] = []
        self.base_tracking_errors: list[float] = []
        self.base_moment_errors: list[float] = []
        self.base_control_efforts: list[float] = []
        self.rl_costs: list[float] = []
        self.base_costs: list[float] = []
        self.relative_rewards: list[float] = []
        self.relative_improvements: list[float] = []
        self.episode_reward_total = 0.0
        self.raw_episode_reward_total = 0.0
        self.tracking_iae = 0.0
        self.base_tracking_iae = 0.0
        self.tracking_itae = 0.0
        self.base_tracking_itae = 0.0
        self.initial_error_deg = self.tracking_error_vector_deg(self.vehicle_state)
        self.base_initial_error_deg = self.tracking_error_vector_deg(self.base_vehicle_state)
        self.max_overshoot_by_axis = np.zeros(3, dtype=np.float32)
        self.base_max_overshoot_by_axis = np.zeros(3, dtype=np.float32)
        self.history = {key: [] for key in self.history_columns()}
        return self.get_state()

    @staticmethod
    def history_columns() -> list[str]:
        return [
            "time",
            "Alpha",
            "Beta",
            "Mu",
            "base_Alpha",
            "base_Beta",
            "base_Mu",
            "Alpha_Ref",
            "Beta_Ref",
            "Mu_Ref",
            "e_Alpha",
            "e_Beta",
            "e_Mu",
            "base_e_Alpha",
            "base_e_Beta",
            "base_e_Mu",
            "delta_e",
            "delta_a",
            "delta_r",
            "base_delta_e",
            "base_delta_a",
            "base_delta_r",
            "p",
            "q",
            "r",
            "Ma",
            "rho",
            "q_bar",
            "action_0",
            "action_1",
            "action_2",
            "action_3",
            "action_4",
            "gain_delta",
            "integral_delta",
            "A_a_eta_delta",
            "B_a_eta_delta",
            "M_a_eta_delta",
            "gain_scale",
            "integral_scale",
            "A_a_eta",
            "B_a_eta",
            "M_a_eta",
            "reward",
            "raw_reward",
            "relative_reward",
            "relative_improvement",
            "rl_cost",
            "base_cost",
            "done_reason",
        ]

    def get_state(self) -> np.ndarray:
        return self.state_encoder.encode(self)

    def tracking_error_vector_deg(self, vehicle_state) -> np.ndarray:
        return np.asarray(
            [
                float((self.reference.Alpha_Ref - vehicle_state.Alpha) * self.rad),
                float((self.reference.Beta_Ref - vehicle_state.Beta) * self.rad),
                float((self.reference.Mu_Ref - vehicle_state.Mu) * self.rad),
            ],
            dtype=np.float32,
        )

    def compute_tracking_error_norm(self, vehicle_state) -> float:
        e_alpha, e_beta, e_mu = self.tracking_error_vector_deg(vehicle_state)
        return float(math.sqrt((float(e_alpha) / 8.0) ** 2 + (float(e_beta) / 3.0) ** 2 + (float(e_mu) / 6.0) ** 2))

    def tracking_error_sum_deg(self, vehicle_state) -> float:
        return float(np.sum(np.abs(self.tracking_error_vector_deg(vehicle_state))))

    @staticmethod
    def moment_error_vector(controller_state) -> np.ndarray:
        err = getattr(controller_state, "Err", None)
        if err is not None:
            err = np.asarray(err, dtype=np.float32)
            if err.shape == (3, 2):
                return err[:, 1] - err[:, 0]
        return np.zeros(3, dtype=np.float32)

    @staticmethod
    def control_effort(controller_state) -> float:
        deltas = getattr(controller_state, "current_deltas_rad", None)
        if deltas is None:
            return 0.0
        return float(np.sum(np.abs(deltas)))

    def inside_success_band(self, vehicle_state) -> bool:
        e_alpha, e_beta, e_mu = np.abs(self.tracking_error_vector_deg(vehicle_state))
        return bool(e_alpha < 1.0 and e_beta < 0.5 and e_mu < 1.0)

    def is_saturated(self, controller_state) -> bool:
        deltas = getattr(controller_state, "current_deltas_rad", None)
        if deltas is None:
            return False
        return bool(np.any(np.abs(deltas) > 0.95 * self.delta_limit_rad))

    def _update_baseline_stop_counters(self) -> None:
        if not self.use_baseline_comparison or self.base_done:
            return
        self.base_saturation_count = self.base_saturation_count + 1 if self.is_saturated(self.base_controller_state) else 0
        base_moment_error = self.moment_error_vector(self.base_controller_state)
        if float(np.mean(np.abs(base_moment_error))) >= self.moment_error_fail_threshold:
            self.base_large_moment_error_count += 1
        else:
            self.base_large_moment_error_count = 0
        self.base_done_reason = self.termination_monitor.baseline_stop_reason(
            self.base_done_reason,
            self.base_saturation_count,
            self.base_large_moment_error_count,
        )
        self.base_done = self.base_done_reason is not None

    def _record_history(self, reward: float, raw_reward: float, relative_reward: float, relative_improvement: float, rl_cost: float, base_cost: float) -> None:
        e = self.tracking_error_vector_deg(self.vehicle_state)
        be = self.tracking_error_vector_deg(self.base_vehicle_state)
        rho = float(getattr(self.vehicle_state, "rho", 0.0))
        velocity = float(getattr(self.vehicle_state, "V", 0.0))
        row = {
            "time": self.vehicle_state.Time,
            "Alpha": self.vehicle_state.Alpha * self.rad,
            "Beta": self.vehicle_state.Beta * self.rad,
            "Mu": self.vehicle_state.Mu * self.rad,
            "base_Alpha": self.base_vehicle_state.Alpha * self.rad,
            "base_Beta": self.base_vehicle_state.Beta * self.rad,
            "base_Mu": self.base_vehicle_state.Mu * self.rad,
            "Alpha_Ref": self.reference.Alpha_Ref * self.rad,
            "Beta_Ref": self.reference.Beta_Ref * self.rad,
            "Mu_Ref": self.reference.Mu_Ref * self.rad,
            "e_Alpha": e[0],
            "e_Beta": e[1],
            "e_Mu": e[2],
            "base_e_Alpha": be[0],
            "base_e_Beta": be[1],
            "base_e_Mu": be[2],
            "delta_e": getattr(self.controller_state, "delta_e_deg", 0.0),
            "delta_a": getattr(self.controller_state, "delta_a_deg", 0.0),
            "delta_r": getattr(self.controller_state, "delta_r_deg", 0.0),
            "base_delta_e": getattr(self.base_controller_state, "delta_e_deg", 0.0),
            "base_delta_a": getattr(self.base_controller_state, "delta_a_deg", 0.0),
            "base_delta_r": getattr(self.base_controller_state, "delta_r_deg", 0.0),
            "p": float(np.asarray(getattr(self.vehicle_state, "p", 0.0)).squeeze()),
            "q": float(np.asarray(getattr(self.vehicle_state, "q", 0.0)).squeeze()),
            "r": float(np.asarray(getattr(self.vehicle_state, "r", 0.0)).squeeze()),
            "Ma": float(getattr(self.vehicle_state, "Ma", 0.0)),
            "rho": rho,
            "q_bar": 0.5 * rho * velocity**2,
            "reward": reward,
            "raw_reward": raw_reward,
            "relative_reward": relative_reward,
            "relative_improvement": relative_improvement,
            "rl_cost": rl_cost,
            "base_cost": base_cost,
            "done_reason": self.done_reason or "",
        }
        for idx in range(5):
            row[f"action_{idx}"] = float(self.last_action[idx])
        for key in self.parameter_adapter.param_delta_order:
            row[key] = self.current_param_state[key]
        for key in ("gain_scale", "integral_scale", "A_a_eta", "B_a_eta", "M_a_eta"):
            row[key] = self.current_param_state[key]
        for key in self.history:
            self.history[key].append(row[key])

    def _update_integral_metrics(self, rl_cost: float, base_cost: float) -> None:
        dt = self.time_config.control_dt
        time = self.vehicle_state.Time
        self.tracking_iae += rl_cost * dt
        self.base_tracking_iae += base_cost * dt
        self.tracking_itae += rl_cost * time * dt
        self.base_tracking_itae += base_cost * time * dt
        err_abs = np.abs(self.tracking_error_vector_deg(self.vehicle_state)) - np.abs(self.initial_error_deg)
        base_err_abs = np.abs(self.tracking_error_vector_deg(self.base_vehicle_state)) - np.abs(self.base_initial_error_deg)
        self.max_overshoot_by_axis = np.maximum(self.max_overshoot_by_axis, np.maximum(err_abs, 0.0))
        self.base_max_overshoot_by_axis = np.maximum(self.base_max_overshoot_by_axis, np.maximum(base_err_abs, 0.0))

    def _is_abnormal_episode(self) -> bool:
        cfg = self.abnormal_config
        raw_reward_bad = self.raw_episode_reward_total < cfg["raw_reward_min"]
        tracking_bad = bool(self.tracking_errors and max(self.tracking_errors) > cfg["tracking_error_max"])
        relative_bad = bool(self.relative_improvements and min(self.relative_improvements) < cfg["relative_improvement_min"])
        done_bad = self.done_reason in self.abnormal_done_reasons
        return bool(raw_reward_bad or tracking_bad or relative_bad or done_bad)

    def _maybe_save_abnormal_episode(self) -> None:
        if not self.save_abnormal_episodes or self.results_dir is None or self.abnormal_episode_saved:
            return
        if not self._is_abnormal_episode():
            return
        abnormal_dir = Path(self.results_dir) / "abnormal_episodes"
        abnormal_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.history).to_csv(abnormal_dir / f"episode_{self.current_episode_index:05d}_trajectory.csv", index=False)
        self.abnormal_episode_saved = True

    def step(self, action_tuple: np.ndarray | tuple[np.ndarray, float, float]) -> tuple[np.ndarray, float, bool]:
        if isinstance(action_tuple, tuple) and len(action_tuple) == 3:
            action = np.asarray(action_tuple[0], dtype=np.float32).reshape(-1)
        else:
            action = np.asarray(action_tuple, dtype=np.float32).reshape(-1)
        if action.size < len(self.parameter_adapter.param_delta_order):
            action = np.pad(action, (0, len(self.parameter_adapter.param_delta_order) - action.size), constant_values=0.0)
        self.last_action = np.clip(action[: len(self.parameter_adapter.param_delta_order)], -1.0, 1.0).astype(np.float32)
        self.current_param_state = self.parameter_adapter.apply_action_target(self.current_param_state, self.last_action)
        self.controller_state.current_param_state = dict(self.current_param_state)
        controller_params = controller_parameters_from_state(self.current_param_state)
        base_controller_params = controller_parameters_from_state(DEFAULT_PARAM_SCALES)

        accumulated_reward = 0.0
        accumulated_raw_reward = 0.0
        done = False
        for _ in range(self.rl_decision_interval):
            result = self.stepper.control_step(self.vehicle_state, self.controller_state, self.reference, controller_params)
            self.vehicle_state = result.vehicle_state
            self.controller_state = result.controller_state
            self.done_reason = result.done_reason or self.done_reason
            done = result.done

            if self.use_baseline_comparison and not self.base_done:
                base_result = self.base_stepper.control_step(
                    self.base_vehicle_state,
                    self.base_controller_state,
                    self.reference,
                    base_controller_params,
                )
                self.base_vehicle_state = base_result.vehicle_state
                self.base_controller_state = base_result.controller_state
                if base_result.done:
                    self.base_done = True
                    self.base_done_reason = base_result.done_reason

            self._update_baseline_stop_counters()
            rl_cost = self.compute_tracking_error_norm(self.vehicle_state)
            base_cost = self.compute_tracking_error_norm(self.base_vehicle_state) if self.use_baseline_comparison else rl_cost
            raw_reward, relative_reward, relative_improvement = self.reward_model.compute_step_reward(
                rl_error_norm=rl_cost,
                base_error_norm=base_cost,
                prev_error_norm=self.prev_error_norm,
                reward_task_scale=self.reward_task_scale,
                parameter_state=self.current_param_state,
                saturated=self.is_saturated(self.controller_state),
                inside_success_band=self.inside_success_band(self.vehicle_state),
                baseline_reward_weight=self.baseline_reward_weight,
                use_baseline=self.use_baseline_comparison,
            )
            reward = self.reward_model.clip_training_reward(raw_reward)
            self.prev_error_norm = rl_cost
            accumulated_reward += reward
            accumulated_raw_reward += raw_reward
            self.episode_reward_total += reward
            self.raw_episode_reward_total += raw_reward
            self.tracking_errors.append(self.tracking_error_sum_deg(self.vehicle_state))
            self.base_tracking_errors.append(self.tracking_error_sum_deg(self.base_vehicle_state))
            self.moment_errors.append(float(np.mean(np.abs(self.moment_error_vector(self.controller_state)))))
            self.base_moment_errors.append(float(np.mean(np.abs(self.moment_error_vector(self.base_controller_state)))))
            self.control_efforts.append(self.control_effort(self.controller_state))
            self.base_control_efforts.append(self.control_effort(self.base_controller_state))
            self.rl_costs.append(rl_cost)
            self.base_costs.append(base_cost)
            self.relative_rewards.append(relative_reward)
            self.relative_improvements.append(relative_improvement)
            self._update_integral_metrics(rl_cost, base_cost)
            self._record_history(reward, raw_reward, relative_reward, relative_improvement, rl_cost, base_cost)
            self.sim_step_count += 1

            if self.inside_success_band(self.vehicle_state):
                self.stable_hold_count += 1
                if self.success_step_index is None:
                    self.success_step_index = self.sim_step_count
            else:
                self.stable_hold_count = 0
            if self.stable_hold_count >= self.stable_hold_required:
                self.done_reason = "success"
                if self.terminate_on_success:
                    done = True
            if done:
                break

        self.rl_step_count += 1
        if not done and self.rl_step_count >= self.max_rl_steps:
            done = True
            if self.done_reason != "success":
                self.done_reason = "time_limit"
        if done and self.history.get("done_reason"):
            self.history["done_reason"][-1] = self.done_reason or ""
            self._maybe_save_abnormal_episode()
        next_state = self.get_state()
        step_reward = float(accumulated_reward / max(1, self.rl_decision_interval))
        return next_state, step_reward, done

    def get_episode_metrics(self) -> EpisodeMetrics:
        success = self.success_step_index is not None or self.done_reason == "success"
        diverged = self.done_reason not in (None, "", "time_limit", "success")
        convergence_time = (
            self.success_step_index * self.time_config.control_dt if self.success_step_index is not None else None
        )
        return EpisodeMetrics(
            total_reward=float(self.episode_reward_total),
            raw_total_reward=float(self.raw_episode_reward_total),
            tracking_error_mean=float(np.mean(self.tracking_errors)) if self.tracking_errors else 0.0,
            base_tracking_error_mean=float(np.mean(self.base_tracking_errors)) if self.base_tracking_errors else 0.0,
            moment_error_mean=float(np.mean(self.moment_errors)) if self.moment_errors else 0.0,
            base_moment_error_mean=float(np.mean(self.base_moment_errors)) if self.base_moment_errors else 0.0,
            control_effort_mean=float(np.mean(self.control_efforts)) if self.control_efforts else 0.0,
            base_control_effort_mean=float(np.mean(self.base_control_efforts)) if self.base_control_efforts else 0.0,
            rl_cost_mean=float(np.mean(self.rl_costs)) if self.rl_costs else 0.0,
            base_cost_mean=float(np.mean(self.base_costs)) if self.base_costs else 0.0,
            relative_reward_mean=float(np.mean(self.relative_rewards)) if self.relative_rewards else 0.0,
            relative_improvement_mean=float(np.mean(self.relative_improvements)) if self.relative_improvements else 0.0,
            tracking_iae=float(self.tracking_iae),
            base_tracking_iae=float(self.base_tracking_iae),
            tracking_itae=float(self.tracking_itae),
            base_tracking_itae=float(self.base_tracking_itae),
            overshoot_deg=float(np.sum(self.max_overshoot_by_axis)),
            base_overshoot_deg=float(np.sum(self.base_max_overshoot_by_axis)),
            success=success,
            diverged=diverged,
            terminated_early=self.done_reason not in (None, "", "time_limit"),
            convergence_time=convergence_time,
            done_reason=self.done_reason or "",
            abnormal=self._is_abnormal_episode(),
        )

