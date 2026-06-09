from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StateEncoderConfig:
    e_alpha_max: float = 20.0
    e_beta_max: float = 8.0
    e_mu_max: float = 15.0
    de_alpha_max: float = 10.0
    de_beta_max: float = 5.0
    de_mu_max: float = 10.0
    omega_max: float = 1.2
    s_max: float = 1.5
    moment_error_max: float = 5.0e8


class StateEncoder:
    def __init__(self, config: StateEncoderConfig | None = None) -> None:
        self.config = config or StateEncoderConfig()

    def encode(self, env) -> np.ndarray:
        e_alpha = env.reference.Alpha_Ref - env.vehicle_state.Alpha
        e_beta = env.reference.Beta_Ref - env.vehicle_state.Beta
        e_mu = env.reference.Mu_Ref - env.vehicle_state.Mu
        dt = env.time_config.rl_dt
        if env.rl_step_count == 0:
            de_alpha = de_beta = de_mu = 0.0
        else:
            de_alpha = (e_alpha - env.prev_e_Alpha) / dt
            de_beta = (e_beta - env.prev_e_Beta) / dt
            de_mu = (e_mu - env.prev_e_Mu) / dt
        env.prev_e_Alpha = e_alpha
        env.prev_e_Beta = e_beta
        env.prev_e_Mu = e_mu

        rad = env.rad
        moment_error = env.moment_error_vector(env.controller_state)
        cfg = self.config
        state_values = [
            np.clip(e_alpha * rad / cfg.e_alpha_max, -1.0, 1.0),
            np.clip(e_beta * rad / cfg.e_beta_max, -1.0, 1.0),
            np.clip(e_mu * rad / cfg.e_mu_max, -1.0, 1.0),
            np.clip(de_alpha * rad / cfg.de_alpha_max, -1.0, 1.0),
            np.clip(de_beta * rad / cfg.de_beta_max, -1.0, 1.0),
            np.clip(de_mu * rad / cfg.de_mu_max, -1.0, 1.0),
            np.clip(float(np.asarray(env.vehicle_state.p).squeeze()) / cfg.omega_max, -1.0, 1.0),
            np.clip(float(np.asarray(env.vehicle_state.q).squeeze()) / cfg.omega_max, -1.0, 1.0),
            np.clip(float(np.asarray(env.vehicle_state.r).squeeze()) / cfg.omega_max, -1.0, 1.0),
            np.clip(float(np.asarray(env.controller_state.s_Alpha).squeeze()) / cfg.s_max, -1.0, 1.0),
            np.clip(float(np.asarray(env.controller_state.s_Beta).squeeze()) / cfg.s_max, -1.0, 1.0),
            np.clip(float(np.asarray(env.controller_state.s_Mu).squeeze()) / cfg.s_max, -1.0, 1.0),
            np.clip(moment_error[0] / cfg.moment_error_max, -1.0, 1.0),
            np.clip(moment_error[1] / cfg.moment_error_max, -1.0, 1.0),
            np.clip(moment_error[2] / cfg.moment_error_max, -1.0, 1.0),
            env.parameter_adapter.normalized_delta(env.current_param_state, "gain_delta"),
            env.parameter_adapter.normalized_delta(env.current_param_state, "integral_delta"),
            env.parameter_adapter.normalized_delta(env.current_param_state, "A_a_eta_delta"),
            env.parameter_adapter.normalized_delta(env.current_param_state, "B_a_eta_delta"),
            env.parameter_adapter.normalized_delta(env.current_param_state, "M_a_eta_delta"),
        ]
        return np.nan_to_num(np.asarray(state_values, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
