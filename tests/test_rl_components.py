from __future__ import annotations

import numpy as np

from hsv_rl.rl.direct_env import DirectSurfaceControlEnv
from hsv_rl.rl.env import ControlAllocationEnv
from hsv_rl.rl.parameter_adapter import ParameterAdapter


def test_parameter_adapter_maps_action_to_bounded_state():
    adapter = ParameterAdapter()
    state = adapter.default_state()
    next_state = adapter.apply_action_target(state, np.ones(5, dtype=np.float32))
    assert set(adapter.param_delta_order).issubset(next_state)
    assert next_state["gain_delta"] <= adapter.config.param_delta_bounds["gain_delta"][1]
    assert next_state["integral_scale"] <= next_state["gain_scale"] + adapter.config.integral_gain_margin


def test_env_reset_and_step_keep_20_by_5_contract(tmp_path):
    env = ControlAllocationEnv(max_rl_steps=2, deterministic=True, results_dir=str(tmp_path), save_abnormal_episodes=True)
    state = env.reset(episode_index=0)
    assert state.shape == (20,)
    next_state, reward, done = env.step(np.zeros(5, dtype=np.float32))
    assert next_state.shape == (20,)
    assert isinstance(float(reward), float)
    assert isinstance(done, bool)
    assert env.last_action.shape == (5,)


def test_direct_surface_env_step_info_and_limits(tmp_path):
    env = DirectSurfaceControlEnv(max_rl_steps=2, deterministic=True, results_dir=str(tmp_path), save_abnormal_episodes=True)
    state = env.reset(episode_index=0)
    assert state.ndim == 1
    next_state, reward, done, info = env.step(np.asarray([2.0, -2.0, 0.5], dtype=np.float32))
    assert next_state.shape == state.shape
    assert isinstance(float(reward), float)
    assert isinstance(done, bool)
    required_info = {
        "deltas_deg",
        "actual_moment",
        "tracking_error_deg",
        "control_effort",
        "delta_rate",
        "done_reason",
        "saturated",
        "success",
    }
    assert required_info.issubset(info)
    assert np.max(np.abs(info["deltas_deg"])) <= env.delta_limit_deg + 1e-5
    assert np.isfinite(np.asarray(info["actual_moment"], dtype=np.float64)).all()


def test_random_scenario_limits_initial_target_attitude_delta(tmp_path):
    env = ControlAllocationEnv(max_rl_steps=1, results_dir=str(tmp_path), save_abnormal_episodes=False)

    for episode in range(200):
        alpha_ref, beta_ref, mu_ref, alpha0, beta0, mu0 = env._generate_random_scenario(episode)
        assert 6.0 <= alpha_ref < 9.0
        assert beta_ref == 0.0
        assert 5.0 <= mu_ref < 6.0
        assert 0.0 <= alpha0 < 3.0
        assert -2.0 <= beta0 < 2.0
        assert 0.0 <= mu0 < 2.0
