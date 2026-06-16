from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from hsv_rl.env_gpu import BatchedSACDirectEnv
from hsv_rl.rl.sac.env import SACControlEnv, SACRewardConfig
from hsv_rl.rl.sac.trainer import SACTrainingConfig, train_sac


def test_batched_sac_fixed_scene_tracks_cpu_direct_path():
    cpu_env = SACControlEnv(max_rl_steps=5, deterministic=True, scenario_mode="fixed", save_abnormal_episodes=False)
    gpu_env = BatchedSACDirectEnv(num_envs=1, device="cpu", max_rl_steps=5, deterministic=True, scenario_mode="fixed")
    cpu_state = cpu_env.reset(episode_index=0)
    gpu_state = gpu_env.reset().squeeze(0).detach().cpu().numpy()
    np.testing.assert_allclose(gpu_state, cpu_state, atol=1e-5, rtol=1e-5)

    action = np.asarray([0.1, -0.2, 0.05], dtype=np.float32)
    for _ in range(3):
        cpu_next, cpu_reward, cpu_done, _info = cpu_env.step(action)
        step = gpu_env.step(torch.as_tensor(action, dtype=torch.float32).unsqueeze(0))
        gpu_next = step.states.squeeze(0).detach().cpu().numpy()
        gpu_reward = float(step.rewards.squeeze(0).detach().cpu().item())
        gpu_done = bool(step.dones.squeeze(0).detach().cpu().item())
        np.testing.assert_allclose(gpu_next, cpu_next, atol=6e-2, rtol=6e-2)
        assert gpu_reward == pytest.approx(cpu_reward, abs=0.6, rel=0.6)
        assert gpu_done == cpu_done
        if gpu_done:
            break


def test_sac_actuator_model_limits_cpu_and_batched_gpu_delta_rate():
    kwargs = {
        "max_rl_steps": 5,
        "deterministic": True,
        "scenario_mode": "fixed",
        "use_actuator_model": True,
        "actuator_tau": 0.08,
        "delta_rate_limit_deg_s": 120.0,
    }
    cpu_env = SACControlEnv(save_abnormal_episodes=False, **kwargs)
    gpu_env = BatchedSACDirectEnv(num_envs=1, device="cpu", **kwargs)
    cpu_env.reset(episode_index=0)
    gpu_env.reset()

    action = np.asarray([1.0, -1.0, 0.5], dtype=np.float32)
    _cpu_next, _cpu_reward, _cpu_done, cpu_info = cpu_env.step(action)
    gpu_step = gpu_env.step(torch.as_tensor(action, dtype=torch.float32).unsqueeze(0))

    cpu_deltas_deg = cpu_info["deltas_deg"]
    gpu_deltas_deg = gpu_step.infos["deltas_deg"].squeeze(0).detach().cpu().numpy()
    np.testing.assert_allclose(gpu_deltas_deg, cpu_deltas_deg, atol=1e-4, rtol=1e-4)
    assert float(np.max(np.abs(cpu_env.last_delta_rate_deg_s))) <= 120.0 + 1e-4
    assert float(gpu_env.last_delta_rate_deg_s.abs().max().detach().cpu().item()) <= 120.0 + 1e-4
    assert np.max(np.abs(cpu_deltas_deg)) <= 6.0 + 1e-4


def test_batched_sac_done_reset_mask_returns_finite_states():
    env = BatchedSACDirectEnv(num_envs=4, device="cpu", max_rl_steps=1, deterministic=True, scenario_mode="fixed")
    states = env.reset()
    assert states.shape == (4, 22)
    step = env.step(torch.zeros((4, 3), dtype=torch.float32))
    assert step.dones.all()
    assert len(env.pop_completed_metrics()) == 4
    reset_states = env.reset_done(step.dones)
    assert reset_states.shape == (4, 22)
    assert torch.isfinite(reset_states).all()


def test_batched_sac_reset_done_preserves_active_step_states():
    env = BatchedSACDirectEnv(num_envs=2, device="cpu", max_rl_steps=5, deterministic=True, scenario_mode="fixed")
    env.reset()
    step = env.step(torch.full((2, 3), 0.1, dtype=torch.float32))
    assert not step.dones.any()
    assert torch.any(step.states[:, 3:6].abs() > 0.0)

    reset_states = env.reset_done(step.dones)
    assert torch.allclose(reset_states, step.states)


def test_batched_sac_stage2_mixed_samples_up_and_down_tasks():
    env = BatchedSACDirectEnv(num_envs=512, device="cpu", max_rl_steps=2, scenario_mode="stage2_mixed", seed=7)
    states = env.reset()
    assert states.shape == (512, 22)
    assert torch.isfinite(states).all()

    alpha_delta = env.reference[:, 0] * 57.2958 - env.vehicle_state.Alpha * 57.2958
    mu_delta = env.reference[:, 2] * 57.2958 - env.vehicle_state.Mu * 57.2958
    assert torch.any(alpha_delta > 0.0)
    assert torch.any(alpha_delta < 0.0)
    assert torch.any(mu_delta > 0.0)
    assert torch.any(mu_delta < 0.0)


def test_batched_sac_stage3_piecewise_switches_and_resamples():
    env = BatchedSACDirectEnv(num_envs=4, device="cpu", max_rl_steps=4, scenario_mode="stage3_piecewise", seed=11)
    env.reset()
    first_reference = env.reference.clone()
    second_reference = env.second_reference.clone()
    assert not torch.allclose(first_reference, second_reference)

    action = torch.zeros((4, 3), dtype=torch.float32)
    first_step = env.step(action)
    assert torch.isfinite(first_step.states).all()
    assert torch.allclose(env.reference, first_reference)
    assert not env.reference_switched.any()

    second_step = env.step(action)
    assert torch.isfinite(second_step.states).all()
    assert torch.allclose(env.reference, second_reference)
    assert env.reference_switched.all()

    old_second_reference = env.second_reference.clone()
    reset_states = env.reset_done(torch.ones(4, dtype=torch.bool))
    assert reset_states.shape == (4, 22)
    assert torch.isfinite(reset_states).all()
    assert not env.reference_switched.any()
    assert not torch.allclose(env.second_reference, old_second_reference)


def test_sac_gpu_batch_short_train_save(tmp_path):
    model_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    history = train_sac(
        SACTrainingConfig(
            num_episodes=2,
            num_envs=2,
            env_backend="gpu_batch",
            device="cpu",
            max_rl_steps=2,
            hidden_dim=32,
            replay_size=1024,
            batch_size=2,
            start_steps=1,
            model_dir=str(model_dir),
            results_dir=str(results_dir),
            deterministic=True,
            scenario_mode="fixed",
            use_actuator_model=True,
            actuator_tau=0.08,
            delta_rate_limit_deg_s=120.0,
            terminate_on_success=False,
            reward_config=SACRewardConfig(hold_rate_weight=0.15),
            verbose=False,
            seed=123,
        )
    )
    assert len(history.to_frame()) == 2
    assert (model_dir / "actor.pt").exists()
    assert (model_dir / "critic1.pt").exists()
    assert (model_dir / "critic2.pt").exists()
    assert (model_dir / "temperature.pt").exists()
    assert (model_dir / "best" / "actor.pt").exists()
    assert os.path.exists(results_dir / "training_data.csv")


def test_sac_gpu_batch_warm_start_short_train_save(tmp_path):
    init_model_dir = tmp_path / "init_models"
    init_results_dir = tmp_path / "init_results"
    warm_model_dir = tmp_path / "warm_models"
    warm_results_dir = tmp_path / "warm_results"

    train_sac(
        SACTrainingConfig(
            num_episodes=1,
            num_envs=1,
            env_backend="gpu_batch",
            device="cpu",
            max_rl_steps=1,
            hidden_dim=32,
            replay_size=1024,
            batch_size=2,
            start_steps=1,
            model_dir=str(init_model_dir),
            results_dir=str(init_results_dir),
            deterministic=True,
            scenario_mode="fixed",
            verbose=False,
            seed=123,
        )
    )

    history = train_sac(
        SACTrainingConfig(
            num_episodes=1,
            num_envs=1,
            env_backend="gpu_batch",
            device="cpu",
            max_rl_steps=1,
            hidden_dim=32,
            replay_size=1024,
            batch_size=2,
            start_steps=0,
            model_dir=str(warm_model_dir),
            results_dir=str(warm_results_dir),
            init_model_dir=str(init_model_dir),
            deterministic=True,
            scenario_mode="fixed",
            verbose=False,
            seed=456,
        )
    )
    assert len(history.to_frame()) == 1
    assert (warm_model_dir / "actor.pt").exists()
    assert (warm_model_dir / "best" / "actor.pt").exists()
    assert os.path.exists(warm_results_dir / "training_data.csv")
