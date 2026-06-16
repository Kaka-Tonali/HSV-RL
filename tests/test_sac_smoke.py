from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

from hsv_rl.rl.sac.evaluator import SACEvaluationConfig, evaluate_sac
from hsv_rl.rl.sac.env import SACRewardConfig
from hsv_rl.rl.sac.trainer import SACTrainingConfig, train_sac


def test_sac_short_train_save_load_evaluate(tmp_path):
    model_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    eval_dir = tmp_path / "eval"
    train_sac(
        SACTrainingConfig(
            num_episodes=2,
            max_rl_steps=2,
            hidden_dim=32,
            replay_size=1024,
            batch_size=2,
            start_steps=1,
            model_dir=str(model_dir),
            results_dir=str(results_dir),
            deterministic=True,
            scenario_mode="fixed",
            env_backend="cpu_single",
            use_actuator_model=True,
            actuator_tau=0.08,
            delta_rate_limit_deg_s=120.0,
            terminate_on_success=False,
            reward_config=SACRewardConfig(hold_rate_weight=0.15),
            verbose=False,
            seed=123,
        )
    )
    assert (model_dir / "actor.pt").exists()
    assert (model_dir / "critic1.pt").exists()
    assert (model_dir / "critic2.pt").exists()
    assert (model_dir / "temperature.pt").exists()
    assert (results_dir / "training_data.csv").exists()
    training_figures = list((results_dir / "figures" / "training").glob("*.svg"))
    assert training_figures
    assert all(path.stat().st_size > 0 for path in training_figures)
    metrics = evaluate_sac(
        SACEvaluationConfig(
            model_dir=str(model_dir),
            num_episodes=1,
            max_rl_steps=2,
            duration_s=None,
            hidden_dim=32,
            results_dir=str(eval_dir),
            scenario_mode="fixed",
            use_actuator_model=True,
            actuator_tau=0.08,
            delta_rate_limit_deg_s=120.0,
            reward_config=SACRewardConfig(hold_rate_weight=0.15),
        )
    )
    assert metrics is not None
    assert os.path.exists(metrics["summary_csv"])
    evaluation_figures = list((eval_dir / "figures").glob("*.svg"))
    assert evaluation_figures
    assert all(path.stat().st_size > 0 for path in evaluation_figures)
