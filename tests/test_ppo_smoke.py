from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

from hsv_rl.rl.ppo.evaluator import PPOEvaluationConfig, evaluate_ppo
from hsv_rl.rl.ppo.trainer import PPOTrainingConfig, train_ppo


def test_ppo_short_train_save_load_evaluate(tmp_path):
    model_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    eval_dir = tmp_path / "eval"
    train_ppo(
        PPOTrainingConfig(
            num_episodes=2,
            max_rl_steps=2,
            rollout_steps=4,
            batch_size=2,
            hidden_dim=32,
            model_dir=str(model_dir),
            results_dir=str(results_dir),
            verbose=False,
            seed=123,
        )
    )
    assert (model_dir / "actor.pt").exists()
    assert (model_dir / "critic.pt").exists()
    assert (results_dir / "training_data.csv").exists()
    training_figures = list((results_dir / "figures" / "training").glob("*.svg"))
    assert training_figures
    assert all(path.stat().st_size > 0 for path in training_figures)
    metrics = evaluate_ppo(
        PPOEvaluationConfig(
            model_dir=str(model_dir),
            num_episodes=1,
            max_rl_steps=2,
            duration_s=None,
            hidden_dim=32,
            results_dir=str(eval_dir),
        )
    )
    assert metrics is not None
    assert os.path.exists(metrics["summary_csv"])
    evaluation_figures = list((eval_dir / "figures").glob("*.svg"))
    assert evaluation_figures
    assert all(path.stat().st_size > 0 for path in evaluation_figures)
