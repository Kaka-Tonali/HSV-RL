from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

from hsv_rl.rl.evaluator import PPOEvaluationConfig, evaluate_ppo_allocation
from hsv_rl.rl.trainer import PPOTrainingConfig, train_ppo_allocation


def test_ppo_short_train_save_load_evaluate(tmp_path):
    model_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    eval_dir = tmp_path / "eval"
    train_ppo_allocation(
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
    assert (model_dir / "ppo_ca_actor.pt").exists()
    assert (results_dir / "training_data.csv").exists()
    metrics = evaluate_ppo_allocation(
        PPOEvaluationConfig(
            model_dir=str(model_dir),
            num_episodes=1,
            max_rl_steps=2,
            hidden_dim=32,
            results_dir=str(eval_dir),
        )
    )
    assert metrics is not None
    assert os.path.exists(metrics["summary_csv"])
