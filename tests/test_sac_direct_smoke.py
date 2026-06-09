from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

from hsv_rl.rl.sac_evaluator import SACEvaluationConfig, evaluate_sac_direct
from hsv_rl.rl.sac_trainer import SACTrainingConfig, train_sac_direct


def test_sac_direct_short_train_save_load_evaluate(tmp_path):
    model_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    eval_dir = tmp_path / "eval"
    train_sac_direct(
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
            verbose=False,
            seed=123,
        )
    )
    assert (model_dir / "actor.pt").exists()
    assert (model_dir / "critic1.pt").exists()
    assert (model_dir / "critic2.pt").exists()
    assert (model_dir / "temperature.pt").exists()
    assert (results_dir / "training_data.csv").exists()
    metrics = evaluate_sac_direct(
        SACEvaluationConfig(
            model_dir=str(model_dir),
            num_episodes=1,
            max_rl_steps=2,
            hidden_dim=32,
            results_dir=str(eval_dir),
            scenario_mode="fixed",
        )
    )
    assert metrics is not None
    assert os.path.exists(metrics["summary_csv"])
