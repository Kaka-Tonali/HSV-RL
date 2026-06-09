from __future__ import annotations

import pandas as pd

from hsv_rl.plotting import plot_evaluation_report, plot_training_report


def test_training_report_handles_short_and_missing_columns(tmp_path):
    frame = pd.DataFrame(
        {
            "episode": [0, 1],
            "reward": [-2.0, -1.0],
            "tracking_error": [3.0, 2.0],
            "success": [0.0, 1.0],
            "actor_loss": [0.1, 0.05],
        }
    )
    paths = plot_training_report(frame, tmp_path / "training", algorithm="ppo")
    assert paths
    assert all(path.suffix == ".svg" and path.stat().st_size > 0 for path in paths)


def test_evaluation_report_handles_baseline_columns(tmp_path):
    summary = pd.DataFrame(
        {
            "episode_reward": [-1.0],
            "tracking_error": [2.0],
            "base_tracking_error": [3.0],
            "success": [1.0],
        }
    )
    trajectory = pd.DataFrame(
        {
            "time": [0.0, 0.05],
            "Alpha": [2.0, 3.0],
            "base_Alpha": [2.0, 2.5],
            "Alpha_Ref": [8.0, 8.0],
            "e_Alpha": [6.0, 5.0],
            "base_e_Alpha": [6.0, 5.5],
            "delta_e": [0.0, 1.0],
            "base_delta_e": [0.0, 0.5],
            "p": [0.0, 0.01],
            "q": [0.0, 0.02],
            "r": [0.0, 0.03],
            "reward": [-0.1, -0.05],
            "rl_cost": [3.0, 2.0],
            "base_cost": [3.5, 3.0],
        }
    )
    paths = plot_evaluation_report(summary, trajectory, tmp_path / "evaluation", algorithm="ppo")
    assert paths
    assert all(path.suffix == ".svg" and path.stat().st_size > 0 for path in paths)
