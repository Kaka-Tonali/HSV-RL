from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class EpisodeMetrics:
    total_reward: float = 0.0
    raw_total_reward: float = 0.0
    tracking_error_mean: float = 0.0
    moment_error_mean: float = 0.0
    control_effort_mean: float = 0.0
    success: bool = False
    diverged: bool = False
    terminated_early: bool = False
    convergence_time: float | None = None
    done_reason: str = ""
    abnormal: bool = False


def compute_summary(frame: pd.DataFrame, done_reason: str = "") -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame([{"metric": "empty", "value": 1.0}])
    tracking_error = frame[["e_Alpha", "e_Beta", "e_Mu"]].abs().sum(axis=1)
    moment_error = frame[["moment_error_x", "moment_error_y", "moment_error_z"]].abs().mean(axis=1)
    control_effort = frame[["delta_e", "delta_a", "delta_r"]].abs().sum(axis=1)
    success_mask = (
        (frame["e_Alpha"].abs() < 1.0)
        & (frame["e_Beta"].abs() < 0.5)
        & (frame["e_Mu"].abs() < 1.0)
    )
    convergence_time = float(frame.loc[success_mask, "time"].iloc[0]) if success_mask.any() else math.nan
    summary = {
        "duration": float(frame["time"].iloc[-1]),
        "samples": float(len(frame)),
        "tracking_error_mean": float(tracking_error.mean()),
        "moment_error_mean": float(moment_error.mean()),
        "control_effort_mean": float(control_effort.mean()),
        "success": float(success_mask.any()),
        "convergence_time": convergence_time,
        "done_reason": done_reason,
        "finite": float(np.isfinite(frame.select_dtypes(include=[np.number]).to_numpy()).all()),
    }
    return pd.DataFrame([{"metric": key, "value": value} for key, value in summary.items()])


def abnormal_episode(metrics: EpisodeMetrics, raw_reward_min: float = -1000.0, tracking_error_max: float = 100.0) -> bool:
    return bool(
        metrics.raw_total_reward < raw_reward_min
        or metrics.tracking_error_mean > tracking_error_max
        or metrics.done_reason in {"numerical_stop", "state_limit", "allocator_failure"}
    )
