from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from hsv_rl.plotting import plot_training_report


def ensure_directories(*directories: str) -> None:
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def mean_stats(update_stats: list[dict[str, float]], default: Mapping[str, float]) -> dict[str, float]:
    if not update_stats:
        return dict(default)
    keys = update_stats[0].keys()
    return {key: float(np.mean([stats.get(key, 0.0) for stats in update_stats])) for key in keys}


def save_training_artifacts(
    frame: pd.DataFrame,
    results_dir: str,
    summary: Mapping[str, float],
    algorithm: str,
) -> None:
    output_dir = Path(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "training_data.csv", index=False)
    pd.DataFrame([{"metric": key, "value": value} for key, value in summary.items()]).to_csv(
        output_dir / "training_summary.csv",
        index=False,
    )
    plot_training_report(frame, output_dir / "figures" / "training", algorithm=algorithm)
