from __future__ import annotations

from pathlib import Path

import pandas as pd


def plot_training_history(frame: pd.DataFrame, output_dir: str | Path) -> None:
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if frame.empty or "reward" not in frame:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(frame["episode"], frame["reward"], label="reward")
    if "raw_reward" in frame:
        ax.plot(frame["episode"], frame["raw_reward"], label="raw reward", alpha=0.7)
    ax.set_xlabel("episode")
    ax.set_ylabel("reward")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "training.png", dpi=150)
    plt.close(fig)
