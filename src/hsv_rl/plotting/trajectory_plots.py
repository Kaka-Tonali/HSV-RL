from __future__ import annotations

from pathlib import Path

import pandas as pd


def _available(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    return [column for column in columns if column in frame.columns]


def _plot_lines(
    frame: pd.DataFrame,
    output_dir: Path,
    filename: str,
    title: str,
    columns: list[str],
    ylabel: str,
    dashed_columns: list[str] | None = None,
    output_format: str = "svg",
) -> Path | None:
    import matplotlib.pyplot as plt

    available = _available(frame, columns)
    if not available:
        return None

    dashed = set(dashed_columns or [])
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for column in available:
        style = "--" if column in dashed else "-"
        ax.plot(frame["time"], frame[column], style, label=column)
    ax.set_title(title)
    ax.set_xlabel("time [s]")
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = output_dir / f"{Path(filename).stem}.{output_format}"
    fig.savefig(path, format=output_format, dpi=150)
    plt.close(fig)
    return path


def plot_trajectory(frame: pd.DataFrame, output_dir: str | Path, output_format: str = "svg") -> list[Path]:
    import matplotlib

    matplotlib.use("Agg", force=True)

    output_format = output_format.lower().lstrip(".")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        return []

    figure_paths = [
        _plot_lines(
            frame,
            output_dir,
            "attitude_tracking",
            "Attitude Tracking",
            ["Alpha", "Beta", "Mu", "Alpha_Ref", "Beta_Ref", "Mu_Ref"],
            "attitude [deg]",
            dashed_columns=["Alpha_Ref", "Beta_Ref", "Mu_Ref"],
            output_format=output_format,
        ),
        _plot_lines(
            frame,
            output_dir,
            "attitude_errors",
            "Attitude Tracking Errors",
            ["e_Alpha", "e_Beta", "e_Mu"],
            "error [deg]",
            output_format=output_format,
        ),
        _plot_lines(
            frame,
            output_dir,
            "angular_rates",
            "Body Angular Rates",
            ["p", "q", "r"],
            "angular rate [rad/s]",
            output_format=output_format,
        ),
        _plot_lines(
            frame,
            output_dir,
            "sliding_surfaces",
            "Sliding Surfaces",
            ["s_Alpha", "s_Beta", "s_Mu"],
            "sliding variable",
            output_format=output_format,
        ),
        _plot_lines(
            frame,
            output_dir,
            "control_surfaces",
            "Control Surface Deflections",
            ["delta_e", "delta_a", "delta_r"],
            "deflection [deg]",
            output_format=output_format,
        ),
        _plot_lines(
            frame,
            output_dir,
            "moment_errors",
            "Control Allocation Moment Errors",
            ["moment_error_x", "moment_error_y", "moment_error_z"],
            "moment error [N*m]",
            output_format=output_format,
        ),
        _plot_lines(
            frame,
            output_dir,
            "flight_condition",
            "Flight Condition",
            ["Ma", "q_bar", "rho"],
            "mixed units",
            output_format=output_format,
        ),
    ]
    return [path for path in figure_paths if path is not None]
