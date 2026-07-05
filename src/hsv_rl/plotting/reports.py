from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PALETTE = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#000000",
]


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.linewidth": 0.8,
            "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
            "legend.frameon": False,
            "legend.fontsize": 8,
            "grid.color": "#D0D0D0",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.45,
            "svg.fonttype": "none",
        }
    )
    return plt


def _available(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    return [column for column in columns if column in frame.columns]


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def _x_values(frame: pd.DataFrame, preferred: str) -> pd.Series:
    if preferred in frame:
        return _numeric(frame, preferred)
    return pd.Series(np.arange(len(frame)), index=frame.index)


def _rolling(series: pd.Series) -> pd.Series:
    window = min(50, max(1, int(len(series) / 10) or 1))
    return series.rolling(window=window, min_periods=1).mean()


def _save(fig, output_dir: Path, filename: str) -> Path:
    path = output_dir / f"{filename}.svg"
    fig.tight_layout()
    fig.savefig(path, format="svg")
    return path


def _line_plot(
    frame: pd.DataFrame,
    output_dir: Path,
    filename: str,
    title: str,
    columns: list[str],
    ylabel: str,
    x_column: str = "episode",
    dashed_columns: list[str] | None = None,
    rolling_columns: list[str] | None = None,
) -> Path | None:
    plt = _setup_matplotlib()
    available = _available(frame, columns)
    if frame.empty or not available:
        return None

    dashed = set(dashed_columns or [])
    rolling = set(rolling_columns or [])
    x = _x_values(frame, x_column)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for column in available:
        values = _numeric(frame, column)
        style = "--" if column in dashed else "-"
        ax.plot(x, values, style, linewidth=1.5, label=column)
        if column in rolling and len(values) > 2:
            ax.plot(x, _rolling(values), linewidth=2.1, alpha=0.9, label=f"{column} rolling")
    ax.set_title(title)
    ax.set_xlabel("time [s]" if x_column == "time" else x_column)
    ax.set_ylabel(ylabel)
    ax.grid(True)
    ax.legend(loc="best", ncols=2 if len(available) > 3 else 1)
    path = _save(fig, output_dir, filename)
    plt.close(fig)
    return path


def _subplot_groups(
    frame: pd.DataFrame,
    output_dir: Path,
    filename: str,
    title: str,
    groups: list[tuple[str, list[str], list[str]]],
    ylabel: str,
    x_column: str = "time",
) -> Path | None:
    plt = _setup_matplotlib()
    usable = [(label, _available(frame, columns), dashed) for label, columns, dashed in groups]
    usable = [(label, columns, dashed) for label, columns, dashed in usable if columns]
    if frame.empty or not usable:
        return None

    x = _x_values(frame, x_column)
    fig, axes = plt.subplots(len(usable), 1, figsize=(7.2, 2.25 * len(usable)), sharex=True)
    if len(usable) == 1:
        axes = [axes]
    for ax, (label, columns, dashed_columns) in zip(axes, usable):
        dashed = set(dashed_columns)
        for column in columns:
            style = "--" if column in dashed else "-"
            ax.plot(x, _numeric(frame, column), style, linewidth=1.4, label=column)
        ax.set_ylabel(label if label else ylabel)
        ax.grid(True)
        ax.legend(loc="best", ncols=min(3, max(1, len(columns))))
    axes[0].set_title(title)
    axes[-1].set_xlabel("time [s]" if x_column == "time" else x_column)
    path = _save(fig, output_dir, filename)
    plt.close(fig)
    return path


def _status_plot(frame: pd.DataFrame, output_dir: Path) -> Path | None:
    columns = _available(frame, ["success", "diverged", "abnormal"])
    if frame.empty or not columns:
        return None
    status_frame = frame.copy()
    for column in columns:
        status_frame[f"{column}_rate"] = 100.0 * _rolling(_numeric(status_frame, column))
    return _line_plot(
        status_frame,
        output_dir,
        "episode_outcomes",
        "Episode Outcomes",
        [f"{column}_rate" for column in columns],
        "rolling rate [%]",
    )


def _summary_plot(summary_frame: pd.DataFrame, output_dir: Path) -> Path | None:
    plt = _setup_matplotlib()
    if summary_frame.empty:
        return None
    columns = _available(
        summary_frame,
        ["episode_reward", "tracking_error", "base_tracking_error", "rl_cost", "base_cost", "success", "diverged"],
    )
    if not columns:
        return None
    values = [float(_numeric(summary_frame, column).mean()) for column in columns]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(columns, values, color=PALETTE[: len(columns)], width=0.72)
    ax.set_title("Evaluation Summary")
    ax.set_ylabel("mean value")
    ax.grid(True, axis="y")
    ax.tick_params(axis="x", rotation=25)
    path = _save(fig, output_dir, "evaluation_summary")
    plt.close(fig)
    return path


def plot_training_report(frame: pd.DataFrame, output_dir: str | Path, algorithm: str) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        return []

    algorithm = algorithm.lower()
    paths: list[Path | None] = [
        _line_plot(
            frame,
            output_dir,
            "reward",
            "Training Reward",
            ["reward", "raw_reward"],
            "episode return",
            rolling_columns=["reward"],
        ),
        _line_plot(
            frame,
            output_dir,
            "tracking_performance",
            "Tracking Performance",
            ["tracking_error", "base_tracking_error", "tracking_iae", "base_tracking_iae"],
            "error metric",
            dashed_columns=["base_tracking_error", "base_tracking_iae"],
        ),
        _status_plot(frame, output_dir),
        _line_plot(
            frame,
            output_dir,
            "optimization",
            "Optimizer Diagnostics",
            ["actor_loss", "critic_loss", "entropy", "alpha_loss"],
            "loss / entropy",
        ),
    ]
    if algorithm == "ppo":
        paths.extend(
            [
                _line_plot(
                    frame,
                    output_dir,
                    "ppo_parameters",
                    "PPO Parameter Adaptation",
                    [
                        "final_gain_delta",
                        "final_integral_delta",
                        "final_A_a_eta_delta",
                        "final_B_a_eta_delta",
                        "final_M_a_eta_delta",
                    ],
                    "parameter delta",
                ),
                _line_plot(
                    frame,
                    output_dir,
                    "ppo_full_parameters",
                    "PPO Full SMC Parameters",
                    [
                        "final_A_a",
                        "final_B_a",
                        "final_M_a",
                        "final_A_aL",
                        "final_B_aL",
                        "final_M_aL",
                        "final_A_a_eta",
                        "final_B_a_eta",
                        "final_M_a_eta",
                    ],
                    "SMC parameter",
                ),
            ]
        )
    if algorithm == "sac":
        paths.extend(
            [
                _line_plot(
                    frame,
                    output_dir,
                    "sac_control",
                    "SAC Control Usage",
                    ["control_effort", "delta_rate", "saturation_rate"],
                    "control metric",
                ),
                _line_plot(
                    frame,
                    output_dir,
                    "sac_value_temperature",
                    "SAC Value And Temperature",
                    ["q1", "q2", "alpha"],
                    "critic / alpha",
                ),
            ]
        )
    return [path for path in paths if path is not None]


def plot_evaluation_report(
    summary_frame: pd.DataFrame,
    trajectory_frame: pd.DataFrame,
    output_dir: str | Path,
    algorithm: str,
) -> list[Path]:
    del algorithm
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path | None] = [
        _subplot_groups(
            trajectory_frame,
            output_dir,
            "attitude_tracking",
            "Attitude Tracking",
            [
                ("alpha [deg]", ["Alpha", "base_Alpha", "Alpha_Ref"], ["base_Alpha", "Alpha_Ref"]),
                ("beta [deg]", ["Beta", "base_Beta", "Beta_Ref"], ["base_Beta", "Beta_Ref"]),
                ("mu [deg]", ["Mu", "base_Mu", "Mu_Ref"], ["base_Mu", "Mu_Ref"]),
            ],
            "attitude [deg]",
        ),
        _subplot_groups(
            trajectory_frame,
            output_dir,
            "attitude_errors",
            "Attitude Error",
            [
                ("alpha [deg]", ["e_Alpha", "base_e_Alpha"], ["base_e_Alpha"]),
                ("beta [deg]", ["e_Beta", "base_e_Beta"], ["base_e_Beta"]),
                ("mu [deg]", ["e_Mu", "base_e_Mu"], ["base_e_Mu"]),
            ],
            "error [deg]",
        ),
        _line_plot(
            trajectory_frame,
            output_dir,
            "angular_rates",
            "Body Angular Rates",
            ["p", "q", "r"],
            "angular rate [rad/s]",
            x_column="time",
        ),
        _subplot_groups(
            trajectory_frame,
            output_dir,
            "control_surfaces",
            "Control Surface Deflections",
            [
                ("elevator [deg]", ["delta_e", "base_delta_e"], ["base_delta_e"]),
                ("aileron [deg]", ["delta_a", "base_delta_a"], ["base_delta_a"]),
                ("rudder [deg]", ["delta_r", "base_delta_r"], ["base_delta_r"]),
            ],
            "deflection [deg]",
        ),
        _line_plot(
            trajectory_frame,
            output_dir,
            "reward_cost",
            "Reward And Tracking Cost",
            ["reward", "raw_reward", "rl_cost", "base_cost"],
            "reward / cost",
            x_column="time",
            dashed_columns=["base_cost"],
        ),
        _line_plot(
            trajectory_frame,
            output_dir,
            "flight_condition",
            "Flight Condition",
            ["Ma", "q_bar", "rho"],
            "mixed units",
            x_column="time",
        ),
        _summary_plot(summary_frame, output_dir),
    ]
    return [path for path in paths if path is not None]
