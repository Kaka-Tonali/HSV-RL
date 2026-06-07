from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from hsv_rl.control.allocation import ControlAllocator
from hsv_rl.core.command import ReferenceCommand
from hsv_rl.simulation.config import SimulationConfig
from hsv_rl.simulation.metrics import compute_summary
from hsv_rl.simulation.recorder import TrajectoryRecorder, TrajectorySnapshot
from hsv_rl.simulation.scenario import create_controller_state, create_vehicle_params, create_vehicle_state
from hsv_rl.simulation.stepper import SimulationStepper
from hsv_rl.plotting.trajectory_plots import plot_trajectory


@dataclass
class SimulationResult:
    trajectory: pd.DataFrame
    summary: pd.DataFrame
    output_dir: Path
    figure_paths: list[Path]


class SimulationRunner:
    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.vehicle_params = create_vehicle_params()
        self.vehicle_state = create_vehicle_state(
            velocity=config.vehicle.velocity,
            altitude=config.vehicle.altitude,
            alpha_deg=config.vehicle.alpha0_deg,
            beta_deg=config.vehicle.beta0_deg,
            mu_deg=config.vehicle.mu0_deg,
        )
        self.controller_state = create_controller_state()
        self.reference = ReferenceCommand.from_degrees(
            config.control.alpha_ref_deg,
            config.control.beta_ref_deg,
            config.control.mu_ref_deg,
        )
        allocator = ControlAllocator(
            c_ref=self.vehicle_params.c_chord,
            b_ref=self.vehicle_params.b_span,
            s_ref=self.vehicle_params.S,
            delta_limit_deg=config.control.delta_limit_deg,
        )
        self.stepper = SimulationStepper(
            vehicle_params=self.vehicle_params,
            allocator=allocator,
            dynamics_dt=config.time.dynamics_dt,
            control_dt=config.time.control_dt,
        )
        self.recorder = TrajectoryRecorder()

    @property
    def output_dir(self) -> Path:
        return Path(self.config.paths.results_dir) / self.config.paths.run_name

    def run(self) -> SimulationResult:
        steps = max(1, int(round(self.config.time.duration / self.config.time.control_dt)))
        done_reason = ""
        for _ in range(steps):
            result = self.stepper.control_step(self.vehicle_state, self.controller_state, self.reference)
            self.vehicle_state = result.vehicle_state
            self.controller_state = result.controller_state
            done_reason = result.done_reason
            self.recorder.record(
                TrajectorySnapshot(
                    vehicle_state=self.vehicle_state,
                    controller_state=self.controller_state,
                    reference=self.reference,
                    done_reason=done_reason,
                )
            )
            if result.done:
                break

        trajectory = self.recorder.to_frame()
        summary = compute_summary(trajectory, done_reason=done_reason)
        output_dir = self.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        trajectory.to_csv(output_dir / "trajectory.csv", index=False)
        summary.to_csv(output_dir / "summary.csv", index=False)
        figure_paths = []
        if self.config.save_figures:
            figure_paths = plot_trajectory(trajectory, output_dir / "figures")
        return SimulationResult(trajectory=trajectory, summary=summary, output_dir=output_dir, figure_paths=figure_paths)
