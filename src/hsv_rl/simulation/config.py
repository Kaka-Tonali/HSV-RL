from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TimeConfig:
    dynamics_dt: float = 0.001
    control_dt: float = 0.005
    rl_dt: float = 0.05
    duration: float = 30.0


@dataclass
class ControlConfig:
    delta_limit_deg: float = 30.0
    alpha_ref_deg: float = 8.0
    beta_ref_deg: float = 0.0
    mu_ref_deg: float = 4.0


@dataclass
class VehicleConfig:
    velocity: float = 5000.0
    altitude: float = 45000.0
    alpha0_deg: float = 2.0
    beta0_deg: float = 1.0
    mu0_deg: float = 1.0


@dataclass
class ExperimentPaths:
    results_dir: str = "results/allocation_sim"
    run_name: str = "default"


@dataclass
class SimulationConfig:
    time: TimeConfig = field(default_factory=TimeConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    paths: ExperimentPaths = field(default_factory=ExperimentPaths)
    save_figures: bool = False
    verbose: bool = True
