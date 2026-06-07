import sys
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hsv_rl.simulation.config import ControlConfig, ExperimentPaths, SimulationConfig, TimeConfig, VehicleConfig
from hsv_rl.simulation.runner import SimulationRunner

try:
    import draccus
except ImportError:  # pragma: no cover - exercised only when draccus is absent
    draccus = None


@dataclass
class AllocationExperimentConfig:
    time: TimeConfig = field(default_factory=TimeConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    paths: ExperimentPaths = field(default_factory=lambda: ExperimentPaths(results_dir="results/allocation_sim", run_name="default"))
    save_figures: bool = False
    verbose: bool = True

    def to_simulation_config(self) -> SimulationConfig:
        return SimulationConfig(
            time=self.time,
            control=self.control,
            vehicle=self.vehicle,
            paths=self.paths,
            save_figures=self.save_figures,
            verbose=self.verbose,
        )


def _wrap_main(fn):
    if draccus is not None:
        return draccus.wrap()(fn)

    def wrapper(config: AllocationExperimentConfig | None = None):
        return fn(config or AllocationExperimentConfig())

    return wrapper


@_wrap_main
def main(config: AllocationExperimentConfig) -> None:
    runner = SimulationRunner(config.to_simulation_config())
    result = runner.run()
    if config.verbose:
        print(f"Trajectory CSV: {result.output_dir / 'trajectory.csv'}")
        print(f"Summary CSV: {result.output_dir / 'summary.csv'}")
        if result.figure_paths:
            print(f"Figures dir: {result.output_dir / 'figures'}")


if __name__ == "__main__":
    main()
