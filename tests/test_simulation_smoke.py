from __future__ import annotations

import numpy as np

from hsv_rl.simulation.config import ExperimentPaths, SimulationConfig, TimeConfig
from hsv_rl.simulation.runner import SimulationRunner


def test_short_allocation_simulation_outputs_finite_values(tmp_path):
    config = SimulationConfig(
        time=TimeConfig(duration=0.01),
        paths=ExperimentPaths(results_dir=str(tmp_path), run_name="smoke"),
        verbose=False,
    )
    result = SimulationRunner(config).run()
    assert not result.trajectory.empty
    assert (result.output_dir / "trajectory.csv").exists()
    assert (result.output_dir / "summary.csv").exists()
    numeric = result.trajectory.select_dtypes(include=[np.number]).to_numpy()
    assert np.isfinite(numeric).all()
