# New-HSV-RL

Self-contained refactor of the HSV control-allocation simulation and PPO parameter-adaptation workflow.

The old repository root is treated as migration reference only. Runtime code in this project lives under `src/hsv_rl`, with experiment entrypoints under `experiments`.

## Quick checks

```bash
python -m pytest
python main_CA.py --config_path experiments/configs/smc_allocation.yaml
python main_rl_ca.py --config_path experiments/configs/ppo_allocation_smoke.yaml
```

## Main entrypoints

- `experiments/main_allocation_sim.py`: ordinary sliding-mode control allocation simulation.
- `experiments/main_ppo_allocation.py`: PPO train/evaluate/both workflow.
- `main_CA.py` and `main_rl_ca.py`: thin compatibility wrappers inside this project.
