# HSV-RL

Self-contained HSV simulation framework with traditional SMC, PPO, and SAC workflows.

Runtime code lives under `src/hsv_rl`, with experiment entrypoints and YAML configs under `experiments`.

## Quick checks

```bash
python -m pytest
python main_CA.py --config_path experiments/configs/smc/default.yaml
python main_rl_ca.py --config_path experiments/configs/ppo/smoke.yaml
python main_sac_direct.py --config_path experiments/configs/sac/smoke.yaml
```

## Main entrypoints

- `experiments/main_smc.py`: traditional sliding-mode simulation.
- `experiments/main_ppo.py`: PPO train/evaluate/both workflow.
- `experiments/main_sac.py`: SAC train/evaluate/both workflow.
- `main_CA.py`, `main_rl_ca.py`, and `main_sac_direct.py`: root-level wrappers kept for existing command habits.

## Layout

```text
experiments/configs/
  smc/
  ppo/
  sac/
src/hsv_rl/rl/
  ppo/
  sac/
```

Default run artifacts are written to:

```text
results/ppo/<run_name>/
models/ppo/<run_name>/
evaluation/ppo/<run_name>/
results/sac/<run_name>/
models/sac/<run_name>/
evaluation/sac/<run_name>/
results/smc/<run_name>/
```

## PPO And SAC

PPO and SAC are both organized as RL policies inside the HSV control framework, so their module and artifact names use plain `ppo` and `sac`.

Key files:

- `src/hsv_rl/rl/ppo/`: PPO environment, agent, trainer, evaluator, reward, and parameter adapter.
- `src/hsv_rl/rl/sac/`: SAC environment, agent, trainer, and evaluator.
- `src/hsv_rl/plotting/reports.py`: training and evaluation SVG report generation.

Run examples:

```bash
python main_rl_ca.py --config_path experiments/configs/ppo/train.yaml
python main_rl_ca.py --config_path experiments/configs/ppo/eval.yaml
python main_sac_direct.py --config_path experiments/configs/sac/stage1.yaml
python main_sac_direct.py --config_path experiments/configs/sac/eval.yaml
```

Training writes `training_data.csv`, `training_summary.csv`, and paper-style SVGs under `figures/training/`.
Evaluation writes `evaluation_summary.csv`, `detailed_trajectory.csv`, and 30-second trajectory/report SVGs under `figures/`.
