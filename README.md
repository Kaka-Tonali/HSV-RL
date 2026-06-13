# HSV-RL

Hypersonic vehicle control simulation and reinforcement-learning experiments.

Repository: <https://github.com/Kaka-Tonali/HSV-RL.git>

HSV-RL provides a packaged Python codebase for three workflows:

- baseline sliding-mode control with control allocation;
- PPO-based controller-parameter adaptation;
- SAC-based end-to-end control-surface command learning.

The runtime package lives in `src/hsv_rl`. Experiment entrypoints and YAML configs live in `experiments`.

## Requirements

- Python 3.10+
- pip
- PyTorch-compatible CPU or GPU environment

Project dependencies are declared in `pyproject.toml`:

- `numpy`
- `pandas`
- `matplotlib`
- `tqdm`
- `torch`
- `draccus`

## Installation

Clone the repository:

```bash
git clone https://github.com/Kaka-Tonali/HSV-RL.git
cd HSV-RL
```

Create the recommended Conda environment:

```bash
conda create -n hsv_rl python=3.10 -y
conda activate hsv_rl
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

You can reuse the environment later with:

```bash
conda activate hsv_rl
```

If you only want to run the root-level entry scripts, editable installation is optional because the scripts add `src/` to `PYTHONPATH`.

## Quick Start

Run the test suite:

```bash
python -m pytest
```

Run a short SMC simulation:

```bash
python main_CA.py --config_path experiments/configs/smc/smoke.yaml
```

Run a short PPO training smoke test:

```bash
python main_rl_ca.py --config_path experiments/configs/ppo/smoke.yaml
```

Run a short SAC train-and-evaluate smoke test:

```bash
python main_sac_direct.py --config_path experiments/configs/sac/smoke.yaml
```

## Repository Layout

```text
HSV-RL/
  experiments/
    configs/
      smc/          SMC simulation configs
      ppo/          PPO train/evaluate configs
      sac/          SAC train/evaluate configs
    main_smc.py     SMC experiment entrypoint
    main_ppo.py     PPO experiment entrypoint
    main_sac.py     SAC experiment entrypoint
  src/hsv_rl/
    core/           state, command, units, and vehicle parameters
    physics/        atmosphere, aerodynamics, dynamics, integrators
    control/        sliding-mode control and control allocation
    simulation/     simulation runner, stepper, recorder, metrics
    rl/
      ppo/          PPO environment, agent, trainer, evaluator
      sac/          SAC environment, agent, trainer, evaluator
    plotting/       report and figure generation
  tests/            smoke and architecture tests
  main_CA.py        root wrapper for SMC
  main_rl_ca.py     root wrapper for PPO
  main_sac_direct.py  root wrapper for SAC
```

## Running Experiments

### SMC Simulation

Use the baseline sliding-mode controller with control allocation:

```bash
python main_CA.py --config_path experiments/configs/smc/default.yaml
```

Useful configs:

- `experiments/configs/smc/smoke.yaml`: short sanity check.
- `experiments/configs/smc/default.yaml`: 30-second baseline run with figure output enabled.

Default outputs:

```text
results/smc/<run_name>/
  trajectory.csv
  summary.csv
  figures/
```

### PPO

Train PPO:

```bash
python main_rl_ca.py --config_path experiments/configs/ppo/train.yaml
```

Evaluate a trained PPO model:

```bash
python main_rl_ca.py --config_path experiments/configs/ppo/eval.yaml
```

Train and then evaluate:

```bash
python main_rl_ca.py --config_path experiments/configs/ppo/both.yaml
```

Useful configs:

- `experiments/configs/ppo/smoke.yaml`: two-episode training sanity check.
- `experiments/configs/ppo/train.yaml`: full training config.
- `experiments/configs/ppo/eval.yaml`: evaluation config.
- `experiments/configs/ppo/both.yaml`: train followed by evaluation.

Default outputs:

```text
results/ppo/<run_name>/
  training_data.csv
  training_summary.csv
  figures/training/
  abnormal_episodes/

models/ppo/<run_name>/
  actor.pt
  critic.pt
  best_actor.pt
  best_critic.pt

evaluation/ppo/<run_name>/
  evaluation_summary.csv
  detailed_trajectory.csv
  figures/
```

### SAC

Train SAC:

```bash
python main_sac_direct.py --config_path experiments/configs/sac/stage1.yaml
```

Evaluate a trained SAC model:

```bash
python main_sac_direct.py --config_path experiments/configs/sac/eval.yaml
```

Run train and evaluation in one command:

```bash
python main_sac_direct.py --config_path experiments/configs/sac/both.yaml
```

Useful configs:

- `experiments/configs/sac/smoke.yaml`: short train-and-evaluate sanity check.
- `experiments/configs/sac/stage1.yaml`: fixed target with randomized initial attitude.
- `experiments/configs/sac/stage2.yaml`: randomized target and randomized initial attitude.
- `experiments/configs/sac/eval.yaml`: evaluation config.
- `experiments/configs/sac/both.yaml`: train followed by evaluation.

Default outputs:

```text
results/sac/<run_name>/
  training_data.csv
  training_summary.csv
  figures/training/
  abnormal_episodes/

models/sac/<run_name>/
  actor.pt
  critic1.pt
  critic2.pt
  target_critic1.pt
  target_critic2.pt
  temperature.pt

evaluation/sac/<run_name>/
  evaluation_summary.csv
  detailed_trajectory.csv
  figures/
```

## Configuration

All experiment settings are YAML files under `experiments/configs`.

Common fields:

```yaml
mode: train        # train, evaluate, or both for PPO/SAC
paths:
  run_name: smoke  # controls output directory names
training:
  num_episodes: 2
  max_rl_steps: 2
evaluation:
  num_episodes: 1
  max_rl_steps: 2
seed: 1
```

For SMC runs, the most common fields are:

```yaml
time:
  duration: 30.0
control:
  alpha_ref_deg: 8.0
  beta_ref_deg: 0.0
  mu_ref_deg: 4.0
paths:
  results_dir: results/smc
  run_name: default
save_figures: true
```

Change `paths.run_name` when you want to keep results from a new experiment:

```yaml
paths:
  run_name: my_experiment
```

That creates outputs such as `results/ppo/my_experiment`, `models/ppo/my_experiment`, or `evaluation/ppo/my_experiment`.

## Testing

Run all tests:

```bash
python -m pytest
```

The tests cover package imports, experiment entrypoints, SMC smoke simulation, PPO and SAC smoke runs, and plotting report generation.

## Troubleshooting

If Python cannot import `hsv_rl`, run commands from the repository root or install the project:

```bash
python -m pip install -e ".[dev]"
```

If PPO or SAC evaluation cannot find a model, check that `paths.run_name` in the evaluation config matches the run name used during training.

If a full training run takes too long, start with the smoke configs first:

```bash
python main_rl_ca.py --config_path experiments/configs/ppo/smoke.yaml
python main_sac_direct.py --config_path experiments/configs/sac/smoke.yaml
```

## License

This project is licensed under the MIT License. See `LICENSE` for details.
