# HSV-RL

Hypersonic vehicle control simulation and reinforcement-learning experiments.

Repository: <https://github.com/Kaka-Tonali/HSV-RL.git>

HSV-RL is organized as a reusable Python package for four related workflows:

- sliding-mode control (SMC) with control allocation as the classical baseline;
- PPO-based adaptation of controller parameters;
- SAC-based direct elevator/aileron/rudder command learning.
- TD3 residual learning on top of the SMC command.

The runtime package is under `src/hsv_rl`. Experiment entrypoints and YAML
configs are under `experiments`.

## Requirements

- Python 3.10+
- pip
- PyTorch-compatible CPU or GPU environment

Dependencies are declared in `pyproject.toml`: `numpy`, `pandas`,
`matplotlib`, `tqdm`, `torch`, and `draccus`.

## Installation

```bash
git clone https://github.com/Kaka-Tonali/HSV-RL.git
cd HSV-RL
conda create -n hsv_rl python=3.10 -y
conda activate hsv_rl
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If you run only the root-level `main.py` entrypoint from the repository root,
editable installation is optional because it adds `src/` to `PYTHONPATH`.

## Quick Start

Run tests:

```bash
python -m pytest
```

Run short smoke checks:

```bash
python main.py --experiment smc --config_path experiments/configs/smc/smoke.yaml
python main.py --experiment ppo --config_path experiments/configs/ppo/smoke.yaml
python main.py --experiment sac --config_path experiments/configs/sac/smoke.yaml
python main.py --experiment td3 --config_path experiments/configs/td3/residual_smoke_gpu.yaml
```

## Architecture

The framework follows the same high-level flow across experiment types:

```text
YAML/CLI config
  -> entrypoint
  -> runner/trainer/evaluator
  -> environment or simulation stepper
  -> controller, control allocation, and vehicle dynamics
  -> CSV summaries, trajectories, figures, and checkpoints
```

SMC uses the classical control path:

```text
experiments/main_smc.py
  -> SimulationRunner
  -> SimulationStepper.control_step()
  -> AdaptiveSMCController
  -> ControlAllocator
  -> physics.dynamics.step_dynamics()
```

SAC uses direct surface commands:

```text
experiments/main_sac.py
  -> SACTrainer or SACEvaluator
  -> SACControlEnv or BatchedSACDirectEnv
  -> direct elevator/aileron/rudder commands
  -> vehicle dynamics
```

`SACControlEnv` is the CPU environment used for CPU training, evaluation,
full trajectory export, abnormal-episode export, and baseline comparison.
`BatchedSACDirectEnv` is the torch-native vectorized backend used for large GPU
batch training. The two paths should keep scenario sampling, reward terms, state
encoding, action interpretation, and success semantics aligned.

Current SAC observations are 22-D. They include tracking errors, error
derivatives, reference attitude, current attitude/rates, flight condition, last
applied surface deflections, and normalized time.

## Repository Layout

```text
HSV-RL/
  experiments/
    configs/
      smc/          SMC simulation configs
      ppo/          PPO train/evaluate configs
      sac/          SAC train/evaluate configs
      td3/          TD3 residual train/evaluate configs
    main_smc.py     SMC experiment entrypoint
    main_ppo.py     PPO experiment entrypoint
    main_sac.py     SAC experiment entrypoint
    main_td3.py     TD3 residual experiment entrypoint
  src/hsv_rl/
    core/           state, command, units, and vehicle parameters
    physics/        NumPy/Torch atmosphere, aerodynamics, dynamics, integrators
    control/        sliding-mode controller, torch SMC backend, and control allocation
    simulation/     simulation runner, stepper, recorder, metrics
    rl/
      ppo/          PPO environment, agent, trainer, evaluator
      torch_env/    shared torch-native batch env base, config, reward, scenarios
      sac/          SAC CPU/batch environments, agent, trainer, evaluator
      td3/          TD3 CPU/batch environments, agent, trainer, evaluator
    plotting/       report and figure generation
  main.py           root dispatcher; pass --experiment smc, ppo, sac, or td3
```

## SMC Baseline

Run the default sliding-mode simulation:

```bash
python main.py --experiment smc --config_path experiments/configs/smc/default.yaml
```

Use `experiments/configs/smc/smoke.yaml` for a short sanity check.

SMC config fields to change most often:

```yaml
time:
  duration: 30.0      # simulated seconds
control:
  delta_limit_deg: 30.0
  alpha_ref_deg: 8.0
  beta_ref_deg: 0.0
  mu_ref_deg: 4.0
vehicle:
  velocity: 5000.0
  altitude: 45000.0
  alpha0_deg: 2.0
paths:
  run_name: default
save_figures: true
```

Default outputs:

```text
results/smc/<run_name>/
  trajectory.csv
  summary.csv
  figures/
```

## SAC Direct Control

Train a stage2 SAC policy:

```bash
python main.py --experiment sac --config_path experiments/configs/sac/stage2.yaml
```

Evaluate a trained policy:

```bash
python main.py --experiment sac --config_path experiments/configs/sac/eval.yaml
```

Run a mixed GPU-batch experiment:

```bash
python main.py --experiment sac --config_path experiments/configs/sac/stage2_mixed_gpu_4096_from_scratch.yaml
```

Useful SAC configs:

- `smoke.yaml`: short train-and-evaluate sanity check.
- `stage1.yaml`: fixed reference with randomized initial attitude.
- `stage2.yaml`: randomized reference and randomized initial attitude.
- `stage2_mixed_gpu_4096_from_scratch.yaml`: current mixed up/down GPU-batch config from scratch with `num_envs: 4096` and `init_model_dir: null`.
- `eval.yaml`: CPU evaluation config.

Important SAC config fields:

```yaml
mode: both                    # train, evaluate, or both
paths:
  run_name: my_run            # output/checkpoint directory suffix
training:
  env_backend: gpu_batch      # gpu_batch or cpu_single
  num_envs: 4096              # parallel env count for gpu_batch
  num_episodes: 400000        # completed episodes, not gradient steps
  max_rl_steps: 400           # SAC decisions per episode
  batch_size: 4096            # replay minibatch size
  start_steps: 0              # random-action warmup transitions
  updates_per_vector_step: 32 # optimizer calls after one vector step
  scenario_mode: stage2_mixed # fixed, stage1, stage2, stage2_mixed, stage3_piecewise
  use_actuator_model: true
  actuator_tau: 0.08
  delta_rate_limit_deg_s: 180.0
  success_delta_rate_limit_deg_s: 30.0
reward:
  hold_alpha_gate_deg: 0.3
  hold_beta_gate_deg: 0.15
  hold_mu_gate_deg: 0.3
```

SAC action and success semantics:

- The policy outputs normalized `[delta_e, delta_a, delta_r]`.
- The environment converts actions to surface deflections, then applies optional actuator lag and rate limiting.
- Dense reward combines normalized tracking error, progress, control effort, surface-rate effort, hold-gate rate shaping, saturation penalty, hold bonus, and failure penalty.
- Success requires the tight attitude band, `success_delta_rate_limit_deg_s`, and a continuous hold period.
- Evaluation uses CPU `SACControlEnv` and writes the final detailed trajectory plus aggregate summary rows.

Default SAC outputs:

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
  best/

evaluation/sac/<run_name>/
  evaluation_summary.csv
  detailed_trajectory.csv
  figures/
```

## PPO

PPO remains available for controller-parameter adaptation:

```bash
python main.py --experiment ppo --config_path experiments/configs/ppo/train.yaml
python main.py --experiment ppo --config_path experiments/configs/ppo/eval.yaml
python main.py --experiment ppo --config_path experiments/configs/ppo/both.yaml
```

Use `experiments/configs/ppo/smoke.yaml` before long runs.

## TD3 Residual Control

TD3 residual experiments use the same root entrypoint:

```bash
python main.py --experiment td3 --config_path experiments/configs/td3/residual_stage2.yaml
python main.py --experiment td3 --config_path experiments/configs/td3/residual_stage2_mixed.yaml
```

Use `experiments/configs/td3/residual_smoke_gpu.yaml` for a short GPU-batch sanity check.

## Extension Points

- Add new SMC gain schedules in `src/hsv_rl/control/config.py` or by passing controller parameter states.
- Add new SAC curricula by updating both `src/hsv_rl/rl/sac/env.py` and `src/hsv_rl/rl/torch_env/scenarios.py`.
- Keep CPU/GPU SAC reward and success behavior aligned between `src/hsv_rl/rl/sac/env.py`, `src/hsv_rl/rl/sac/batched_env.py`, and `src/hsv_rl/rl/torch_env/reward.py`.
- Add new plots or summaries under `src/hsv_rl/plotting`.

## Testing

Run all tests:

```bash
python -m pytest
```

Focused SAC checks:

```bash
python -m pytest tests/test_sac_smoke.py tests/test_gpu_sac_env.py
```

Syntax and whitespace checks:

```bash
python -m compileall main.py experiments src
git diff --check
```

## Troubleshooting

If Python cannot import `hsv_rl`, run commands from the repository root or
install the project:

```bash
python -m pip install -e ".[dev]"
```

If evaluation cannot find a model, check that `paths.run_name` and
`paths.model_root` point to the checkpoint directory used during training.

If GPU training is unstable, first reduce `training.num_envs` and
`training.num_episodes` for a smoke run, then inspect `training_summary.csv`
for `success_rate_last_100`, `divergence_rate_last_100`,
`saturation_rate_last_100`, and `abnormal_episodes`.

## License

This project is licensed under the MIT License. See `LICENSE` for details.
