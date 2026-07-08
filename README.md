# HSV-RL

Hypersonic vehicle control simulation and reinforcement-learning experiments.

Repository: <https://github.com/Kaka-Tonali/HSV-RL.git>

HSV-RL is organized as a reusable Python package for four related workflows:

- sliding-mode control (SMC) with control allocation as the classical baseline;
- PPO-based adaptation of controller parameters;
- TD3 residual learning on top of the SMC command;
- SAC-based direct elevator/aileron/rudder command learning.

The runtime package is under `src/hsv_rl`. Experiment entrypoints and YAML
configs are under `experiments`.

## Requirements

- Python 3.12
- pip
- PyTorch-compatible CPU or GPU environment

Dependencies are declared in `pyproject.toml`: `numpy`, `pandas`,
`matplotlib`, `tqdm`, `torch`, and `draccus`.

## Installation

```bash
git clone https://github.com/Kaka-Tonali/HSV-RL.git
cd HSV-RL
conda create -n hsv_rl python=3.12 -y
conda activate hsv_rl
python -m pip install --upgrade pip
python -m pip install -e .
```

If you run only the root-level `main.py` entrypoint from the repository root,
editable installation is optional because it adds `src/` to `PYTHONPATH`.

## Quick Start

Run short smoke checks:

```bash
hsv_rl smc --config experiments/configs/smc/smoke.yaml
hsv_rl ppo --config experiments/configs/ppo/smoke.yaml
hsv_rl td3 --config experiments/configs/td3/residual_smoke_gpu.yaml
hsv_rl sac --config experiments/configs/sac/smoke.yaml
```

The PPO/TD3/SAC smoke YAMLs are intentionally short `mode: train` checks. They
verify training, checkpoint, and training-report output paths, but they do not
run formal evaluation unless you override the mode or use a `mode: both` /
`mode: evaluate` config.

The legacy dispatcher remains available:

```bash
python main.py --experiment sac --config_path experiments/configs/sac/smoke.yaml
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

The RL control environments share the same attitude-tracking task, but the CPU
and GPU implementations are separated by runtime needs:

```text
CPU evaluation / CPU single-env training:
  BaseHSVControlEnv
    -> DirectSurfaceControlEnv
    -> ResidualTD3ControlEnv or SACControlEnv

GPU batch training:
  BatchedTrackingEnvBase
    -> BatchedResidualTD3Env or BatchedSACDirectEnv
```

The CPU path keeps full trajectory history, SMC baseline replay, abnormal
episode export, and evaluator artifacts. The GPU path keeps vectorized vehicle
state, replay storage, and policy updates on a torch device for large batch
training. Scenario sampling, reward terms, state encoding, success gates, and
termination semantics should stay aligned between `rl/base_env` and
`rl/torch_env`.

TD3 uses the shared tracking task but applies a learned residual on top of the
SMC surface command. SAC uses the same direct-surface task as a fully learned
end-to-end controller and directly outputs normalized elevator, aileron, and
rudder commands. TD3 observations are 25-D when
`include_smc_delta_in_obs: true`, because the previewed SMC command is appended
to the 22-D direct-surface tracking observation used by SAC.

## Repository Layout

```text
HSV-RL/
  experiments/
    configs/
      smc/          SMC simulation configs
      ppo/          PPO train/evaluate configs
      td3/          TD3 residual train/evaluate configs
      sac/          SAC train/evaluate configs
    main_smc.py     SMC experiment entrypoint
    main_ppo.py     PPO experiment entrypoint
    main_td3.py     TD3 residual experiment entrypoint
    main_sac.py     SAC experiment entrypoint
  src/hsv_rl/
    core/           state, command, units, and vehicle parameters
    physics/        NumPy/Torch atmosphere, aerodynamics, dynamics, integrators
    control/        sliding-mode controller, torch SMC backend, and control allocation
    simulation/     simulation runner, stepper, recorder, metrics
    rl/
      base_env/     shared CPU env base, direct-surface task, evaluator base
      ppo/          PPO environment, agent, trainer, evaluator
      torch_env/    shared torch-native batch env base, config, reward, scenarios
      td3/          TD3 residual layer, batched env, agent, trainer, evaluator
      sac/          SAC action layer, batched env, agent, trainer, evaluator
    plotting/       report and figure generation
  main.py           legacy root dispatcher
```

## SMC Baseline

Run the default sliding-mode simulation:

```bash
hsv_rl smc --config experiments/configs/smc/default.yaml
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

## PPO

PPO remains a scheduler for SMC controller parameters; it does not directly
emit surface commands. Select the parameter interface with
`parameter_action_mode`:

| Mode | Dimensions | Meaning | Typical use |
|---|---:|---|---|
| `delta` | `action_dim: 5`, `state_dim: 20` | Emits bounded `gain_delta`, `integral_delta`, and three `eta_delta` values around the baseline parameters. | Default compatibility mode for smoke runs, CPU single-env checks, and conservative comparisons. |
| `direct` | `action_dim: 5`, `state_dim: 20` | Emits compact parameters `gain_scale`, `integral_scale`, `A_a_eta`, `B_a_eta`, and `M_a_eta`; the six main gains are still generated from base parameters and scales. | Direct scale-parameter experiment using `direct_stage2_gpu.yaml`. |
| `full_direct` | `action_dim: 9`, `state_dim: 24` | Emits the concrete SMC parameters `A_a/B_a/M_a/A_aL/B_aL/M_aL/A_a_eta/B_a_eta/M_a_eta`. The six main gains use `[0.1, 10.0]`; the three `eta` values use `[0.06, 0.10]`. | Wide-range true-parameter exploration added for the full direct PPO experiment. |

So PPO is a controller-parameter scheduling baseline, not a TD3/SAC-style
direct surface-command policy.

The default `train.yaml`, `eval.yaml`, `both.yaml`, and `smoke.yaml` configs use
`delta` mode:

```bash
hsv_rl ppo --config experiments/configs/ppo/smoke.yaml
hsv_rl ppo --config experiments/configs/ppo/train.yaml
hsv_rl ppo --config experiments/configs/ppo/eval.yaml
hsv_rl ppo --config experiments/configs/ppo/both.yaml
```

Use the 5-D direct scale interface with:

```bash
hsv_rl ppo --config experiments/configs/ppo/direct_stage2_gpu.yaml
```

Use the 9-D concrete SMC parameter interface with:

```bash
hsv_rl ppo --config experiments/configs/ppo/full_direct_stage2_gpu.yaml
```

When writing a custom PPO YAML, keep the training and evaluation parameter mode,
state dimension, and action dimension aligned. `full_direct` needs at least:

```yaml
training:
  parameter_action_mode: full_direct
  action_dim: 9
  state_dim: 24
evaluation:
  parameter_action_mode: full_direct
  action_dim: 9
  state_dim: 24
```

Before long runs, use a small smoke run to check training checkpoints,
evaluation, and CSV logging.

## TD3 Residual Control

TD3 residual experiments use the same root entrypoint:

```bash
hsv_rl td3 --config experiments/configs/td3/residual_stage2.yaml
hsv_rl td3 --config experiments/configs/td3/residual_stage2_mixed.yaml
```

Use `experiments/configs/td3/residual_smoke_gpu.yaml` for a short train-only
GPU-batch sanity check.

TD3 action semantics:

- The policy outputs a normalized residual `[delta_e, delta_a, delta_r]`.
- The environment scales it by `residual_limit_deg` and adds it to the current SMC surface command.
- `fixed_lambda` controls the residual blending coefficient.
- `include_smc_delta_in_obs: true` appends the previewed SMC command to the observation.
- Training and evaluation CSVs include residual metrics such as `residual_norm`, `delta_smc_norm`, and `residual_to_smc_ratio`.

Important TD3 config fields:

```yaml
mode: both
paths:
  run_name: residual_td3_stage2_mixed
training:
  env_backend: gpu_batch
  num_envs: 4096
  batch_size: 4096
  updates_per_vector_step: 32
  scenario_mode: stage2_mixed
  residual_limit_deg: [20.0, 20.0, 20.0]
  fixed_lambda: 1.0
  include_smc_delta_in_obs: true
  use_actuator_model: true
  delta_rate_limit_deg_s: 180.0
  success_delta_rate_limit_deg_s: 30.0
  eval_freq: 1000
```

TD3 uses the same output layout as SAC, under `results/td3`, `models/td3`, and
`evaluation/td3`. When `training.eval_freq` is positive, periodic deterministic
CPU evaluation rows are written into `training_data.csv` under
`deterministic_eval_*` columns and summarized in `training_summary.csv`.

## SAC Direct Control

Train a stage2 SAC policy:

```bash
hsv_rl sac --config experiments/configs/sac/stage2.yaml
```

Evaluate a trained policy:

```bash
hsv_rl sac --config experiments/configs/sac/stage2.yaml --mode evaluate
```

Run a mixed GPU-batch experiment:

```bash
hsv_rl sac --config experiments/configs/sac/stage2_mixed.yaml
```

Useful SAC configs:

- `smoke.yaml`: short train-only GPU-batch sanity check.
- `stage1.yaml`: fixed reference with randomized initial attitude.
- `stage2.yaml`: randomized reference and randomized initial attitude.
- `stage2_mixed.yaml`: current mixed up/down GPU-batch config from scratch with `num_envs: 4096` and `init_model_dir: null`.
- Evaluation settings live in each training YAML's `evaluation` section; use `--mode evaluate` to evaluate an existing checkpoint.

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
  eval_freq: 1000             # deterministic CPU eval interval in completed episodes
  scenario_mode: stage2_mixed # fixed, stage1, stage2, stage2_mixed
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
- Evaluation uses CPU `SACControlEnv`, writes aggregate rows for all evaluation episodes, and writes `detailed_trajectory.csv` and figures from the final evaluated episode.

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

When `training.eval_freq` is positive, SAC also runs a periodic deterministic
CPU evaluation during training. Those values are stored in `training_data.csv`
under the `deterministic_eval_*` columns and summarized in
`training_summary.csv`. This signal is different from the stochastic training
episode `success` column and from the formal evaluator output under
`evaluation/sac/<run_name>/`.

## GPU-batch Sizing Guide

The TD3 and SAC `gpu_batch` backends keep the vectorized environment, replay
buffer, sampled minibatches, and network updates on the torch device. The
current official large-batch configs use approximately this update intensity:

```text
updates_per_vector_step * batch_size / num_envs = 32
```

When increasing VRAM use, keep this ratio fixed first. The simplest rule is
`batch_size = num_envs` with `updates_per_vector_step: 32`. This preserves the
optimizer-sample budget per environment transition, although larger batches
still change gradient noise and training dynamics.

Do not use `replay_size` only as a VRAM filler. Size replay by the number of
vector steps it covers:

```text
replay_window = replay_size / num_envs
```

A practical range is 300 to 1000 vector steps. For `stage2_mixed`, start around
400 to 600. Very large replay buffers keep early off-policy samples alive for a
long time and may hurt critic quality or final checkpoints.

The table below targets TD3/SAC `gpu_batch` training with `hidden_dim: 256` and
`max_rl_steps: 400`. The VRAM estimates include typical PyTorch CUDA context
and caching overhead. `num_episodes` means completed episodes, not gradient
steps. For strict comparisons against the official configs, keep the official
episode count and only adjust parallelism and batch size.

| VRAM tier | Typical consumer GPUs | `num_envs` | `batch_size` | `start_steps` | `updates_per_vector_step` | `replay_size` | Suggested `num_episodes` | Estimated VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4 GB | RTX 3050 4G, similar cards | 4096 | 4096 | 8192 | 32 | 2000000 | 100000-200000 | 1.5-2.5 GiB |
| 6 GB | RTX 3060 Laptop 6G, GTX 1660 Ti | 8192 | 8192 | 16384 | 32 | 4000000 | 150000-250000 | 2.5-3.8 GiB |
| 8 GB | RTX 4060 8G, RTX 3060 8G | 16384 | 16384 | 32768 | 32 | 8000000 | 200000 | 4-6 GiB |
| 12 GB | RTX 4070 12G, RTX 3060 12G | 24576 | 24576 | 49152 | 32 | 12000000 | 200000-300000 | 6-8.5 GiB |
| 16 GB | RTX 4070 Ti SUPER, RTX 4080 16G | 32768 | 32768 | 65536 | 32 | 16000000 | 200000-400000 | 8-11 GiB |
| 24 GB | RTX 4090 24G | 49152 | 49152 | 98304 | 32 | 24000000 | 300000-400000 | 11-15 GiB |
| 32 GB | RTX 5090 32G | 65536 | 65536 | 131072 | 32 | 32000000 | 400000 | 14-18 GiB |

If a 24 GB or 32 GB GPU still has clear headroom, first scale `num_envs` and
`batch_size` together. Increase `replay_size` up to 2x the table value only
after training is stable and longer history is useful. A replay window above
1000 vector steps is usually not a good default.

## Extension Points

- Add new SMC gain schedules in `src/hsv_rl/control/config.py` or by passing controller parameter states.
- Add or change direct-surface scenarios in both `src/hsv_rl/rl/base_env/direct_surface_env.py` and `src/hsv_rl/rl/torch_env/scenarios.py`.
- Keep CPU/GPU direct-surface reward and success behavior aligned between `src/hsv_rl/rl/base_env/direct_surface_env.py`, `src/hsv_rl/rl/torch_env/reward.py`, and the TD3/SAC batched envs.
- Add TD3 residual semantics in `src/hsv_rl/rl/td3/env.py` and `src/hsv_rl/rl/td3/batched_env.py`.
- Add SAC-specific action semantics in `src/hsv_rl/rl/sac/env.py` and `src/hsv_rl/rl/sac/batched_env.py`.
- Add new plots or summaries under `src/hsv_rl/plotting`.


## Troubleshooting

If Python cannot import `hsv_rl`, run commands from the repository root or
install the project:

```bash
python -m pip install -e .
```

If evaluation cannot find a model, check that `paths.run_name` and
`paths.model_root` point to the checkpoint directory used during training.

If GPU training is unstable, first reduce `training.num_envs` and
`training.num_episodes` for a smoke run, then inspect `training_summary.csv`
for `success_rate_last_100`, `divergence_rate_last_100`,
`saturation_rate_last_100`, `abnormal_episodes`, and, when available,
`deterministic_eval_success_rate`.

## License

This project is released under the MIT License with project-specific research, simulation, and safety notices. See `LICENSE` for details.
