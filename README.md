# HSV-RL

Self-contained refactor of the HSV control-allocation simulation, PPO parameter-adaptation workflow, and direct end-to-end SAC surface-control workflow.

The old repository root is treated as migration reference only. Runtime code in this project lives under `src/hsv_rl`, with experiment entrypoints under `experiments`.

## Quick checks

```bash
python -m pytest
python main_CA.py --config_path experiments/configs/smc_allocation.yaml
python main_rl_ca.py --config_path experiments/configs/ppo_allocation_smoke.yaml
python main_sac_direct.py --config_path experiments/configs/sac_direct_smoke.yaml
```

## Main entrypoints

- `experiments/main_allocation_sim.py`: ordinary sliding-mode control allocation simulation.
- `experiments/main_ppo_allocation.py`: PPO train/evaluate/both workflow.
- `experiments/main_sac_direct.py`: SAC train/evaluate/both workflow for direct end-to-end surface control.
- `main_CA.py`, `main_rl_ca.py`, and `main_sac_direct.py`: thin compatibility wrappers inside this project.

## Direct SAC surface-control workflow

The direct SAC branch bypasses the sliding-mode controller and the desired-moment-to-surface allocation step. The policy observes the current vehicle/reference tracking state and outputs absolute normalized surface commands `[delta_e, delta_a, delta_r]`, which are mapped to `[-30 deg, 30 deg]`. The simulator then computes the actual moment from these surfaces and advances the same nonlinear vehicle dynamics.

Key files:

- `src/hsv_rl/rl/direct_env.py`: `DirectSurfaceControlEnv`, reward, history, and episode metrics.
- `src/hsv_rl/rl/sac_agent.py`: pure PyTorch SAC with replay buffer, squashed Gaussian actor, twin critics, target critics, and automatic entropy temperature.
- `src/hsv_rl/rl/sac_trainer.py`: off-policy training loop and CSV output.
- `src/hsv_rl/rl/sac_evaluator.py`: deterministic policy evaluation with SMC baseline comparison metrics.

Training/evaluation configs:

- `experiments/configs/sac_direct_smoke.yaml`: 2-episode smoke check.
- `experiments/configs/sac_direct_stage1.yaml`: fixed reference with randomized initial attitude.
- `experiments/configs/sac_direct_stage2.yaml`: randomized reference and randomized initial attitude.
- `experiments/configs/sac_direct_eval.yaml`: evaluation-only config.
- `experiments/configs/sac_direct_both.yaml`: train then evaluate.

Run examples:

```bash
python main_sac_direct.py --config_path experiments/configs/sac_direct_smoke.yaml
python main_sac_direct.py --config_path experiments/configs/sac_direct_stage1.yaml
python main_sac_direct.py --config_path experiments/configs/sac_direct_eval.yaml
```

The implemented curriculum modes are:

- `fixed`: fixed reference and fixed initial state, mainly for smoke tests.
- `stage1`: fixed reference `(Alpha, Beta, Mu) = (8, 0, 4) deg`, randomized initial attitude `alpha0 in [0, 2] deg`, `beta0 in [-1, 1] deg`, `mu0 in [0, 1.5] deg`.
- `stage2`: randomized reference `Alpha_ref in [6, 9] deg`, `Beta_ref = 0`, `Mu_ref in [5, 6] deg`, and randomized initial attitude `alpha0 in [0, 3] deg`, `beta0 in [-2, 2] deg`, `mu0 in [0, 2] deg`.

Recent 500-episode `stage1` run:

- Command equivalent: `SACTrainingConfig(num_episodes=500, scenario_mode="stage1", action_smoothing=0.1, seed=1)`.
- Outputs: `results/sac_direct/stage1_500/`, `models/sac_direct/stage1_500/`, and `evaluation/sac_direct/stage1_500_*`.
- Runtime: about 667 seconds, 30,035 environment steps.
- Last 100 training episodes: 100% success, 0% divergence, mean reward `-87.45`, mean tracking IAE `0.663`, baseline IAE `0.911`, saturation rate `2.02%`.
- Stage1 randomized evaluation over 20 episodes: 100% success, 0% divergence, about 28.8% IAE improvement over the SMC baseline.

The convergence trend is clear, but early exploration is still aggressive: the first 50 episodes hit `state_limit` frequently. Before expanding long `stage2` runs, consider reducing warmup random-action amplitude or increasing action smoothing.
