# HSV-RL

高超声速飞行器控制仿真与强化学习实验项目。

仓库地址：<https://github.com/Kaka-Tonali/HSV-RL.git>

HSV-RL 是一个可复用的 Python 项目，主要支持四类实验：

- 基准滑模控制 SMC 与控制分配仿真；
- PPO 控制器参数自适应；
- 基于 SMC 指令的 TD3 残差控制学习；
- SAC 端到端舵面指令学习。

核心运行时代码位于 `src/hsv_rl`，实验入口和 YAML 配置位于 `experiments`。

## 环境要求

- Python 3.12
- pip
- 可运行 PyTorch 的 CPU 或 GPU 环境

依赖已写入 `pyproject.toml`：`numpy`、`pandas`、`matplotlib`、`tqdm`、`torch`、`draccus`。

## 安装

```bash
git clone https://github.com/Kaka-Tonali/HSV-RL.git
cd HSV-RL
conda create -n hsv_rl python=3.12 -y
conda activate hsv_rl
python -m pip install --upgrade pip
python -m pip install -e .
```

如果只从仓库根目录运行统一入口 `main.py`，也可以不安装为 editable 包；这个入口会自动把 `src/` 加入 `PYTHONPATH`。

## 快速开始

运行 smoke 检查：

```bash
hsv_rl smc --config experiments/configs/smc/smoke.yaml
hsv_rl ppo --config experiments/configs/ppo/smoke.yaml
hsv_rl td3 --config experiments/configs/td3/residual_smoke_gpu.yaml
hsv_rl sac --config experiments/configs/sac/smoke.yaml
```

PPO、TD3 和 SAC 的 smoke YAML 默认都是很短的 `mode: train` 检查，用于验证训练、checkpoint 和训练报告输出链路；它们不会运行正式评估，除非显式覆盖 mode，或使用 `mode: both` / `mode: evaluate` 配置。

旧的根目录入口仍然可用：

```bash
python main.py --experiment sac --config_path experiments/configs/sac/smoke.yaml
```

## 框架结构

整体调用链：

```text
YAML/CLI 配置
  -> 实验入口
  -> runner/trainer/evaluator
  -> 环境或仿真 stepper
  -> 控制器、控制分配、飞行动力学
  -> CSV、轨迹、图像、模型 checkpoint
```

SMC 经典控制链路：

```text
experiments/main_smc.py
  -> SimulationRunner
  -> SimulationStepper.control_step()
  -> AdaptiveSMCController
  -> ControlAllocator
  -> physics.dynamics.step_dynamics()
```

强化学习控制环境共享同一个姿态跟踪任务，但 CPU 和 GPU 实现按运行需求分层：

```text
CPU 评估 / CPU 单环境训练：
  BaseHSVControlEnv
    -> DirectSurfaceControlEnv
    -> ResidualTD3ControlEnv 或 SACControlEnv

GPU batch 训练：
  BatchedTrackingEnvBase
    -> BatchedResidualTD3Env 或 BatchedSACDirectEnv
```

CPU 路径保留完整轨迹历史、SMC baseline 回放、异常 episode 导出和 evaluator 产物；GPU 路径把向量化飞行器状态、replay 存储和网络更新放在 torch 设备上，用于大批量训练。`rl/base_env` 和 `rl/torch_env` 之间需要保持场景采样、奖励项、状态编码、成功门限和终止语义一致。

TD3 使用共享姿态跟踪任务，但在 SMC 舵面指令上叠加学习到的残差；SAC 使用同一个直接舵面任务，作为完全学习到的端到端控制器，直接输出归一化升降舵、副翼、方向舵指令。当 `include_smc_delta_in_obs: true` 时，TD3 observation 是 25 维，因为会在 SAC 使用的 22 维直接舵面 tracking observation 后额外拼接预览的 SMC 舵面指令。

## 项目结构

```text
HSV-RL/
  experiments/
    configs/
      smc/          SMC 仿真配置
      ppo/          PPO 训练与评估配置
      td3/          TD3 残差训练与评估配置
      sac/          SAC 训练与评估配置
    main_smc.py     SMC 实验入口
    main_ppo.py     PPO 实验入口
    main_td3.py     TD3 残差实验入口
    main_sac.py     SAC 实验入口
  src/hsv_rl/
    core/           状态、指令、单位、飞行器参数
    physics/        NumPy/Torch 大气、气动、动力学、积分器
    control/        滑模控制器、torch SMC 后端与控制分配
    simulation/     仿真运行、步进、记录、指标
    rl/
      base_env/     共享 CPU 环境基类、直接舵面任务层、评估器基类
      ppo/          PPO 环境、智能体、训练器、评估器
      torch_env/    共用 torch batch 环境基类、配置、奖励、场景采样
      td3/          TD3 残差层、batch 环境、智能体、训练器、评估器
      sac/          SAC 动作层、batch 环境、智能体、训练器、评估器
    plotting/       图表与报告生成
  main.py           兼容旧命令的根目录入口
```

## SMC 基准仿真

运行默认滑模控制仿真：

```bash
hsv_rl smc --config experiments/configs/smc/default.yaml
```

短链路检查使用 `experiments/configs/smc/smoke.yaml`。

SMC 最常改的配置字段：

```yaml
time:
  duration: 30.0      # 仿真秒数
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

默认输出：

```text
results/smc/<run_name>/
  trajectory.csv
  summary.csv
  figures/
```

## PPO

PPO 仍用于 SMC 控制器参数调度，不直接输出舵面指令。当前通过
`parameter_action_mode` 选择三种参数控制模式：

| 模式 | 维度 | 含义 | 典型用途 |
|---|---:|---|---|
| `delta` | `action_dim: 5`, `state_dim: 20` | 输出 `gain_delta`、`integral_delta` 和三个 `eta_delta`，在基准参数附近做有界增量调整。 | 默认兼容模式，适合 smoke、CPU 单环境检查和保守对照。 |
| `direct` | `action_dim: 5`, `state_dim: 20` | 直接输出紧凑参数 `gain_scale`、`integral_scale`、`A_a_eta`、`B_a_eta`、`M_a_eta`；六个主增益仍由 base 参数和 scale 生成。 | scale 路线的直接参数实验，使用已有 `direct_stage2_gpu.yaml`。 |
| `full_direct` | `action_dim: 9`, `state_dim: 24` | 直接输出真实 SMC 参数 `A_a/B_a/M_a/A_aL/B_aL/M_aL/A_a_eta/B_a_eta/M_a_eta`。六个主增益范围为 `[0.1, 10.0]`，三个 `eta` 范围为 `[0.06, 0.10]`。 | 本轮新增的宽范围真实参数探索实验。 |

因此这里的 PPO 是控制器参数调度基线，不是 TD3/SAC 那种直接舵面控制策略。

默认 `train.yaml`、`eval.yaml`、`both.yaml` 和 `smoke.yaml` 走 `delta` 模式：

```bash
hsv_rl ppo --config experiments/configs/ppo/smoke.yaml
hsv_rl ppo --config experiments/configs/ppo/train.yaml
hsv_rl ppo --config experiments/configs/ppo/eval.yaml
hsv_rl ppo --config experiments/configs/ppo/both.yaml
```

5 维 scale 直接控制使用：

```bash
hsv_rl ppo --config experiments/configs/ppo/direct_stage2_gpu.yaml
```

9 维真实 SMC 参数直接控制使用：

```bash
hsv_rl ppo --config experiments/configs/ppo/full_direct_stage2_gpu.yaml
```

自定义 PPO YAML 时，`training` 和 `evaluation` 的参数模式、状态维度、动作维度必须一致；`full_direct` 至少需要：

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

长实验前建议先运行小规模 smoke，确认训练 checkpoint、评估和 CSV 记录链路正常。

## TD3 残差控制

TD3 残差实验也使用同一个根目录入口：

```bash
hsv_rl td3 --config experiments/configs/td3/residual_stage2.yaml
hsv_rl td3 --config experiments/configs/td3/residual_stage2_mixed.yaml
```

短 train-only GPU-batch 检查使用 `experiments/configs/td3/residual_smoke_gpu.yaml`。

TD3 动作语义：

- policy 输出归一化残差 `[delta_e, delta_a, delta_r]`。
- 环境用 `residual_limit_deg` 缩放残差，并把它叠加到当前 SMC 舵面指令上。
- `fixed_lambda` 控制残差混合系数。
- `include_smc_delta_in_obs: true` 会把预览的 SMC 指令拼接进 observation。
- 训练和评估 CSV 会额外记录 `residual_norm`、`delta_smc_norm`、`residual_to_smc_ratio` 等残差指标。

关键 TD3 配置字段：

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

TD3 的输出目录结构与 SAC 一致，分别位于 `results/td3`、`models/td3` 和 `evaluation/td3`。当 `training.eval_freq` 为正数时，训练过程中的周期性确定性 CPU 评估行会写入 `training_data.csv` 的 `deterministic_eval_*` 列，并汇总到 `training_summary.csv`。

## SAC 端到端控制

训练 stage2 SAC：

```bash
hsv_rl sac --config experiments/configs/sac/stage2.yaml
```

评估已训练模型：

```bash
hsv_rl sac --config experiments/configs/sac/stage2.yaml --mode evaluate
```

运行 mixed GPU-batch 实验：

```bash
hsv_rl sac --config experiments/configs/sac/stage2_mixed.yaml
```

常用 SAC 配置：

- `smoke.yaml`：短的 train-only GPU-batch 链路检查。
- `stage1.yaml`：固定目标，随机初始姿态。
- `stage2.yaml`：随机目标，随机初始姿态。
- `stage2_mixed.yaml`：当前 mixed 上下行 GPU batch 从零训练配置，`num_envs: 4096` 且 `init_model_dir: null`。
- 评估配置写在各训练 YAML 的 `evaluation` 段中；评估已有 checkpoint 时使用 `--mode evaluate` 覆盖运行模式。

关键 SAC 配置字段：

```yaml
mode: both                    # train、evaluate 或 both
paths:
  run_name: my_run            # 输出和 checkpoint 目录后缀
training:
  env_backend: gpu_batch      # gpu_batch 或 cpu_single
  num_envs: 4096              # gpu_batch 并行环境数量
  num_episodes: 400000        # 完成的 episode 数，不是梯度步数
  max_rl_steps: 400           # 每个 episode 的 SAC 决策步上限
  batch_size: 4096            # replay buffer minibatch 大小
  start_steps: 0              # 随机动作 warmup transition 数
  updates_per_vector_step: 32 # 每个 vector step 后做多少次优化
  eval_freq: 1000             # 每多少个完成 episode 运行一次确定性 CPU 评估
  scenario_mode: stage2_mixed # fixed、stage1、stage2、stage2_mixed
  use_actuator_model: true
  actuator_tau: 0.08
  delta_rate_limit_deg_s: 180.0
  success_delta_rate_limit_deg_s: 30.0
reward:
  hold_alpha_gate_deg: 0.3
  hold_beta_gate_deg: 0.15
  hold_mu_gate_deg: 0.3
```

SAC 动作与成功判定：

- policy 输出归一化 `[delta_e, delta_a, delta_r]`。
- 环境把动作转成舵偏，并可叠加执行机构一阶滞后与舵偏速率限制。
- dense reward 包含归一化跟踪误差、误差进展、舵面幅值、舵偏速率、hold gate 内的速率惩罚、饱和惩罚、hold 奖励和失败惩罚。
- 成功需要进入严格姿态误差带，同时满足 `success_delta_rate_limit_deg_s`，并连续保持一段时间。
- 评估使用 CPU `SACControlEnv`，会写出所有评估 episode 的汇总行；`detailed_trajectory.csv` 和图像来自最后一个被评估的 episode。

默认 SAC 输出：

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

当 `training.eval_freq` 为正数时，SAC 会在训练过程中周期性运行确定性 CPU 评估。结果写入 `training_data.csv` 的 `deterministic_eval_*` 列，并汇总到 `training_summary.csv`。这个信号不同于带探索噪声的训练 episode `success` 列，也不同于 `evaluation/sac/<run_name>/` 下的正式 evaluator 输出。

## GPU-batch 训练规模建议

TD3 和 SAC 的 `gpu_batch` 后端会把向量化环境、replay buffer、采样 batch 和网络更新放在 torch 设备上。当前官方大 batch 配置的网络更新强度约为：

```text
updates_per_vector_step * batch_size / num_envs = 32
```

调整显存占用时优先保持这个比值不变。最简单的做法是令 `batch_size = num_envs`，并保持 `updates_per_vector_step: 32`。这样每个环境 transition 对应的优化样本量基本不变，虽然更大的 batch 仍会改变梯度噪声和训练动态。

不要只为了占满显存盲目放大 `replay_size`。建议用 replay 覆盖的 vector step 数来约束：

```text
replay_window = replay_size / num_envs
```

一般保持在 300 到 1000 个 vector steps；`stage2_mixed` 更推荐先用 400 到 600。过大的 replay 会长期保留早期旧策略样本，可能让 critic 或最终 checkpoint 变差。

下面表格面向 `hidden_dim: 256`、`max_rl_steps: 400`、`env_backend: gpu_batch` 的 TD3/SAC 训练，显存估计包含 PyTorch CUDA context 和缓存分配器的常见额外开销。`num_episodes` 是完成的 episode 数，不是梯度步数；若要和当前配置严格对比，优先保持当前 episode 数，只调整并行度和 batch。

| 显存档位 | 典型消费级显卡 | `num_envs` | `batch_size` | `start_steps` | `updates_per_vector_step` | `replay_size` | 建议 `num_episodes` | 预估显存 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4 GB | RTX 3050 4G 等 | 4096 | 4096 | 8192 | 32 | 2000000 | 100000-200000 | 1.5-2.5 GiB |
| 6 GB | RTX 3060 Laptop 6G、GTX 1660 Ti 等 | 8192 | 8192 | 16384 | 32 | 4000000 | 150000-250000 | 2.5-3.8 GiB |
| 8 GB | RTX 4060 8G、RTX 3060 8G 等 | 16384 | 16384 | 32768 | 32 | 8000000 | 200000 | 4-6 GiB |
| 12 GB | RTX 4070 12G、RTX 3060 12G 等 | 24576 | 24576 | 49152 | 32 | 12000000 | 200000-300000 | 6-8.5 GiB |
| 16 GB | RTX 4070 Ti SUPER、RTX 4080 16G 等 | 32768 | 32768 | 65536 | 32 | 16000000 | 200000-400000 | 8-11 GiB |
| 24 GB | RTX 4090 24G | 49152 | 49152 | 98304 | 32 | 24000000 | 300000-400000 | 11-15 GiB |
| 32 GB | RTX 5090 32G | 65536 | 65536 | 131072 | 32 | 32000000 | 400000 | 14-18 GiB |

如果 24 GB 或 32 GB 显卡仍有明显余量，优先把 `num_envs` 和 `batch_size` 等比例加大；只有在训练已经稳定、且需要更长历史样本时，才把 `replay_size` 提到表中数值的 2 倍。超过 1000 个 vector steps 的 replay 窗口通常不建议作为默认设置。

## 扩展建议

- 新增 SMC 增益调度：优先改 `src/hsv_rl/control/config.py` 或传入 controller parameter state。
- 新增或修改直接舵面任务场景：需要同步 `src/hsv_rl/rl/base_env/direct_surface_env.py` 和 `src/hsv_rl/rl/torch_env/scenarios.py`。
- 修改直接舵面 reward 或 success：需要同步 `src/hsv_rl/rl/base_env/direct_surface_env.py`、`src/hsv_rl/rl/torch_env/reward.py` 和 TD3/SAC 的 batch 环境。
- 新增 TD3 残差语义：放在 `src/hsv_rl/rl/td3/env.py` 和 `src/hsv_rl/rl/td3/batched_env.py`。
- 新增 SAC 特有动作语义：放在 `src/hsv_rl/rl/sac/env.py` 和 `src/hsv_rl/rl/sac/batched_env.py`。
- 新增图表或报告：放在 `src/hsv_rl/plotting` 下。


## 常见问题

如果 Python 找不到 `hsv_rl`，请从仓库根目录运行命令，或先安装为 editable 包：

```bash
python -m pip install -e .
```

如果评估找不到模型，检查 `paths.run_name` 和 `paths.model_root` 是否指向训练时保存的 checkpoint 目录。

如果 GPU 训练不稳定，先降低 `training.num_envs` 和 `training.num_episodes` 做 smoke，再查看 `training_summary.csv` 里的 `success_rate_last_100`、`divergence_rate_last_100`、`saturation_rate_last_100`、`abnormal_episodes`，以及存在时的 `deterministic_eval_success_rate`。

## License

本项目使用 MIT License，并在 `LICENSE` 中补充了面向科研仿真、安全边界和第三方依赖的项目说明。
