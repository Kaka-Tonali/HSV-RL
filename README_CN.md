# HSV-RL

高超声速飞行器控制仿真与强化学习实验项目。

仓库地址：<https://github.com/Kaka-Tonali/HSV-RL.git>

HSV-RL 是一个可复用的 Python 项目，主要支持四类实验：

- 基准滑模控制 SMC 与控制分配仿真；
- PPO 控制器参数自适应；
- SAC 端到端舵面指令学习。
- 基于 SMC 指令的 TD3 残差控制学习。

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
conda create -n hsv_rl python=3.10 -y
conda activate hsv_rl
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

如果只从仓库根目录运行统一入口 `main.py`，也可以不安装为 editable 包；这个入口会自动把 `src/` 加入 `PYTHONPATH`。

## 快速开始

运行测试：

```bash
python -m pytest
```

运行 smoke 检查：

```bash
python main.py --experiment smc --config_path experiments/configs/smc/smoke.yaml
python main.py --experiment ppo --config_path experiments/configs/ppo/smoke.yaml
python main.py --experiment sac --config_path experiments/configs/sac/smoke.yaml
python main.py --experiment td3 --config_path experiments/configs/td3/residual_smoke_gpu.yaml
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

SMC 走经典控制链路：

```text
experiments/main_smc.py
  -> SimulationRunner
  -> SimulationStepper.control_step()
  -> AdaptiveSMCController
  -> ControlAllocator
  -> physics.dynamics.step_dynamics()
```

SAC 走直接舵面控制链路：

```text
experiments/main_sac.py
  -> SACTrainer 或 SACEvaluator
  -> SACControlEnv 或 BatchedSACDirectEnv
  -> 直接输出升降舵/副翼/方向舵指令
  -> 飞行动力学
```

`SACControlEnv` 是 CPU 环境，用于 CPU 训练、评估、完整轨迹导出、异常 episode 导出和 SMC baseline 对比。`BatchedSACDirectEnv` 是 torch 向量化 GPU batch 环境，用于大规模并行采样训练。两条路径的场景采样、奖励项、状态编码、动作解释和成功判定需要保持一致。

当前 SAC observation 是 22 维，包含跟踪误差、误差导数、当前参考指令、当前姿态/角速度、飞行条件、上一时刻实际舵偏和归一化时间。

## 项目结构

```text
HSV-RL/
  experiments/
    configs/
      smc/          SMC 仿真配置
      ppo/          PPO 训练与评估配置
      sac/          SAC 训练与评估配置
      td3/          TD3 残差训练与评估配置
    main_smc.py     SMC 实验入口
    main_ppo.py     PPO 实验入口
    main_sac.py     SAC 实验入口
    main_td3.py     TD3 残差实验入口
  src/hsv_rl/
    core/           状态、指令、单位、飞行器参数
    physics/        NumPy/Torch 大气、气动、动力学、积分器
    control/        滑模控制器、torch SMC 后端与控制分配
    simulation/     仿真运行、步进、记录、指标
    rl/
      ppo/          PPO 环境、智能体、训练器、评估器
      torch_env/    共用 torch batch 环境基类、配置、奖励、场景采样
      sac/          SAC CPU/batch 环境、智能体、训练器、评估器
      td3/          TD3 CPU/batch 环境、智能体、训练器、评估器
    plotting/       图表与报告生成
  main.py           根目录统一入口，通过 --experiment 选择 smc、ppo、sac 或 td3
```

## SMC 基准仿真

运行默认滑模控制仿真：

```bash
python main.py --experiment smc --config_path experiments/configs/smc/default.yaml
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

## SAC 直接控制

训练 stage2 SAC：

```bash
python main.py --experiment sac --config_path experiments/configs/sac/stage2.yaml
```

评估已训练模型：

```bash
python main.py --experiment sac --config_path experiments/configs/sac/eval.yaml
```

运行 mixed GPU-batch 实验：

```bash
python main.py --experiment sac --config_path experiments/configs/sac/stage2_mixed_gpu_4096_from_scratch.yaml
```

常用 SAC 配置：

- `smoke.yaml`：短训练和短评估链路检查。
- `stage1.yaml`：固定目标，随机初始姿态。
- `stage2.yaml`：随机目标，随机初始姿态。
- `stage2_mixed_gpu_4096_from_scratch.yaml`：当前 mixed 上下行 GPU batch 从零训练配置，`num_envs: 4096` 且 `init_model_dir: null`。
- `eval.yaml`：CPU 评估配置。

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
- 评估使用 CPU `SACControlEnv`，会写出最终详细轨迹和多 episode 汇总。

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

## PPO

PPO 仍可用于控制器参数自适应：

```bash
python main.py --experiment ppo --config_path experiments/configs/ppo/train.yaml
python main.py --experiment ppo --config_path experiments/configs/ppo/eval.yaml
python main.py --experiment ppo --config_path experiments/configs/ppo/both.yaml
```

长实验前建议先运行 `experiments/configs/ppo/smoke.yaml`。

## TD3 残差控制

TD3 残差实验也使用同一个根目录入口：

```bash
python main.py --experiment td3 --config_path experiments/configs/td3/residual_stage2.yaml
python main.py --experiment td3 --config_path experiments/configs/td3/residual_stage2_mixed.yaml
```

短 GPU-batch 检查使用 `experiments/configs/td3/residual_smoke_gpu.yaml`。

## GPU-batch 训练规模建议

SAC 和 TD3 的 `gpu_batch` 后端会把向量化环境、replay buffer、采样 batch 和网络更新放在 torch 设备上。当前官方大 batch 配置的网络更新强度约为：

```text
updates_per_vector_step * batch_size / num_envs = 32
```

调整显存占用时优先保持这个比值不变。最简单的做法是令 `batch_size = num_envs`，并保持 `updates_per_vector_step: 32`。这样每个环境 transition 对应的优化样本量基本不变，虽然更大的 batch 仍会改变梯度噪声和训练动态。

不要只为了占满显存盲目放大 `replay_size`。建议用 replay 覆盖的 vector step 数来约束：

```text
replay_window = replay_size / num_envs
```

一般保持在 300 到 1000 个 vector steps；`stage2_mixed` 更推荐先用 400 到 600。过大的 replay 会长期保留早期旧策略样本，可能让 critic 或最终 checkpoint 变差。

下面表格面向 `hidden_dim: 256`、`max_rl_steps: 400`、`env_backend: gpu_batch` 的 SAC/TD3 训练，显存估计包含 PyTorch CUDA context 和缓存分配器的常见额外开销。`num_episodes` 是完成的 episode 数，不是梯度步数；若要和官方配置严格对比，优先保持官方 episode 数，只调整并行度和 batch。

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
- 新增 SAC curriculum：需要同时更新 `src/hsv_rl/rl/sac/env.py` 和 `src/hsv_rl/rl/torch_env/scenarios.py`。
- 修改 SAC reward 或 success：需要同步 `src/hsv_rl/rl/sac/env.py`、`src/hsv_rl/rl/sac/batched_env.py` 和 `src/hsv_rl/rl/torch_env/reward.py`。
- 新增图表或报告：放在 `src/hsv_rl/plotting` 下。


## 常见问题

如果 Python 找不到 `hsv_rl`，请从仓库根目录运行命令，或先安装为 editable 包：

```bash
python -m pip install -e ".[dev]"
```

如果评估找不到模型，检查 `paths.run_name` 和 `paths.model_root` 是否指向训练时保存的 checkpoint 目录。

如果 GPU 训练不稳定，先降低 `training.num_envs` 和 `training.num_episodes` 做 smoke，再查看 `training_summary.csv` 里的 `success_rate_last_100`、`divergence_rate_last_100`、`saturation_rate_last_100` 和 `abnormal_episodes`。

## License

本项目使用 MIT License。详见 `LICENSE`。
