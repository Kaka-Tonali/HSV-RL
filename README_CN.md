# HSV-RL 中文使用说明

`HSV-RL` 是一个自包含的高超声速飞行器控制分配仿真框架。当前版本主要包含两条流程：

- 普通滑模控制器 + 控制分配仿真。
- PPO 非端到端强化学习：PPO 调整滑模控制器参数，再由控制分配器输出舵偏。

旧仓库根目录中的 `HSV/`、`PPO_SMC_CA/` 等代码只作为迁移参考；新框架运行时代码位于 `HSV-RL/src/hsv_rl/`。

## 1. 进入项目目录

所有命令建议在 `HSV-RL` 目录下执行：

```shell
cd E:\Simulation\HSV_RL\HSV-RL
```

如果你使用已有的 conda 环境，例如 `RL_env`：

```shell
conda activate RL_env
```

也可以直接用：

```shell
conda run -n RL_env python main_CA.py --config_path experiments/configs/smc_allocation.yaml
```

## 2. 依赖说明

核心依赖包括：

- `numpy`
- `pandas`
- `matplotlib`
- `torch`
- `tqdm`
- `draccus`
- `pytest`，仅测试需要

项目已提供 `pyproject.toml`。如果需要安装为可编辑包：

```shell
pip install -e .
```

如果只从项目目录运行 `main_CA.py` 或 `main_rl_ca.py`，入口脚本会自动把 `src/` 加入 Python 路径，通常不需要先安装包。

## 3. 目录结构

```text
HSV-RL/
  src/hsv_rl/
    core/          状态、参数、指令、单位
    physics/       大气、气动、动力学
    control/       滑模控制器、控制分配器、默认控制参数
    simulation/    普通仿真 stepper、runner、recorder、metrics
    rl/            PPO 环境、参数适配、状态编码、奖励、训练、评估
    plotting/      绘图工具

  experiments/
    configs/       YAML 配置文件
    main_allocation_sim.py
    main_ppo_allocation.py

  main_CA.py       普通滑模控制分配仿真的薄入口
  main_rl_ca.py    PPO 训练/评估的薄入口
```

## 4. 运行普通滑模控制分配仿真

普通仿真入口是：

```shell
python main_CA.py --config_path experiments/configs/smc_allocation.yaml
```

这个命令会运行：

```text
experiments/main_allocation_sim.py
```

默认配置文件是：

```text
experiments/configs/smc_allocation.yaml
```

其中关键字段如下：

```yaml
time:
  dynamics_dt: 0.001   # 动力学积分步长，单位 s
  control_dt: 0.005    # 控制器更新周期，单位 s
  rl_dt: 0.05          # PPO 决策周期；普通仿真中保留但不使用
  duration: 30.0       # 普通仿真总时长，单位 s

control:
  delta_limit_deg: 30.0
  alpha_ref_deg: 8.0
  beta_ref_deg: 0.0
  mu_ref_deg: 4.0

vehicle:
  velocity: 5000.0
  altitude: 45000.0
  alpha0_deg: 2.0
  beta0_deg: 1.0
  mu0_deg: 1.0

paths:
  results_dir: results/allocation_sim
  run_name: default
```

### 普通仿真结果保存位置

以上默认配置会把结果保存到：

```text
HSV-RL/results/allocation_sim/default/
  trajectory.csv
  summary.csv
  figures/
```

其中：

- `trajectory.csv`：每个控制周期的轨迹记录，包括姿态角、参考指令、误差、滑模面、舵偏、马赫数、动压、力矩误差等。
- `summary.csv`：本次仿真的汇总指标，包括平均跟踪误差、平均力矩误差、平均控制量、是否收敛、收敛时间、数据是否全为有限值等。
- `figures/`：当配置中 `save_figures: true` 时自动生成的图像目录。

当前普通滑模控制分配仿真会生成这些图：

```text
figures/
  attitude_tracking.svg    姿态角与参考指令跟踪
  attitude_errors.svg      姿态跟踪误差
  angular_rates.svg        三轴角速度
  sliding_surfaces.svg     滑模面
  control_surfaces.svg     升降舵、副翼、方向舵舵偏
  moment_errors.svg        控制分配力矩误差
  flight_condition.svg     马赫数、动压、空气密度
```

正式配置 `experiments/configs/smc_allocation.yaml` 默认已经开启：

```yaml
save_figures: true
```

如果只想保存 CSV、不生成图片，可以改成：

```yaml
save_figures: false
```

如果想换一个输出目录，只需要改配置里的 `paths.run_name`：

```yaml
paths:
  results_dir: results/allocation_sim
  run_name: my_test_001
```

结果会保存到：

```text
results/allocation_sim/my_test_001/
```

### 快速 smoke test

如果只是想快速确认普通仿真能跑，不想跑完整 30 秒，可以运行：

```shell
python main_CA.py --config_path experiments/configs/smc_allocation_smoke.yaml
```

该配置只运行很短时间，结果默认保存到：

```text
results/allocation_sim/smoke/
```

## 5. 运行 PPO 控制分配训练

PPO 入口是：

```shell
python main_rl_ca.py --config_path experiments/configs/ppo_allocation_train.yaml
```

对应配置文件：

```text
experiments/configs/ppo_allocation_train.yaml
```

PPO 入口支持三种模式：

```yaml
mode: train      # 只训练
mode: evaluate   # 只评估
mode: both       # 先训练再评估
```

默认训练配置的核心字段：

```yaml
mode: train
paths:
  run_name: default
training:
  num_episodes: 12000
  max_rl_steps: 200
  rollout_steps: 4096
  batch_size: 256
  hidden_dim: 256
  entropy_coef: 0.005
```

### PPO 训练结果保存位置

训练默认输出到：

```text
HSV-RL/results/ppo_allocation/default/
  training_data.csv
  training_summary.csv
  abnormal_episodes/
```

模型默认保存到：

```text
HSV-RL/models/ppo_allocation/default/
  actor.pt
  critic.pt
  best_actor.pt
  best_critic.pt
  ppo_ca_actor.pt
  ppo_ca_critic.pt
```

说明：

- `actor.pt`、`critic.pt` 是新框架默认模型文件。
- `ppo_ca_actor.pt`、`ppo_ca_critic.pt` 是为了兼容旧命名保留的模型文件。
- `training_data.csv` 记录每个 episode 的 reward、tracking error、baseline 指标、最终参数等。
- `training_summary.csv` 记录训练汇总指标。
- `abnormal_episodes/` 会保存异常 episode 的轨迹 CSV。

## 6. PPO 快速 smoke test

如果只是想确认 PPO 训练链路能跑通，不要直接跑 12000 个 episode。先运行 smoke 配置：

```shell
python main_rl_ca.py --config_path experiments/configs/ppo_allocation_smoke.yaml
```

这个配置只训练 2 个 episode：

```yaml
mode: train
paths:
  run_name: smoke
training:
  num_episodes: 2
  max_rl_steps: 2
  rollout_steps: 4
  batch_size: 2
  hidden_dim: 32
```

结果会保存到：

```text
HSV-RL/results/ppo_allocation/smoke/
HSV-RL/models/ppo_allocation/smoke/
```

## 7. 运行 PPO 评估

如果已有模型，可以运行：

```shell
python main_rl_ca.py --config_path experiments/configs/ppo_allocation_eval.yaml
```

默认会从这里加载模型：

```text
HSV-RL/models/ppo_allocation/default/
```

评估结果保存到：

```text
HSV-RL/evaluation/ppo_allocation/default/
  evaluation_summary.csv
  detailed_trajectory.csv
```

其中：

- `evaluation_summary.csv`：每个评估 episode 的 reward、tracking error、success/diverged 标记等。
- `detailed_trajectory.csv`：最后一个评估 episode 的详细轨迹。

如果你训练时使用了不同的 `run_name`，评估时也要保持一致：

```yaml
paths:
  run_name: smoke
```

这样评估会从：

```text
HSV-RL/models/ppo_allocation/smoke/
```

加载模型，并把评估结果保存到：

```text
HSV-RL/evaluation/ppo_allocation/smoke/
```

## 8. 训练 + 评估一条命令完成

使用：

```shell
python main_rl_ca.py --config_path experiments/configs/ppo_allocation_both.yaml
```

该模式会先执行训练，再用训练出的模型执行评估。

## 9. 常用配置修改

### 修改普通仿真时长

```yaml
time:
  duration: 10.0
```

### 修改控制目标

```yaml
control:
  alpha_ref_deg: 8.0
  beta_ref_deg: 0.0
  mu_ref_deg: 4.0
```

### 修改初始状态

```yaml
vehicle:
  velocity: 5000.0
  altitude: 45000.0
  alpha0_deg: 2.0
  beta0_deg: 1.0
  mu0_deg: 1.0
```

### 修改 PPO 训练规模

```yaml
training:
  num_episodes: 500
  max_rl_steps: 200
  rollout_steps: 4096
  batch_size: 256
```

### 修改输出实验名

```yaml
paths:
  run_name: ppo_test_500ep
```

这样模型、训练结果和评估结果会分别进入：

```text
HSV-RL/models/ppo_allocation/ppo_test_500ep/
HSV-RL/results/ppo_allocation/ppo_test_500ep/
HSV-RL/evaluation/ppo_allocation/ppo_test_500ep/
```

## 10. 测试

如果安装了 `pytest`：

```shell
python -m pytest
```

测试覆盖：

- 新包和实验入口是否可导入。
- 新运行时代码是否仍然 import 旧根目录包。
- 普通仿真 smoke 是否生成有限数值。
- PPO 环境是否保持 `20` 维 observation 和 `5` 维 action。
- PPO 短训练、保存、加载、评估链路是否可用。

如果当前环境没有 `pytest`，可以先安装：

```shell
pip install pytest
```

## 11. 常见问题

### 运行时提示找不到 `hsv_rl`

请确认你在 `HSV-RL` 目录下运行命令：

```shell
cd E:\Simulation\HSV_RL\HSV-RL
python main_CA.py --config_path experiments/configs/smc_allocation.yaml
```

或者先安装为可编辑包：

```shell
pip install -e .
```

### 运行完整 PPO 很慢

完整配置默认是 `12000` 个 episode。第一次验证时建议先运行：

```shell
python main_rl_ca.py --config_path experiments/configs/ppo_allocation_smoke.yaml
```

确认链路正常后，再扩大 `num_episodes`。

### 评估时提示模型加载失败

检查 `paths.run_name` 是否和训练时一致。比如训练配置中是：

```yaml
paths:
  run_name: smoke
```

评估配置也必须使用同一个 `run_name`，否则会去错误目录找模型。

## 12. 端到端 SAC 舵偏角强化学习

新框架中已经增加了一条端到端 SAC 分支。它和 PPO 控制分配分支并行存在，不会改变原来的 PPO 参数调节环境。

### SAC 端到端链路

SAC 策略直接输出 3 维归一化动作：

```text
[delta_e, delta_a, delta_r]
```

环境会把动作映射到实际舵偏角范围：

```text
[-30 deg, 30 deg]
```

随后仿真器不再经过滑模控制器和“期望力矩到舵偏角”的分配步骤，而是直接使用舵偏角计算实际力矩，再推进原来的非线性飞行器动力学。

相关代码位置：

- `src/hsv_rl/rl/direct_env.py`：端到端舵偏角环境 `DirectSurfaceControlEnv`
- `src/hsv_rl/rl/sac_agent.py`：纯 PyTorch SAC，包括 replay buffer、tanh Gaussian actor、双 Q critic、target critic 和自动温度系数
- `src/hsv_rl/rl/sac_trainer.py`：SAC 训练循环和 CSV 输出
- `src/hsv_rl/rl/sac_evaluator.py`：SAC 评估流程，并记录 SMC baseline 对比指标
- `experiments/main_sac_direct.py`：SAC 实验入口
- `main_sac_direct.py`：项目根目录下的薄入口

### SAC 配置文件

当前提供了这些配置：

```text
experiments/configs/sac_direct_smoke.yaml
experiments/configs/sac_direct_stage1.yaml
experiments/configs/sac_direct_stage2.yaml
experiments/configs/sac_direct_eval.yaml
experiments/configs/sac_direct_both.yaml
```

快速 smoke test：

```shell
python main_sac_direct.py --config_path experiments/configs/sac_direct_smoke.yaml
```

运行 stage1 训练：

```shell
python main_sac_direct.py --config_path experiments/configs/sac_direct_stage1.yaml
```

运行评估：

```shell
python main_sac_direct.py --config_path experiments/configs/sac_direct_eval.yaml
```

如果使用 conda 环境，也可以写成：

```shell
conda run -n RL_env python main_sac_direct.py --config_path experiments/configs/sac_direct_smoke.yaml
```

### SAC 训练 stage

端到端 SAC 目前支持 3 种训练场景模式：

```text
fixed
stage1
stage2
```

`fixed` 用于最小链路验证：

- 参考指令固定
- 初始状态固定
- 主要用于 smoke test 和排查框架问题

`stage1` 是这次 500 轮训练使用的模式：

- 参考指令固定：`Alpha_Ref = 8 deg`，`Beta_Ref = 0 deg`，`Mu_Ref = 4 deg`
- 初始姿态随机：`alpha0` 在 `0 ~ 2 deg`，`beta0` 在 `-1 ~ 1 deg`，`mu0` 在 `0 ~ 1.5 deg`
- 也就是固定目标 + 随机初始扰动

`stage2` 更接近泛化训练：

- 参考指令随机：`Alpha_Ref` 在 `6 ~ 9 deg`，`Beta_Ref = 0 deg`，`Mu_Ref` 在 `5 ~ 6 deg`
- 初始姿态随机：`alpha0` 在 `0 ~ 3 deg`，`beta0` 在 `-2 ~ 2 deg`，`mu0` 在 `0 ~ 2 deg`

### SAC 结果保存位置

默认目录结构如下：

```text
models/sac_direct/<run_name>/
results/sac_direct/<run_name>/
evaluation/sac_direct/<run_name>/
```

例如这次 500 轮 stage1 训练保存到了：

```text
models/sac_direct/stage1_500/
results/sac_direct/stage1_500/
evaluation/sac_direct/stage1_500_fixed/
evaluation/sac_direct/stage1_500_random/
```

其中：

- `training_data.csv`：每个 episode 的 reward、success、done_reason、tracking IAE、baseline IAE、舵面饱和率等
- `training_summary.csv`：训练汇总指标
- `evaluation_summary.csv`：评估汇总指标
- `detailed_trajectory.csv`：最后一个评估 episode 的详细轨迹

### 500 轮 stage1 训练结果

本次测试使用 `stage1` 场景训练 500 个 episode，输出目录为：

```text
results/sac_direct/stage1_500/
models/sac_direct/stage1_500/
```

训练用时约 `667 s`，总交互步数为 `30035`。

训练摘要：

```text
episodes: 500
mean_reward_last_100: -87.45
success_rate_last_100: 100%
divergence_rate_last_100: 0%
saturation_rate_last_100: 2.02%
abnormal_episodes: 125
```

从训练过程看，收敛趋势非常明显：

```text
前 50 回合：success = 0%，divergence = 100%，主要是随机探索导致 state_limit
50 ~ 100 回合：success = 14%，divergence = 66%
100 ~ 200 回合：success = 55%，divergence = 14%
最后 100 回合：success = 100%，divergence = 0%
最后 50 回合：success = 100%，divergence = 0%
```

最后 100 回合中，SAC 的平均 `tracking_iae` 约为 `0.663`，同场景 SMC baseline 约为 `0.911`。

评估结果：

- 固定场景 10 回合：`success_rate = 100%`，`divergence_rate = 0%`，相对 SMC baseline 的 IAE 改善约 `27.7%`
- stage1 随机场景 20 回合：`success_rate = 100%`，`divergence_rate = 0%`，相对 SMC baseline 的 IAE 改善约 `28.8%`

因此当前结论是：端到端 SAC 框架已经跑通，并且在 stage1 场景下存在非常明显的收敛趋势；后续进入 stage2 前，建议先降低 warmup 阶段随机动作幅度，或者增大 `action_smoothing`，以减少早期 `state_limit`。
