# New-HSV-RL 中文使用说明

`New-HSV-RL` 是一个自包含的高超声速飞行器控制分配仿真框架。当前版本主要包含两条流程：

- 普通滑模控制器 + 控制分配仿真。
- PPO 非端到端强化学习：PPO 调整滑模控制器参数，再由控制分配器输出舵偏。

旧仓库根目录中的 `HSV/`、`PPO_SMC_CA/` 等代码只作为迁移参考；新框架运行时代码位于 `New-HSV-RL/src/hsv_rl/`。

## 1. 进入项目目录

所有命令建议在 `New-HSV-RL` 目录下执行：

```powershell
cd E:\Simulation\HSV_RL\New-HSV-RL
```

如果你使用已有的 conda 环境，例如 `RL_env`：

```powershell
conda activate RL_env
```

也可以直接用：

```powershell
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

```powershell
pip install -e .
```

如果只从项目目录运行 `main_CA.py` 或 `main_rl_ca.py`，入口脚本会自动把 `src/` 加入 Python 路径，通常不需要先安装包。

## 3. 目录结构

```text
New-HSV-RL/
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

```powershell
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
New-HSV-RL/results/allocation_sim/default/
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

```powershell
python main_CA.py --config_path experiments/configs/smc_allocation_smoke.yaml
```

该配置只运行很短时间，结果默认保存到：

```text
results/allocation_sim/smoke/
```

## 5. 运行 PPO 控制分配训练

PPO 入口是：

```powershell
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
New-HSV-RL/results/ppo_allocation/default/
  training_data.csv
  training_summary.csv
  abnormal_episodes/
```

模型默认保存到：

```text
New-HSV-RL/models/ppo_allocation/default/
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

```powershell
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
results/ppo_allocation/smoke/
models/ppo_allocation/smoke/
```

## 7. 运行 PPO 评估

如果已有模型，可以运行：

```powershell
python main_rl_ca.py --config_path experiments/configs/ppo_allocation_eval.yaml
```

默认会从这里加载模型：

```text
models/ppo_allocation/default/
```

评估结果保存到：

```text
evaluation/ppo_allocation/default/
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
models/ppo_allocation/smoke/
```

加载模型，并把评估结果保存到：

```text
evaluation/ppo_allocation/smoke/
```

## 8. 训练 + 评估一条命令完成

使用：

```powershell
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
models/ppo_allocation/ppo_test_500ep/
results/ppo_allocation/ppo_test_500ep/
evaluation/ppo_allocation/ppo_test_500ep/
```

## 10. 测试

如果安装了 `pytest`：

```powershell
python -m pytest
```

测试覆盖：

- 新包和实验入口是否可导入。
- 新运行时代码是否仍然 import 旧根目录包。
- 普通仿真 smoke 是否生成有限数值。
- PPO 环境是否保持 `20` 维 observation 和 `5` 维 action。
- PPO 短训练、保存、加载、评估链路是否可用。

如果当前环境没有 `pytest`，可以先安装：

```powershell
pip install pytest
```

## 11. 常见问题

### 运行时提示找不到 `hsv_rl`

请确认你在 `New-HSV-RL` 目录下运行命令：

```powershell
cd E:\Simulation\HSV_RL\New-HSV-RL
python main_CA.py --config_path experiments/configs/smc_allocation.yaml
```

或者先安装为可编辑包：

```powershell
pip install -e .
```

### 运行完整 PPO 很慢

完整配置默认是 `12000` 个 episode。第一次验证时建议先运行：

```powershell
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

### 结果目录没有出现在 git status 里

这是正常的。`New-HSV-RL/.gitignore` 会忽略：

```text
results/
evaluation/
models/
```

这些目录是运行产物，不建议提交到代码仓库。
