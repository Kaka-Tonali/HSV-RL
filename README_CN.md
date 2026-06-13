# HSV-RL

高超声速飞行器控制仿真与强化学习实验项目。

仓库地址：<https://github.com/Kaka-Tonali/HSV-RL.git>

HSV-RL 提供一个标准 Python 项目结构，用于运行三类实验：

- 基准滑模控制与控制分配仿真；
- PPO 控制器参数自适应训练与评估；
- SAC 端到端舵面指令训练与评估。

核心运行时代码位于 `src/hsv_rl`，实验入口和 YAML 配置位于 `experiments`。

## 环境要求

- Python 3.10+
- pip
- 可运行 PyTorch 的 CPU 或 GPU 环境

依赖项已写入 `pyproject.toml`：

- `numpy`
- `pandas`
- `matplotlib`
- `tqdm`
- `torch`
- `draccus`

## 安装

克隆项目：

```bash
git clone https://github.com/Kaka-Tonali/HSV-RL.git
cd HSV-RL
```

创建推荐的 Conda 环境：

```bash
conda create -n hsv_rl python=3.10 -y
conda activate hsv_rl
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

如果只从项目根目录运行 `main_CA.py`、`main_rl_ca.py`、`main_sac_direct.py`，也可以不安装包；这些入口脚本会自动把 `src/` 加入 Python 路径。

后续重新进入项目时，先激活环境：

```bash
conda activate hsv_rl
```

或直接运行：

```bash
conda run -n hsv_rl python main_CA.py --config_path experiments/configs/smc/smoke.yaml
```

## 快速开始

运行测试：

```bash
python -m pytest
```

运行短时 SMC 仿真：

```bash
python main_CA.py --config_path experiments/configs/smc/smoke.yaml
```

运行 PPO smoke test：

```bash
python main_rl_ca.py --config_path experiments/configs/ppo/smoke.yaml
```

运行 SAC smoke test：

```bash
python main_sac_direct.py --config_path experiments/configs/sac/smoke.yaml
```

## 项目结构

```text
HSV-RL/
  experiments/
    configs/
      smc/          SMC 仿真配置
      ppo/          PPO 训练与评估配置
      sac/          SAC 训练与评估配置
    main_smc.py     SMC 实验入口
    main_ppo.py     PPO 实验入口
    main_sac.py     SAC 实验入口
  src/hsv_rl/
    core/           状态、指令、单位、飞行器参数
    physics/        大气、气动、动力学、积分器
    control/        滑模控制与控制分配
    simulation/     仿真运行、步进、记录、指标
    rl/
      ppo/          PPO 环境、智能体、训练器、评估器
      sac/          SAC 环境、智能体、训练器、评估器
    plotting/       图表与报告生成
  tests/            smoke test 与架构测试
  main_CA.py        SMC 根目录入口
  main_rl_ca.py     PPO 根目录入口
  main_sac_direct.py  SAC 根目录入口
```

## 运行实验

### SMC 仿真

运行基准滑模控制与控制分配仿真：

```bash
python main_CA.py --config_path experiments/configs/smc/default.yaml
```

常用配置：

- `experiments/configs/smc/smoke.yaml`：快速链路检查。
- `experiments/configs/smc/default.yaml`：30 秒基准仿真，默认生成图像。

默认输出：

```text
results/smc/<run_name>/
  trajectory.csv
  summary.csv
  figures/
```

### PPO

训练 PPO：

```bash
python main_rl_ca.py --config_path experiments/configs/ppo/train.yaml
```

评估已训练模型：

```bash
python main_rl_ca.py --config_path experiments/configs/ppo/eval.yaml
```

训练后立即评估：

```bash
python main_rl_ca.py --config_path experiments/configs/ppo/both.yaml
```

常用配置：

- `experiments/configs/ppo/smoke.yaml`：2 个 episode 的快速训练检查。
- `experiments/configs/ppo/train.yaml`：完整训练配置。
- `experiments/configs/ppo/eval.yaml`：评估配置。
- `experiments/configs/ppo/both.yaml`：训练后评估。

默认输出：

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

训练 SAC：

```bash
python main_sac_direct.py --config_path experiments/configs/sac/stage1.yaml
```

评估已训练模型：

```bash
python main_sac_direct.py --config_path experiments/configs/sac/eval.yaml
```

训练后立即评估：

```bash
python main_sac_direct.py --config_path experiments/configs/sac/both.yaml
```

常用配置：

- `experiments/configs/sac/smoke.yaml`：短训练与短评估链路检查。
- `experiments/configs/sac/stage1.yaml`：固定目标，随机初始姿态。
- `experiments/configs/sac/stage2.yaml`：随机目标，随机初始姿态。
- `experiments/configs/sac/eval.yaml`：评估配置。
- `experiments/configs/sac/both.yaml`：训练后评估。

默认输出：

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

## 配置说明

所有实验配置都在 `experiments/configs` 下。

PPO 和 SAC 常用字段：

```yaml
mode: train        # train、evaluate 或 both
paths:
  run_name: smoke  # 控制输出目录名称
training:
  num_episodes: 2
  max_rl_steps: 2
evaluation:
  num_episodes: 1
  max_rl_steps: 2
seed: 1
```

SMC 常用字段：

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

每次新实验建议修改 `paths.run_name`：

```yaml
paths:
  run_name: my_experiment
```

这样会生成类似下面的目录：

```text
results/ppo/my_experiment/
models/ppo/my_experiment/
evaluation/ppo/my_experiment/
```

## 测试

运行全部测试：

```bash
python -m pytest
```

测试覆盖包导入、实验入口、SMC smoke 仿真、PPO/SAC smoke 运行以及绘图报告生成。

## 常见问题

### 找不到 `hsv_rl`

请确认当前目录是项目根目录，或先安装为可编辑包：

```bash
python -m pip install -e ".[dev]"
```

### 评估时找不到模型

检查评估配置中的 `paths.run_name` 是否与训练时一致。例如训练输出在 `models/ppo/smoke`，评估时也要使用：

```yaml
paths:
  run_name: smoke
```

### 完整训练耗时很长

第一次验证建议先运行 smoke 配置：

```bash
python main_rl_ca.py --config_path experiments/configs/ppo/smoke.yaml
python main_sac_direct.py --config_path experiments/configs/sac/smoke.yaml
```

确认链路正常后，再扩大 `num_episodes`、`max_rl_steps` 等训练参数。

## License

本项目使用 MIT License。详见 `LICENSE`。
