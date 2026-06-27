# SAC CPU Pretrain and GPU Batch Finetune Workflow

本文档说明如何在终端中分别使用 CPU 环境进行 SAC 预训练，并使用 GPU batch 环境进行大规模随机场景续训练。所有命令默认从仓库根目录运行：

```shell
Set-Location E:\Simulation\HSV-RL
```

如果当前 shell 已激活环境，可以把下面命令中的 `conda run -n RL_env` 去掉。

## 1. CPU 环境预训练

CPU 预训练使用 `SACControlEnv`，适合先在相对可靠的单环境仿真中得到稳定参数。当前 `stage2.yaml` 默认是 `gpu_batch`，因此 CPU 预训练时需要在命令行覆盖为 `cpu_single`。

推荐直接把预训练模型写到 `models/sac_stable`，这样后续 GPU warm-start 配置可以直接加载：

```shell
python experiments/main_sac.py `
  --config_path experiments/configs/sac/stage2.yaml `
  --training.env_backend cpu_single `
  --training.num_envs 1 `
  --paths.model_root models `
  --paths.run_name sac_stable
```

训练输出：

```text
models/sac_stable/actor.pt
models/sac_stable/critic1.pt
models/sac_stable/critic2.pt
models/sac_stable/temperature.pt
models/sac_stable/best/
results/sac/sac_stable/training_data.csv
results/sac/sac_stable/training_summary.csv
```

如果中途按 `Ctrl+C`，训练器会保存 latest 模型；如果已有 episode 记录，也会保存当前训练结果。

## 2. CPU 评估预训练模型

评估始终使用 CPU `SACControlEnv`，因为它保留完整轨迹、baseline 对照和评估图表。评估 `models/sac_stable`：

```shell
python experiments/main_sac.py `
  --config_path experiments/configs/sac/eval.yaml `
  --paths.model_root models `
  --paths.run_name sac_stable `
  --evaluation.scenario_mode stage2 `
  --evaluation.duration_s 10.0 `
  --evaluation.num_episodes 20
```

评估输出位于：

```text
evaluation/sac/sac_stable/
```

重点看 `success`、`diverged`、`abnormal`、`tracking_error`、`base_tracking_error` 和饱和率。CPU 评估通过后，再进入 GPU batch 续训练。

## 3. GPU Batch Stage2 Mixed 续训练

GPU batch 续训练使用 `BatchedSACDirectEnv`，用于并行采样大规模随机场景。`stage2_mixed` 会同时包含 alpha/mu 上升和下降任务。配置文件已设置：

```yaml
training:
  env_backend: gpu_batch
  num_envs: 4096
  device: cuda
  scenario_mode: stage2_mixed
  init_model_dir: null
  start_steps: 0
  updates_per_vector_step: 32
```

当前 mixed 配置文件为 `stage2_mixed_gpu_4096_from_scratch.yaml`，实际含义以 YAML 内的 `num_envs`、`init_model_dir` 和 `paths.run_name` 为准。

建议先小规模 smoke：

```shell
python experiments/main_sac.py `
  --config_path experiments/configs/sac/stage2_mixed_gpu_4096_from_scratch.yaml `
  --training.num_envs 64 `
  --training.num_episodes 512 `
  --paths.run_name stage2_gpu_mixed_smoke_64
```

确认无 NaN、无大规模 `state_limit` 后，按配置运行正式训练：

```shell
python experiments/main_sac.py `
  --config_path experiments/configs/sac/stage2_mixed_gpu_4096_from_scratch.yaml
```

正式训练输出：

```text
models/sac/<run_name>/
models/sac/<run_name>/best/
results/sac/<run_name>/
```

`model_dir` 下的模型是 latest；`model_dir/best` 是 episode reward 最优模型。GPU 训练过程中还会按 `model_save_interval_vector_steps` 周期保存 latest。

## 4. 评估 GPU Stage2 Mixed 模型

评估 latest：

```shell
python experiments/main_sac.py `
  --config_path experiments/configs/sac/eval.yaml `
  --paths.run_name stage2_gpu_mixed_warmstart_2048 `
  --evaluation.scenario_mode stage2_mixed `
  --evaluation.duration_s 10.0 `
  --evaluation.num_episodes 20
```

如果要评估 best，需要临时把模型根目录指向 `best` 所在层级：

```shell
python experiments/main_sac.py `
  --config_path experiments/configs/sac/eval.yaml `
  --paths.model_root models/sac/stage2_gpu_mixed_warmstart_2048 `
  --paths.run_name best `
  --paths.eval_root evaluation/sac/stage2_gpu_mixed_warmstart_2048 `
  --evaluation.scenario_mode stage2_mixed `
  --evaluation.duration_s 30.0 `
  --evaluation.num_episodes 20
```

## 5. GPU Batch Stage3 Piecewise 续训练

`stage3_piecewise` 是分时段任务：第一阶段 reference 上升，第二阶段 reference 下降。第一版保持 `state_dim=22` 不变，环境在切换点更新当前 reference，策略通过 state 中的当前 reference 和 time 字段感知任务阶段。

Stage3 默认从 stage2 mixed 的 best 模型继续：

```yaml
training:
  scenario_mode: stage3_piecewise
  init_model_dir: models/sac/stage2_gpu_mixed_warmstart_2048/best
```

运行前先确认该目录存在。然后执行：

```shell
python experiments/main_sac.py `
  --config_path experiments/configs/sac/stage3_piecewise_gpu_warmstart_2048.yaml
```

评估 stage3 latest：

```shell
python experiments/main_sac.py `
  --config_path experiments/configs/sac/eval.yaml `
  --paths.run_name stage3_gpu_piecewise_warmstart_2048 `
  --evaluation.scenario_mode stage3_piecewise `
  --evaluation.duration_s 30.0 `
  --evaluation.num_episodes 20
```

## 6. 训练和评估逻辑

推荐顺序：

```text
CPU stage2 预训练
-> CPU stage2 评估，确认模型稳定
-> GPU stage2_mixed 小规模 smoke
-> GPU stage2_mixed 正式训练
-> CPU stage2_mixed 评估 latest/best
-> GPU stage3_piecewise 续训
-> CPU stage3_piecewise 评估 latest/best
```

训练时重点监控：

```text
results/sac/<run_name>/training_summary.csv
results/sac/<run_name>/training_data.csv
```

关键指标：

```text
success_rate_last_100
divergence_rate_last_100
abnormal_episodes
saturation_rate_last_100
mean_reward_last_100
```

判断逻辑：

- CPU 预训练阶段：先追求稳定收敛和低异常率。
- GPU mixed 阶段：重点看上下行随机任务是否导致异常率明显上升。
- GPU piecewise 阶段：重点看分时段切换后是否仍能跟踪，评估时优先看 deterministic CPU 轨迹。
- GPU batch 训练结果中的 `base_*` 指标不是 CPU baseline 控制器真实对照；最终性能对比以 CPU evaluation 输出为准。
