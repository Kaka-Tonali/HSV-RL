# HSV-RL 控制分配仿真框架重构方案

## 1. 重构范围

本轮重构只覆盖当前最重要的两条流程：

- `main_CA.py`：基于滑模控制器和控制分配的普通仿真。
- `main_rl_ca.py`：基于 PPO 的非端到端强化学习仿真，用 RL 调整滑模控制器参数，再通过控制分配输出舵偏。

本轮不处理 `PPO_E2E` 端到端逻辑。端到端 PPO 可以继续保留在旧目录中，等前两条流程稳定后再决定是否纳入新框架。

这里的 `CA` 含义是 `control allocation`，也就是控制分配。重构后，新的类名和模块名不需要再用 `CA` 作为前缀。控制分配是框架默认能力之一，而不是一个需要到处标识的实验分支。

## 2. 重构目标

当前代码已经具备可复用框架的雏形，但仍有几个关键问题：

- `main_CA.py` 是强脚本式入口，仿真时长、步长、控制周期、输出文件和绘图都硬编码。
- `main_rl_ca.py` 已有 dataclass 配置，但配置被拆成长参数列表传入训练函数，底层环境仍有大量硬编码。
- `HSV/Initial_Controller_State.py` 反向依赖 `PPO_SMC_CA.rl_controller_ca.DEFAULT_PARAM_SCALES`，导致基础仿真层依赖 RL 实验包。
- 普通滑模控制分配仿真和 PPO 非端到端仿真存在重复控制器逻辑。
- `PPO_SMC_CA/RL_environment_CA.py` 同时承担 scenario、参数动作映射、控制器、动力学、baseline、reward、终止、history、异常保存等职责。

重构目标：

- 将可复用代码集中到 `src/hsv_rl/`。
- 将实验入口和配置放到 `experiments/`。
- 保留顶层 `main_CA.py` 和 `main_rl_ca.py` 作为兼容入口。
- 统一滑模控制器、控制分配器、动力学积分、记录器、指标和 PPO 环境接口。
- 让普通仿真和 PPO 非端到端仿真共享同一个控制分配仿真核心。

## 3. 推荐目录结构

建议采用 `src` 布局：

```text
HSV_RL/
  pyproject.toml

  src/
    hsv_rl/
      core/
        state.py
        params.py
        command.py
        units.py

      physics/
        atmosphere.py
        aerodynamics.py
        dynamics.py
        integrators.py

      control/
        smc.py
        allocation.py
        references.py
        safety.py
        config.py

      simulation/
        config.py
        runner.py
        stepper.py
        scenario.py
        recorder.py
        metrics.py

      rl/
        env.py
        agent.py
        parameter_adapter.py
        reward.py
        state_encoder.py
        trainer.py
        evaluator.py

      plotting/
        trajectory_plots.py
        training_plots.py

  experiments/
    configs/
      smc_allocation.yaml
      ppo_allocation_train.yaml
      ppo_allocation_eval.yaml
      ppo_allocation_both.yaml
    main_allocation_sim.py
    main_ppo_allocation.py

  main_CA.py
  main_rl_ca.py

  New-HSV-RL/
    refactor_plan.md

  HSV/
  PPO_SMC_CA/
  PPO_SMC/
  PPO_E2E/
  results/
  models/
  tests/
```

说明：

- `src/hsv_rl/` 是新框架代码。
- `experiments/` 是新实验入口。
- 顶层 `main_CA.py` 和 `main_rl_ca.py` 暂时保留，最终变成薄包装。
- 旧目录 `HSV/` 和 `PPO_SMC_CA/` 在迁移完成前保留，逐步迁移代码。
- `PPO_E2E/` 本轮不迁移。

## 4. 命名原则

因为控制分配是这两条流程的共同默认能力，新的类名不再加 `CA` 前缀。

推荐命名：

```text
ControlAllocator
AdaptiveSMCController
ControllerParameters
ControllerState
VehicleState
VehicleParams
SimulationRunner
SimulationStepper
TrajectoryRecorder
RewardModel
StateEncoder
ParameterAdapter
PPOTrainer
PPOEvaluator
```

不推荐新命名：

```text
CAController
CARewardModel
CAStateEncoder
CARLEnvironment
CATrainer
CAEvaluator
```

旧代码中的 `PPO_SMC_CA`、`RLEnvironmentCA`、`train_ca.py` 可以在迁移期继续存在。新框架中尽量使用语义化命名，例如 `allocation`、`control_allocation`、`ppo_allocation`。

## 5. 依赖方向

新框架应保持单向依赖：

```text
experiments
  -> hsv_rl.rl
  -> hsv_rl.simulation
  -> hsv_rl.control
  -> hsv_rl.physics
  -> hsv_rl.core
```

具体规则：

- `core` 只放数据结构和单位转换，不依赖控制器、仿真器或 RL。
- `physics` 只依赖 `core`，负责大气、气动、动力学和积分。
- `control` 可以依赖 `core` 和 `physics`，负责滑模控制器和控制分配器。
- `simulation` 组合 `physics` 与 `control`，负责普通仿真 step/run。
- `rl` 复用 `simulation`，负责 PPO 的环境适配、reward、state、参数动作映射、训练和评估。
- `experiments` 只负责加载配置和启动实验。

当前最需要先修复的依赖问题：

```text
HSV/Initial_Controller_State.py
  -> PPO_SMC_CA/rl_controller_ca.py
```

建议将默认控制器参数移动到：

```text
src/hsv_rl/control/config.py
```

之后由普通仿真和 PPO 环境共同读取。

## 6. 核心模块设计

### 6.1 core

`core` 负责基础数据结构。

建议定义：

```python
@dataclass
class VehicleState:
    time: float
    velocity: float
    alpha: float
    beta: float
    mu: float
    gamma: float
    chi: float
    p: float
    q: float
    r: float
    x: float
    y: float
    z: float
    mach: float
    rho: float
```

还应包含：

- `VehicleParams`
- `ControllerState`
- `ReferenceCommand`
- `ControlOutput`
- `StepResult`
- `DEG_TO_RAD` 和 `RAD_TO_DEG`

迁移时不要求一次性改完字段命名。可以先保留现有大写字段，再逐步提供转换方法，避免破坏旧逻辑。

### 6.2 physics

`physics` 负责飞行器物理模型。

迁移来源：

- `HSV/Atom_Data.py` -> `physics/atmosphere.py`
- `HSV/aerodynamic_model.py` -> `physics/aerodynamics.py`
- `HSV/Vehicle_State_Update_CA.py` -> `physics/dynamics.py`

当前需要重点处理的是步长硬编码：

```python
h = 0.001
```

重构后动力学更新应接收 `dt`：

```python
def step_dynamics(
    vehicle_state: VehicleState,
    controller_state: ControllerState,
    vehicle_params: VehicleParams,
    dt: float,
) -> VehicleState:
    ...
```

后续可在 `integrators.py` 中支持：

- Euler
- RK4
- 自定义积分器

第一阶段只保留当前欧拉法即可。

### 6.3 control

`control` 负责滑模控制器和控制分配。

迁移来源：

- `HSV/control_allocator.py` -> `control/allocation.py`
- `PPO_SMC_CA/rl_controller_ca.py` 中的参数对象与控制器核心 -> `control/smc.py`
- 默认参数 -> `control/config.py`
- 控制安全检查 -> `control/safety.py`

推荐接口：

```python
class AdaptiveSMCController:
    def update(
        self,
        vehicle_state: VehicleState,
        controller_state: ControllerState,
        vehicle_params: VehicleParams,
        allocator: ControlAllocator,
        reference: ReferenceCommand,
        parameters: ControllerParameters,
    ) -> ControllerState:
        ...
```

普通滑模仿真使用默认 `ControllerParameters`。

PPO 非端到端仿真通过 `ParameterAdapter` 将 action 转成 `ControllerParameters`。

这样两个流程共享同一个控制器核心。

### 6.4 simulation

`simulation` 是普通仿真和 RL 环境共同复用的仿真编排层。

建议拆成两个层次：

```text
SimulationStepper
  单步或一小段推进，适合 RL 环境调用。

SimulationRunner
  完整 episode/run 推进，适合普通滑模仿真调用。
```

推荐职责：

- 管理动力学步长 `dynamics_dt`。
- 管理控制器周期 `control_dt`。
- 调用控制器更新。
- 调用动力学积分。
- 调用 recorder 记录轨迹。
- 返回统一的 `StepResult` 或 `SimulationResult`。

普通仿真入口应变成：

```python
@draccus.wrap()
def main(config: SimulationExperimentConfig) -> None:
    runner = build_simulation_runner(config)
    result = runner.run()
    save_outputs(result, config.paths)
```

### 6.5 rl

`rl` 负责非端到端 PPO 强化学习流程。

迁移来源：

- `PPO_SMC_CA/RL_environment_CA.py`
- `PPO_SMC_CA/rl_agent_ppo_ca.py`
- `PPO_SMC_CA/train_ca.py`
- `PPO_SMC_CA/evaluate_ca.py`

新模块建议：

```text
rl/env.py
  PPO 环境适配层。

rl/parameter_adapter.py
  action -> 控制器参数。

rl/state_encoder.py
  仿真状态 -> PPO observation。

rl/reward.py
  reward、relative improvement、reward clipping。

rl/agent.py
  PPO actor/critic/buffer/update。

rl/trainer.py
  训练循环。

rl/evaluator.py
  评估循环。
```

新环境不再叫 `RLEnvironmentCA`，建议叫：

```text
AllocationPPOEnv
```

或更通用：

```text
PPOControlEnv
```

如果未来可能加入非 PPO 算法，则可以叫：

```text
ControlAllocationEnv
```

## 7. 当前 RL 环境记录逻辑的迁移

当前 `PPO_SMC_CA/RL_environment_CA.py` 中记录了三层数据：

### 7.1 trajectory history

每个控制周期记录：

- 时间、姿态、baseline 姿态。
- 参考指令。
- 跟踪误差和误差微分。
- 角速度。
- 滑模面。
- 舵偏和 baseline 舵偏。
- PPO action。
- 参数增量和实际控制器参数。
- 马赫数、动压。
- 力矩误差。
- reward、raw reward、cost、relative reward。
- IAE、ITAE、overshoot。
- `done_reason`。

这部分应迁移到：

```text
simulation/recorder.py
```

建议定义：

```python
class TrajectoryRecorder:
    def reset(self) -> None:
        ...

    def record(self, snapshot: TrajectorySnapshot) -> None:
        ...

    def to_frame(self) -> pd.DataFrame:
        ...
```

### 7.2 episode metrics

episode 结束后聚合：

- 总 reward 和 raw reward。
- 平均 tracking error。
- 平均 moment error。
- 平均 control effort。
- baseline 对应指标。
- relative reward 和 relative improvement。
- IAE、ITAE、overshoot。
- success、diverged、terminated early。
- convergence time。
- done reason。
- abnormal 标记。

这部分应迁移到：

```text
simulation/metrics.py
```

### 7.3 abnormal episode 保存

当前异常 episode 保存路径形如：

```text
results_dir/abnormal_episodes/episode_xxxxx_trajectory.csv
```

异常判定包括：

- raw reward 过低。
- tracking error 过大。
- relative improvement 过差。
- `done_reason` 是 `numerical_stop`、`state_limit` 或 `allocator_failure`。

这部分应保留，但建议从环境中移到 recorder 或 metrics writer 中。

## 8. 配置设计

建议配置分层：

```python
@dataclass
class TimeConfig:
    dynamics_dt: float = 0.001
    control_dt: float = 0.005
    rl_dt: float = 0.05
    duration: float = 30.0


@dataclass
class ControlConfig:
    delta_limit_deg: float = 30.0
    alpha_ref_deg: float = 8.0
    beta_ref_deg: float = 0.0
    mu_ref_deg: float = 4.0


@dataclass
class PPOConfig:
    num_episodes: int = 12000
    max_rl_steps: int = 200
    rollout_steps: int = 4096
    batch_size: int = 256
    hidden_dim: int = 256
    gamma: float = 0.995
    gae_lambda: float = 0.97


@dataclass
class ExperimentPaths:
    model_dir: str = "models/ppo_allocation"
    results_dir: str = "results/ppo_allocation"
    eval_dir: str = "evaluation/ppo_allocation"
```

两个主实验可共享：

- `TimeConfig`
- `ControlConfig`
- `VehicleConfig`
- `OutputConfig`

PPO 实验额外拥有：

- `PPOConfig`
- `RewardConfig`
- `StateEncoderConfig`
- `ParameterAdapterConfig`

## 9. 两个入口的最终形态

### 9.1 普通滑模控制分配仿真

新入口：

```text
experiments/main_allocation_sim.py
```

顶层兼容入口：

```python
# main_CA.py
from experiments.main_allocation_sim import main

if __name__ == "__main__":
    main()
```

职责：

- 加载配置。
- 构建 vehicle、controller、allocator、runner。
- 运行完整仿真。
- 保存轨迹、指标和图像。

### 9.2 PPO 非端到端控制分配仿真

新入口：

```text
experiments/main_ppo_allocation.py
```

顶层兼容入口：

```python
# main_rl_ca.py
from experiments.main_ppo_allocation import main

if __name__ == "__main__":
    main()
```

职责：

- 加载训练或评估配置。
- 构建 `ControlAllocationEnv`。
- 构建 PPO agent。
- 执行 train/evaluate/both。
- 保存模型、训练曲线、评估结果和异常 episode 轨迹。

## 10. 分阶段迁移路线

### 阶段 0：新框架骨架

目标：建立新目录，不改变现有行为。

动作：

- 新建 `src/hsv_rl/`。
- 新建 `experiments/`。
- 新建基础配置 dataclass。
- 暂不移动核心逻辑。

验收：

- 旧 `main_CA.py` 能跑。
- 旧 `main_rl_ca.py` 能跑。
- `PPO_E2E` 不受影响。

### 阶段 1：解除基础层对 PPO 的依赖

目标：修复依赖方向。

动作：

- 将默认控制参数移到 `src/hsv_rl/control/config.py`。
- 修改 `HSV/Initial_Controller_State.py` 和 `PPO_SMC_CA/rl_controller_ca.py` 的 import。

验收：

- `HSV` 不再 import `PPO_SMC_CA`。
- 普通仿真和 PPO 训练逻辑不变。

### 阶段 2：迁移控制分配器和控制器

目标：让两个流程共享同一套控制器与控制分配器。

动作：

- `HSV/control_allocator.py` -> `src/hsv_rl/control/allocation.py`
- `PPO_SMC_CA/rl_controller_ca.py` 中的控制器核心 -> `src/hsv_rl/control/smc.py`
- 普通仿真使用默认 `ControllerParameters`。
- PPO 环境通过 `ParameterAdapter` 生成 `ControllerParameters`。

验收：

- 没有两份控制器核心逻辑。
- 修改滑模控制律只需要改一个位置。

### 阶段 3：迁移动力学和仿真 stepper

目标：统一普通仿真与 PPO 环境的推进逻辑。

动作：

- 迁移大气和气动模型。
- 迁移控制分配版本的动力学更新。
- 将 `h=0.001` 改为配置注入。
- 新建 `SimulationStepper`。

验收：

- 普通仿真和 PPO 环境都能调用同一套 stepper。
- 时间尺度由配置控制。

### 阶段 4：重写普通仿真入口

目标：让 `main_CA.py` 变成薄入口。

动作：

- 新建 `experiments/main_allocation_sim.py`。
- 使用 `SimulationRunner` 运行完整仿真。
- 使用统一 recorder 输出轨迹。

验收：

- 旧入口 `main_CA.py` 仍可运行。
- 新入口输出结果可与旧结果对比。

### 阶段 5：拆分 PPO 环境

目标：降低旧 `RLEnvironmentCA` 的复杂度。

动作：

- 抽出 `ParameterAdapter`。
- 抽出 `StateEncoder`。
- 抽出 `RewardModel`。
- 抽出 `TerminationMonitor` 或 safety checker。
- 抽出 `TrajectoryRecorder` 和 `MetricsWriter`。

验收：

- 新环境只保留 RL 协议逻辑。
- reward、state encoder、参数映射可单独测试。

### 阶段 6：迁移训练和评估

目标：让 `main_rl_ca.py` 变成薄入口。

动作：

- 新建 `rl/trainer.py`。
- 新建 `rl/evaluator.py`。
- 新建 `experiments/main_ppo_allocation.py`。
- 顶层 `main_rl_ca.py` 只转发到新入口。

验收：

- PPO 训练 smoke test 可运行。
- 评估可以加载已有模型。
- 训练输出、评估输出、异常 episode 输出保持可用。

## 11. 输出文件建议

普通仿真建议输出：

```text
results/allocation_sim/<run_name>/
  trajectory.csv
  summary.csv
  figures/
```

PPO 训练建议输出：

```text
results/ppo_allocation/<run_name>/
  training_data.csv
  training_summary.csv
  abnormal_episodes/
  figures/
```

PPO 评估建议输出：

```text
evaluation/ppo_allocation/<run_name>/
  evaluation_summary.csv
  detailed_trajectory.csv
  figures/
```

模型建议输出：

```text
models/ppo_allocation/<run_name>/
  actor.pt
  critic.pt
  best_actor.pt
  best_critic.pt
```

## 12. 优先级建议

推荐实施顺序：

1. 建立 `src/hsv_rl` 和 `experiments` 骨架。
2. 解除 `HSV -> PPO_SMC_CA` 的反向依赖。
3. 统一控制器参数和默认参数位置。
4. 迁移 `ControlAllocator`。
5. 迁移并统一滑模控制器核心。
6. 抽出 `SimulationStepper`。
7. 改造 `main_CA.py` 为薄入口。
8. 拆分 PPO 环境。
9. 改造 `main_rl_ca.py` 为薄入口。

最值得先做的一刀：

```text
把默认控制器参数和控制器核心从 PPO_SMC_CA 中抽出来，让普通滑模仿真和 PPO 非端到端仿真共享同一个 control 模块。
```

这样后续调控制律、调控制分配、调 PPO 参数时，不会再出现同一逻辑在两个地方不一致的问题。

## 13. 本轮不处理的内容

为了控制重构范围，本轮明确不处理：

- `PPO_E2E` 端到端环境、训练和评估。
- 原始非控制分配版本 `PPO_SMC` 的完整迁移。
- 大规模替换所有旧字段名。
- 一次性改写所有绘图函数。
- 引入新的训练算法。

这些内容可以在控制分配仿真框架稳定后，再按需要纳入。

## 14. 最终效果

重构完成后，项目会形成一个清晰结构：

```text
可复用框架：
  状态与参数
  大气与气动模型
  动力学积分
  滑模控制器
  控制分配器
  仿真 stepper/runner
  recorder 与 metrics
  PPO 环境适配
  PPO 训练与评估

当前实验：
  滑模控制分配仿真
  PPO 非端到端控制分配仿真
```

控制分配不再是散落在多个文件名和类名前缀里的标签，而是框架内的一等能力。普通仿真和 PPO 非端到端仿真都围绕同一套控制分配仿真核心构建。
