# parkies — RPCD-LyDDPG

园区综合能源系统（Park IES）中 EV 车队有序充电调度的强化学习实现，论文第 4 章配套代码。

## 快速开始

    python main.py smoke                 # 30 秒自检：环境 + 规则基线
    python main.py list                  # 列出 16 个实验
    python main.py run E1                # 跑一个实验
    python main.py run E1 --episodes 10 --seeds 2024 --out runs
    python main.py all                   # 按顺序跑全部实验
    python main.py figures               # 生成论文图（只读 results/）

依赖：numpy、torch、scikit-learn；绘图另需 matplotlib、pandas。
本仓库按"在仓库根目录直接运行"设计，不需要安装。

## 目录

    main.py              CLI 入口
    params.py            实验全局参数（回合数、种子、方法清单）
    specs.py             场景与扫描规格定义
    experiments.py       16 个实验的声明与执行
    parkies/
      core/              数值工具（无内部依赖）
      model/             物理模型与 MDP
        config.py        配置：物理 / 控制 / 协议三组参数
        env.py           环境骨架：reset / _state / step
        phases.py        step 的 13 个阶段
        physics/         碳、设备、广义储能包络
        resources/       BES / EV / HVAC 资源模型
        coordination/    边际 GES 协调器与 RPCD 信号
        constraints/     Lyapunov 虚拟队列与 GSAOM 安全层
      agents/            DDPG(+safe-BC) / TD3 / SAC，统一接口
      metrics/           指标口径（schema）与计算
      framework/         io → policies → setup → evaluate → checkpoint → train
    plotting/code/       论文图（只读 results/）
    tools/               回归与静态检查工具
    tests/               不变量测试与黄金基线
    docs/参数手册.md     配置字段说明

## 核心机制

actor 输出 6 维资源级预算 → 边际 GES 协调器分配稀缺/富余功率 → UnifiedGSAOM
四道守卫（EV → BES → HVAC → 碳）兜底硬可行 → Lyapunov 队列给出长时约束压力 →
safe-BC 把整条后处理链蒸馏回 actor，critic 输入按实际执行动作重标记。

## 约定

- **可行性口径唯一**：`parkies/metrics/schema.py` 的 `FeasibilityThresholds` 是全库
  唯一阈值定义，指标计算与检查点选择共用。输出表里的 `OverallFeasible` 是
  唯一的"是否可行"列。
- **基线隔离**：非 Lyapunov 方法（ddpg / td3 / sac）不获得 RPCD 信号、队列影子价、
  可恢复性特征与长时服务投影器，只保留物理可行裁剪。
- **检查点选择**：默认 `validation_3seed`，在固定 3 个验证种子上按可行性优先评分
  取最优；最终指标回到训练同种子做确定性 rollout。

## 工具

    python tools/run_gates.py                 # 一键跑全部必跑门禁（任一不过即非零退出）
    python tools/run_gates.py --fast          # 只跑静态门禁（跳过 pytest 与回归探针）
    python tools/regression.py capture        # 捕获黄金基线
    python tools/regression.py verify         # 重跑并与基线比对

门禁分两层：**Tier 1 必跑**（能挡论文级错误、判定确定）——回归探针、pytest、
配置元数据与幽灵参数、配置读取纪律、指标列三方对齐、阶段流一致性、
BES 终端偏差口径、V2G 碳符号；**Tier 2 报告型**（判定含启发式，只供人工查看）——
`tools/check_dead_code.py`、`tools/structure_report.py`、`tools/find_duplicate_specs.py`。

## 测试

    python -m pytest tests -q

`tests/test_invariants.py` 覆盖结构不变量：观测维度、动作范围、算法接口统一、
可行性阈值单一来源、CSV 无重复列。`tests/golden/baseline.json` 是 6 个探针的
黄金基线，其中 `branch_matrix` 覆盖 27 组配置，用于在重构 model 层时发现
未预期路径上的行为变化。
