# v2：第四章 RPCD-LyDDPG 实时调度（独立重写版）

15 分钟一步、每天 96 步的园区广义储能调度环境与实验层。三类广义储能资源
（HVAC / BES / EV）通过统一接口参与调节；Actor 输出的净预算经**边际协调**与
**安全投影**后执行，四类长期约束（HVAC 舒适、BES 终端恢复、EV 离站服务、碳预算）
由 Lyapunov 虚拟队列跟踪。

**实验状态：代码与链路已接通，论文结果待运行。** 目前仅完成单元测试，尚未运行论文实验；
`--demo` 产物来自合成数据，只用于验证出图链路，不是论文结果。

## 环境

Python 3.10+、NumPy、PyTorch；出图另需 matplotlib 与 Pillow。以下命令均在仓库根目录执行。

```bash
python -m pip install -e ".[dev,plot]"
python -m pytest v2/tests -q
```

## 快速开始

```bash
python -m v2 smoke                      # 三种固定动作跑全天（中性 / 全放 / 全充）
python -m v2 train --episodes 300 --seed 42
python -m v2 evaluate --seed 42 --path runs/v2/15min_s42.pt
python -m v2 figures --list             # 19 张图的图号登记表
python -m v2 figures --run-experiments  # 先跑图依赖的实验，再出表、出图
python -m v2 figures --demo             # 合成演示数据验证出图链路（不是论文结果）
```

- 训练：训练日从 3001 起随回合递增，验证日 1001–1003；每 10 回合与末回合按“达标日数 → 日均净成本”选型；无合格候选也会保存权重，须检查 `validation.safe`。默认权重路径 `runs/v2/15min_s{seed}.pt`；改过 `--quota` 时，复评须带相同 `--quota` 与 `--path`。
- 实验：`v2.experiments.list_experiments()` 打印清单，`run_experiments(keys=None, refresh=False)` 执行（如 `run_experiments(["A4b"])` 只跑指定项，依赖自动补齐；`refresh=True` 会清空策略权重/历史后重跑）。已有结果且自身与依赖表规格指纹都一致才跳过，记录在 `runs/v2/analysis/manifest.json`。
- 出图：`python -m v2 figures 4-03 4-04` 只出指定图号；`--run-experiments --refresh` 强制重跑图所依赖的实验。
- 产物：实验表 `runs/v2/analysis/tables/*.csv`；权重与训练历史 `runs/v2/analysis/checkpoints/policy_*.pt|json`；图 `figures/v2/_raw/`、双语图题 `figures/v2/captions/`。各根目录可用 `V2_*` 环境变量覆盖，见 [analysis/paths.py](analysis/paths.py)。

## 实验清单

18 个实验由 `experiments.py::EXPERIMENTS` 登记，19 张图（4-01 ~ 4-19）由 `analysis/figures.py::FIGURES` 登记，两者互相引用；改实验定义时同步 `SPEC_VERSION`。默认 300 回合；E1、E2 用单种子 42，其余用代表种子 2024；E7 固定测试日 2001。训练日 3001 起、验证日 1001–1003、测试日 2001–2010，三段互斥。

- 权重按 `(Config, Case, 算法, 种子, 回合数)` 指纹缓存；E2 与 E1 共用 [train.py](train.py) `train_agent` 的同一份 `history`。E6 的 M0–M3、A6b 的碳权重档位单独训练，其余场景实验零样本复用 E1 权重。
- `depends` 只控制先跑/先读表：A6b←E5；A4b、E9、A1、A2、A3、A3b、E10←E1。
- E7 的碳配额按时间均匀分摊（`quota * (t+1) / T`），不再读取已删除的 `env.remaining`。

| 编号 | 内容 | 方法 | 规模 | 表 → 图 |
|---|---|---|---|---|
| E1 | 方法性能对比 | 6 种 | 基准，10 个测试日 | main_performance → 4-03 |
| E2 | 训练收敛过程 | 4 种学习 | 验证日每 10 回合 | convergence → 4-04 |
| E3 | 泛化能力 | 6 种 | 12 个泛化场景 × 2 日 | generalization → 4-05 |
| E4 | 扰动鲁棒性 | 6 种 | 23 个扰动场景 × 3 日 | robustness → 4-06 |
| E5 | 压力边界 | RPCD | 21 个压力点（配额/EV/BES/舒适带） | pressure → 4-07 |
| E6 | 机制消融 | RPCD | M0–M3，逐级加队列/协调/安全 | mechanism_ablation → 4-08 |
| E6b | 资源消融 | RPCD | R0–R6，屏蔽 HVAC/BES/EV | resource_ablation → 4-09 |
| A5 | RPCD 信号消融 | RPCD | S0–S4，逐个屏蔽 4 类信号 | signal_ablation → 4-10 |
| A6b | 碳配额与碳队列 | RPCD | 复用 E5 配额 + 碳权重 0.5/1.0/1.5 | carbon_policy → 4-11 |
| E8 | 在线决策时间 | 6 种 | 3 个测试日单步耗时 | decision_time → 4-12 |
| E7 | 典型日轨迹 | RPCD | 测试日 2001 | typical_day → 4-01 / 4-02 |
| A4b | 设计空间 | RPCD | 16 个风光/EV/BES 配置点 | design_space → 4-13 |
| E9 | 四队列权重 | RPCD | 4 族 × 0.6–1.4，共 20 点 | queue_weights → 4-14 |
| A1 | HVAC 舒适带 | RPCD | C0–C3，宽度 1.0–1.6 倍 | hvac_variants → 4-15 |
| A2 | BES 容量与效率 | RPCD | 容量 0.5–1.5 倍；往返效率 0.88–0.98 | bes_sensitivity → 4-16 |
| A3 | EV 车队构成 | RPCD | T0–T4，五类构成 | ev_mix → 4-17 |
| A3b | EV 渗透率 | RPCD | 0.5–1.25 倍，4 档 | ev_penetration → 4-18 |
| E10 | 用户行为不确定性 | RPCD | 确定性 + EV/HVAC/联合各 20 组 | uncertainty → 4-19 |

表中 RPCD 即 RPCD-LyDDPG；各表即 `runs/v2/analysis/tables/<表名>.csv`。

## 参数开关

全局量在 `config.py::Config`（`quota`、`grid_limit`、碳价档位、成本与奖励权重）；单算例在
`config.py::Case`，默认值即基准算例。场景通过 `Scenario.case` / `Scenario.cfg` 覆写两者（如 E5 改 `quota`、E6 改 `drift_weight`）；`Case` 未知字段直接报错，不会被静默忽略。

| 字段 | 默认 | 说明 |
|---|---|---|
| `bes_capacity` / `bes_rating` | 1000 kWh / 300 kW | BES 容量与功率；SOC 上下限、初值与目标随容量等比缩放 |
| `bes_eta` | 0.95 | 单向效率，往返效率 = eta²；A2 扫描往返效率 0.88–0.98 |
| `ev_counts` | (120, 40, 20, 20) | 私家车 / 出租车 / 公交车 / 物流车数量 |
| `ev_target_delta` | (0, 0, 0, 0) | 各车型离站目标 SOC 偏移（比例）；E3、E4、E5 用 |
| `ev_v2g_scale` | 1.0 | 放电功率比例（V2G 意愿） |
| `hvac_band_scale` / `hvac_band_shift` | 1.0 / 0.0 | 舒适带宽度倍率 / 整体平移（°C） |
| `queue_weights` | (1, 1, 1, 1) | 四队列权重，顺序 HVAC / BES / EV / 碳 |
| `use_coordination` / `use_safety` | True / True | 边际协调器 / 安全投影（设备区间 + 进线 + 碳预算） |
| `behavior_seed` / `behavior_scale` | None / 0.0 | EV 行为随机种子与强度（0–1）；E10 用 0.35；HVAC 用舒适带平移代理 |

E6 用 `use_coordination` / `use_safety` 逐级消融：M0、M1 关；M2 只开协调；M3 全开。E1 中只有 RPCD-LyDDPG 打开两者。

## 读代码的顺序（照这个顺序读即可读完整个模型）

1. [config.py](config.py)：`Config` 全局参数、`Case` 单算例开关（设备参数、队列权重、协调/安全开关、行为随机化）。
2. [data.py](data.py)：一天的外生曲线（负荷、光伏、风电、气温、电价、碳强度）。
3. [env.py](env.py)：`CampusEnv` 是全流程主线，一步顺序为动作 → 协调 [control/coordination.py](control/coordination.py) → 安全投影 [control/safety.py](control/safety.py) → 结算 [models/grid.py](models/grid.py) → 设备推进 → 队列 [control/lyapunov.py](control/lyapunov.py) → 奖励。
4. [models/](models/)：三类资源的物理模型（HVAC 一阶 RC、BES、EV 车队）与碳预算预留。
5. [agents/](agents/)：DDPG / TD3 / SAC（同一接口，超参按论文表 4-2）。
6. [baselines.py](baselines.py)：Rule / MPC 两类无训练基线。
7. [train.py](train.py)：训练与验证选型（唯一训练入口）。
8. [evaluate.py](evaluate.py)：逐日评估与逐步轨迹。
9. [experiments.py](experiments.py)：实验清单（登记表驱动执行）→ 指标表 CSV。
10. [analysis/](analysis/)：指标口径 [metrics.py](analysis/metrics.py)、成图 [figures.py](analysis/figures.py)、版式 [style.py](analysis/style.py)、路径 [paths.py](analysis/paths.py)。

## 写法约定（对齐 IES_UNIFIED）

- 文件头写用途、关键公式与用法；正文用 `# %%` 分节并编号，主流程从上到下读。
- 单文件按“参数 → 构造 → 主流程 → 汇总”的顺序排；辅助函数放在后面。
- 方法、场景、指标列、图表号只在登记表里写一次；图与 `--demo` 数据从登记表派生。
- 一个函数只做一件事；只写不读的诊断字段不保留，需要的值走返回值。

## 对照方法

| 方法 | 类型 | 说明 |
|---|---|---|
| RPCD-LyDDPG | 学习 | 本文方法：DDPG 智能体 + 环境侧协调器 + 安全层 + Lyapunov 队列 |
| DDPG / TD3 / SAC | 学习 | 普通 DRL 基线：关闭协调器与安全层，只受设备自身区间约束 |
| Rule / MPC | 策略 | 无训练基线 |

所有方法走同一 `act(obs, explore=False) -> 3 维动作` 接口；非本文方法的 `Case` 均为 `use_coordination=False, use_safety=False`。

## 已知限制

- 外生数据是小时曲线展开的 15 分钟合成数据，不是真实预测序列。
- 系统边界为纯电（无热/气、CHP、P2G），与第三章的多能流模型尚未对齐，详见 [docs/V2建模差距诊断.md](../docs/V2建模差距诊断.md)。
- 用户行为不确定性是简化模型：EV 按 `behavior_seed` / `behavior_scale` 随机化接入/离开窗口、初始与目标 SOC；HVAC 行为随机用按种子平移舒适带（±0.6 °C）的代理，联合组两者同时启用。这不是完整的用户行为模型（E10 为 20 组种子、强度 0.35）。
- 实验状态：尚未运行论文实验，不能引用论文结果；仓库中的 `figures/v2/_demo/` 与 `runs/v2/analysis/demo/` 来自合成演示数据。
