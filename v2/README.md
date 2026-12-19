# 第四章 RPCD-LyDDPG V2

独立的第一版实现，不导入旧版 parkies；旧版入口与历史数据保留用于对照。
设备参数已按论文标定（见 [docs/V2参数标定.md](../docs/V2参数标定.md)）。
**只做 15 分钟调度（每天 96 步）**，1 小时路径已删除。
外生数据仍由小时曲线展开，**不能充当真实的 15 分钟预测数据**。

## 运行

在仓库根目录使用 Python 3.10+、NumPy 和 PyTorch。训练使用 CPU。

```bash
python -m pip install -e ".[dev]"
python -m v2 smoke                      # 三种固定动作的全天自检
python -m v2 train --episodes 10 --seed 42
python -m v2 evaluate --seed 42
python -m v2 smoke --quota 0            # 配额为 0 的边界情形
python -m pytest v2/tests -q
```

权重默认存到 `runs/v2/15min_s{seed}.pt`；不同配额要用不同 `--path`，复评须指定相同的 `--quota` 与路径。
训练场景按种子递增，跳过验证日 1001–1003 与测试日 2001–2010。
每 10 回合与最后一回合先按验证达标天数、再按成本选型；即使无合格候选也会保存权重，须检查 `validation.safe`。

## 读代码的顺序

1. [env.py](env.py) 的 `reset` 与 `step` 看完整一天。三个功率依次为 HVAC 实际用电、BES 净充电、EV 净充电（kW）。
   储能正充负放，HVAC 负动作表示相对中性功率降低制冷。
2. [models](models) 各自给出 `(low, mid, high)`。**mid 统一定义为"不做主动调节时的功率"**：
   HVAC 是保持舒适带中心所需功率，BES 是既不充也不放但满足最小恢复要求，EV 是离站前必须补足的部分。
   HVAC 反推未来温度可达区间，BES 日末恢复初值，EV 按到离站窗口分配并先满足刚性需求。
   接口契约写在 [models/__init__.py](models/__init__.py)。
3. [control](control)：RPCD 四信号（可再生富余、电价、碳强度、离站压力）与四类 Lyapunov 队列。
   Actor 给出三个净动作并直接映射到设备区间；协调器只在**容量冲突或方向冲突**时，按统一边际价值公式
   `M = W@rpcd + V@queues - cost` 升序削减可调部分——不把 Actor 的预算清零，也不改 Actor 给的方向。
   安全层把功率投影到设备区间与总功率上限的交集，并抑制没有负荷承接的自愿放电。
4. [models/carbon.py](models/carbon.py) 按"未来必要排放"预留碳预算；
   [models/grid.py](models/grid.py) 统一结算购电、弃电、磨损与超配额增量成本。
   奖励为归一化成本、四队列一步漂移、协调到安全动作的修正代价之和取负；队列只表示压力，
   最终可行性按实际越界量判断。
5. [agents](agents) 是 DDPG / TD3 / SAC，[baselines.py](baselines.py) 是 Rule / MPC / PureLyap，
   全部同接口（`act(obs, explore) -> 3 维动作`）。环境内部执行投影，Critic 学习提交给环境的预算。
   [train.py](train.py) 通过 `agent_cls` 参数让任意一种进入同一套验证日选型。

## 安全边界

给定日预测，**先从剩余配额中预留未来各时段的必要排放**（基础负荷 + HVAC 必要舒适 + EV 必要补能 +
BES 终端恢复，先用新能源抵扣），再限制本时段购电功率：

```
B_available = B_remain - E_necessary(t+1..T)
mu_t * P_grid * dt <= B_available
```

必要排放由影子设备沿最小必要功率推进得到，随实际设备状态滚动刷新。
若功率上限与设备下限冲突，保留设备下限并记录 `cap_shortfall`；越界日保留在统计中。
日达标要求舒适偏差、BES 日末缺口、EV 离站缺口、碳超额与电网超限均不超过容差 1e-6。

**注意**：论文规模下 EV 车队全放会超过新能源可消纳余量，产生反送电并被判为不可行
（`python -m v2 smoke` 的 release 策略即如此）。这是标定后的真实约束，不是缺陷。

## 数据与对接

可通过 `CampusEnv.reset(day=Day(...))` 传入自有数据；外生输入为长度 96 的 NumPy 数组，
顺序与单位见 [data.py](data.py)。与第三章对接时需统一 MW/kW、吨/kg 及电碳核算边界。

## 尚未迁移

- 15 分钟的真实外生数据（现在仍是小时曲线展开）
- 论文全套消融、图表与第三章数据转换（实验清单与绘图层见 [analysis](analysis)、[experiments.py](experiments.py)）
- 旧版 BES 控制层参数、HVAC 舒适带动态放宽与 ESOC 内部守卫（属控制结构，未引入）
