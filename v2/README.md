# 第四章 RPCD-LyDDPG V2

这是独立的第一版实现。代码不导入旧版 parkies，旧版入口和历史数据保留用于对照。当前使用示范园区，尚未按论文表 4-2 标定。小时和 15 分钟模式共用小时外生数据，后者按小时保持，不能充当真实的 15 分钟预测数据。

## 运行

在仓库根目录使用 Python 3.10+、NumPy 和 PyTorch。训练使用 CPU。

```bash
python -m pip install -e ".[dev]"
python -m v2 smoke
python -m v2 train --episodes 10 --seed 42
python -m v2 evaluate --seed 42
python -m v2 train --minutes 15 --episodes 10 --seed 42
python -m v2 evaluate --minutes 15 --seed 42
python -m v2 smoke --quota 0
python -m pytest v2/tests -q
```

默认在 runs/v2 保存按步长和种子命名的推理权重。不同配额使用不同的 `--path`，复评需指定相同的 `--minutes`、`--quota` 和路径。训练场景按种子递增，跳过验证日 1001–1003 和测试日 2001–2010。每 10 回合与最后一回合先按验证达标天数、再按成本选型。即使无合格候选也会保存研究用权重，须检查 validation.safe。

## 读代码的顺序

1. 从 [env.py](env.py) 的 reset 和 step 看完整一天。三个功率依次为 HVAC 实际用电、BES 净充电和 EV 净充电，单位 kW。储能正充负放，HVAC 负动作表示相对中性功率降低制冷。
2. [models](models) 各自给出最小、中性和最大功率。HVAC 反推未来温度可达区间，BES 日末恢复初值，EV 按三组到离站窗口分配，先满足刚性需求。模型使用制冷工况，车辆每日各接入一次。
3. [control](control) 从可再生富余、电价、碳因子、离站压力构成 RPCD。Actor 给出三个净动作，直接映射到设备区间。仅在竞争共享容量时按边际优先级削减可延后请求。安全层把功率投影到设备区间与总功率上限的交集，并抑制没有负荷承接的自愿放电。
4. [models/grid.py](models/grid.py) 统一结算购电、弃电、充放电磨损与日配额超额增量成本。奖励为归一化成本、四队列一步漂移、协调到安全动作的修正代价之和取负。队列表示压力，最终可行性按实际越界量判断。
5. [agents/ddpg.py](agents/ddpg.py) 学习三维预算，环境内部执行投影。首版无需参考策略、Safe-BC 或旧模型权重。[train.py](train.py) 和 [evaluate.py](evaluate.py) 共用逐日统计。

## 安全边界

给定日预测，先按中性轨迹估算逐时排放占比，再按剩余实际配额重分配。该方法是近似调度规则，未证明未来碳可行。若功率上限与设备下限冲突，保留设备下限并记录 cap_shortfall。该值包括分时预算冲突，最终按实际日排放与进线情况判断。越界日保留在统计中。日达标要求舒适偏差、BES 日末缺口、EV 离站缺口、碳超额与电网超限均不超过数值容差 1e-6。

可通过 `CampusEnv.reset(day=Day(...))` 传入自有数据。外生输入为长度 24 或 96 的 NumPy 数组，顺序和单位见 [data.py](data.py)。与第三章对接时需统一 MW/kW、吨/kg 及电碳核算边界。论文全套对比算法、消融、图表与第三章数据转换暂留后续迁移。
