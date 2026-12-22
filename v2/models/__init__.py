"""v2/models/__init__.py
三类广义储能资源（HVAC、BES、EV）的统一接口：

    bounds(t)   -> (low, mid, high)   当前步最小、中性、最大功率（kW）
    features(t) -> tuple              观测中的归一化状态特征
    pressure(t) -> float              对应 Lyapunov 队列的无量纲压力
    step(t, p)  -> float              执行功率 p，返回该步约束缺口

约定：mid = 不做主动调节时的功率（Actor 动作为 0 时的请求）。
      low/high 相对 neutral 的余量就是可调部分。
"""
