"""EV 预算按物理余量分配。经济取舍由 Actor 负责，包络给出物理上限。"""


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def add_candidates(cand, envelope, budgets, states, must):
    """充侧按服务缺口、放侧按可放 SOC 余量排车型优先级。

    紧迫度只用控制状态里的物理/服务量（服务缺口 need、V2G 安全裕度），
    不带电价、碳与队列权重。排序键 = 紧迫度 × 剩余预算份额；同车型只执行
    先分到预算的方向（由 allocate 的互斥规则保证）。强制充电已由协调器预分配。
    """
    charge_share = float(budgets["ev_flex"]) / max(float(envelope.ev_flex_ch_max), 1e-9)
    discharge_share = float(budgets["ev_v2g"]) / max(float(envelope.ev_dis_max), 1e-9)
    for i, state in enumerate(states):
        if not state.available:
            continue
        cap = max(float(state.cap), 1.0)
        service_gap = _clip01(float(state.need) / cap)
        surplus = _clip01(float(state.v2g_margin) / cap)
        cand.add("ev", i, "ch", service_gap * charge_share,
                 min(float(budgets["ev_flex"]), envelope.ev_flex_ch_max_by_type[i]), "ev_flex")
        if must[i] <= 1e-9:
            cand.add("ev", i, "dis", surplus * discharge_share,
                     min(float(budgets["ev_v2g"]), envelope.ev_dis_max_by_type[i]), "ev_v2g")
