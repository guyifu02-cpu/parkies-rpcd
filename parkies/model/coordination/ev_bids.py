"""EV 预算按离站余量分配。经济取舍由策略负责，物理上限由包络提供。"""


def add_candidates(cand, envelope, budgets, states, must):
    """先满足紧迫车型的弹性补能，放电优先选择可用余量大的车型。

    同车型只执行先分到预算的方向。两方向的优先级都按申请比例加权，
    不额外创造预算。强制充电已由协调器预分配。
    """
    charge = budgets["ev_flex"] / max(envelope.ev_flex_ch_max, 1e-9)
    discharge = budgets["ev_v2g"] / max(envelope.ev_dis_max, 1e-9)
    for i, state in enumerate(states):
        if not state.available:
            continue
        slack = min(1., max(0., state.v2g_margin / max(state.cap, 1e-9)))
        cand.add("ev", i, "ch", charge * (2. - slack),
                 min(budgets["ev_flex"], envelope.ev_flex_ch_max_by_type[i]), "ev_flex")
        if must[i] <= 1e-9:
            cand.add("ev", i, "dis", discharge * (1. + slack),
                     min(budgets["ev_v2g"], envelope.ev_dis_max_by_type[i]), "ev_v2g")
