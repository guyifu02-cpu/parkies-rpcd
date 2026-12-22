"""v2/models/grid.py
电网结算：禁止反送电，按实际执行功率结算购电、弃电、磨损、排放与阶梯碳费。
    P_ex = net + P_HVAC + P_BES + P_EV
    P_grid = max(P_ex, 0)
    ΔE_CO2 = P_grid * mu * dt
三级阶梯碳费（只对超出日配额的累计排放 e 计费，元）：
    B(e) = l1*e/1000                                   e <= L1
         = (l1*L1 + l2*(e-L1))/1000                    L1 < e <= L2
         = (l1*L1 + l2*(L2-L1) + l3*(e-L2))/1000       e > L2
每步只收增量 B(e_after) - B(e_before)。
"""


def carbon_bill(excess, cfg):
    if excess <= 0.:
        return 0.
    l1, l2, l3 = cfg.carbon_lambda1, cfg.carbon_lambda2, cfg.carbon_lambda3
    L1, L2 = cfg.carbon_l1, cfg.carbon_l2
    if excess <= L1:
        return l1 * excess / 1000.
    if excess <= L2:
        return (l1 * L1 + l2 * (excess - L1)) / 1000.
    return (l1 * L1 + l2 * (L2 - L1) + l3 * (excess - L2)) / 1000.


def settle(cfg, net, power, price, mu, cumulative, renewable):
    hvac, bes, ev = power

    # 1) 功率平衡：购电、弃电、反送
    exchange = net + hvac + bes + ev
    grid = max(exchange, 0.)
    curtail = min(renewable, max(-exchange, 0.))
    reverse = max(-exchange - curtail, 0.)

    # 2) 排放与磨损
    emission = grid * mu * cfg.dt
    wear = (abs(bes) * cfg.bes_wear + max(ev, 0.) * cfg.ev_charge
            + max(-ev, 0.) * cfg.ev_discharge) * cfg.dt

    # 3) 碳费：只收本步新增的超额部分
    before = max(cumulative - cfg.quota, 0.)
    excess = max(cumulative + emission - cfg.quota, 0.)
    carbon = carbon_bill(excess, cfg) - carbon_bill(before, cfg)

    # 4) 本步总成本（元）
    cost = (grid * price + curtail * cfg.curtail_price) * cfg.dt + carbon + wear

    return dict(grid=grid, curtail=curtail, emission=emission, wear=wear, cost=cost,
                carbon_cost=carbon, carbon_excess=excess, reverse=reverse,
                grid_excess=max(grid - cfg.grid_limit, reverse))
