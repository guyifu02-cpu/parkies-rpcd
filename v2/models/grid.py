"""禁止反送电。弃电、磨损、购电、排放都按实际执行功率结算。

碳交易按论文三级阶梯累进计价（元），只对超出日配额的累计排放收费：

    B(e) = 0                                                    e <= 0
         = l1*e / 1000                                          0 < e <= L1
         = (l1*L1 + l2*(e - L1)) / 1000                         L1 < e <= L2
         = (l1*L1 + l2*(L2 - L1) + l3*(e - L2)) / 1000          e > L2

e 为超出日 quota 的累计排放（kg）；L1/L2 取 cfg.carbon_l1/carbon_l2（kg）；
l1/l2/l3 取 cfg.carbon_lambda1/2/3（元/t，除以 1000 换算为元/kg）。
每步只结算增量 B(e_after) - B(e_before)，不重复收取累计超额。
"""


def carbon_bill(excess, cfg):
    """论文三级阶梯累计碳交易成本（元）。excess 为超配额的累计排放 kg。"""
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
    exchange = net + hvac + bes + ev
    grid = max(exchange, 0.)
    curtail = min(renewable, max(-exchange, 0.))
    reverse = max(-exchange - curtail, 0.)
    emission = grid * mu * cfg.dt
    wear = (abs(bes) * cfg.bes_wear + max(ev, 0.) * cfg.ev_charge
            + max(-ev, 0.) * cfg.ev_discharge) * cfg.dt
    # 日配额之外的增量碳交易成本：三级阶梯累进，不反复收取累计超额。
    before = max(cumulative - cfg.quota, 0.)
    excess = max(cumulative + emission - cfg.quota, 0.)
    carbon = carbon_bill(excess, cfg) - carbon_bill(before, cfg)
    cost = (grid * price + curtail * cfg.curtail_price) * cfg.dt + carbon + wear
    return dict(grid=grid, curtail=curtail, emission=emission, wear=wear, cost=cost,
                carbon_cost=carbon, carbon_excess=excess, reverse=reverse,
                grid_excess=max(grid - cfg.grid_limit, reverse))
