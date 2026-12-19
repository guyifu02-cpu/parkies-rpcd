"""禁止反送电。弃电、磨损、购电、排放都按实际执行功率结算。"""


def settle(cfg, net, power, price, mu, cumulative, renewable):
    hvac, bes, ev = power
    exchange = net + hvac + bes + ev
    grid = max(exchange, 0.)
    curtail = min(renewable, max(-exchange, 0.))
    reverse = max(-exchange - curtail, 0.)
    emission = grid * mu * cfg.dt
    wear = (abs(bes) * cfg.bes_wear + max(ev, 0.) * cfg.ev_charge
            + max(-ev, 0.) * cfg.ev_discharge) * cfg.dt
    # 日配额之外的增量碳交易成本，不反复收取累计超额。
    excess = max(cumulative + emission - cfg.quota, 0.)
    carbon = cfg.carbon_price * (excess - max(cumulative - cfg.quota, 0.))
    cost = (grid * price + curtail * cfg.curtail_price) * cfg.dt + carbon + wear
    return dict(grid=grid, curtail=curtail, emission=emission, wear=wear, cost=cost,
                carbon_cost=carbon, carbon_excess=excess, reverse=reverse,
                grid_excess=max(grid - cfg.grid_limit, reverse))
