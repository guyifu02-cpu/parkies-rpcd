"""Extension models for park IES: EV, Carbon, and Wind Turbine."""
import numpy as np

class WindTurbine:
    def __init__(self, cfg):
        self.rated = cfg.wt_rated if hasattr(cfg, 'wt_rated') else 0
        self.cut_in = cfg.wt_cut_in if hasattr(cfg, 'wt_cut_in') else 3.0
        self.cut_out = cfg.wt_cut_out if hasattr(cfg, 'wt_cut_out') else 25.0
        self.rated_wind = cfg.wt_rated_wind if hasattr(cfg, 'wt_rated_wind') else 12.0
    def power(self, v):
        if v < self.cut_in or v >= self.cut_out: return 0.0
        if v < self.rated_wind: return self.rated * (v - self.cut_in) / (self.rated_wind - self.cut_in)
        return self.rated


class CarbonModel:
    def __init__(self, cfg):
        self.cfg = cfg
        self.quota_base = cfg.carbon_quota_base
        self.l1 = cfg.carbon_lambda1
        self.l2 = cfg.carbon_lambda2
        self.l3 = cfg.carbon_lambda3
        self.L1 = cfg.carbon_L1
        self.L2 = cfg.carbon_L2
        self.reward_price = cfg.carbon_reward_price
        self.mu_base = cfg.mu_base
        self.mu_pv = cfg.mu_pv_factor
        self.mu_wt = cfg.mu_wt_factor
        self.tax_rate = cfg.carbon_tax_rate / 1000.0
    def mu_grid(self, pv, wt, total_load):
        # Fallback legacy model.  In the environment normally uses an
        # external dynamic grid-carbon profile via env._grid_mu(t,...).
        # This fallback is retained for old ablation scripts.
        pv_frac = pv / (total_load + 1e-9)
        wt_frac = wt / (total_load + 1e-9)
        reduction = self.mu_pv * pv_frac + self.mu_wt * wt_frac
        return max(0.2, min(0.8, self.mu_base * (1.0 - reduction)))
    def carbon_tax(self, emission):
        # tax_rate 在构造时已由 元/吨 换算为 元/kg，此处直接相乘，不再除 1000。
        # 口径与 physics/carbon.py 的 carbon_tax_cost 及 phases.py 的 cc_tax 一致。
        return self.tax_rate * emission

    def carbon_cost(self, total_emission, n_buildings):
        quota = self.quota_base * n_buildings
        excess = total_emission - quota * 1.0
        if excess <= 0: return -self.reward_price * abs(excess) / 1000.0
        if excess <= self.L1: return self.l1 * excess / 1000.0
        if excess <= self.L2: return (self.l1*self.L1 + self.l2*(excess-self.L1)) / 1000.0
        # 第三档阶梯：与 carbon.py 的 _ladder_bill_by_excess 阶梯口径对齐
        # （第二档只计 L2-L1 区间，第三档只计 excess-L2 区间）。
        return (self.l1*self.L1 + self.l2*(self.L2-self.L1) + self.l3*(excess-self.L2)) / 1000.0

class HeterogeneousEVFleet:
    def __init__(self, cfg):
        types_data = cfg.ev_types
        self.n_types = len(types_data)
        self.types = types_data
        self.total_cap = sum(t[1] * t[2] for t in types_data)  # count * cap_per
        self.soc_init = [t[1] * t[2] * t[5] for t in types_data]  # count * cap_per * soc_init
        self.soc_ref = [t[1] * t[2] * t[6] for t in types_data]
        self.soc_min = [t[1] * t[2] * t[7] for t in types_data]
        self.soc_max = [t[1] * t[2] * t[8] for t in types_data]
        self.ch_max = [t[1] * t[3] for t in types_data]  # count * ch_max_per
        self.dis_max = [t[1] * t[4] for t in types_data]
        # 车型不变量：总容量 / 目标能量 / 下限能量。与时段无关，全天不变，
        # 统一在这里算一次，避免同一个物理量在多个阶段各写一遍算式
        # （历史上各阶段算式不一致，正是 P0-1「同一量两种口径」的根因）。
        self.cap_by_type = [max(t[1] * t[2], 1.0) for t in types_data]
        self.ref_kwh_by_type = [t[6] * self.cap_by_type[i] for i, t in enumerate(types_data)]
        self.min_kwh_by_type = [t[7] * self.cap_by_type[i] for i, t in enumerate(types_data)]
        # EV 充/放电效率：论文表 3-2 取 0.92/0.92，默认值与配置字段一致。
        self.eta_ch = float(cfg.ev_eta_ch)
        self.eta_dis = float(cfg.ev_eta_dis)
        self.deg_cost = 0.15
        self.soc = list(self.soc_init)

    def sigmoid(self, t, price_diff, soc_r, mu=0.5):
        # V2G 放电意愿的碳项：碳因子 mu 越高（电网越脏）越愿意放电，
        # 把电送回高碳时段，方向与 BES 侧口径一致（高碳惩罚充电、鼓励放电），
        # 也与 V2G 碳信用 r_ev_carbon 正比于 mu 一致。
        # 原式 (0.5 - mu) 方向相反：碳越干净越放电，与“低碳引导 V2G”相悖。
        z = t[9] * price_diff + t[10] * soc_r + t[11] + t[13] * (mu - 0.5)
        return 1.0 / (1.0 + np.exp(-z))

    def step(self, actions, subsidy, price, drive_energy, dt, mu=0.5):
        result = self.preview(actions, subsidy, price, drive_energy, dt, mu, self.soc)
        self.soc = result[0].tolist()
        return result

    def power_limits(self, i, soc, drive, dt):
        """物理功率上限。充电受当前 SOC 限制，放电先预留本步行驶能量。"""
        room = max(0., self.soc_max[i] - soc)
        surplus = max(0., soc - drive - self.soc_min[i])
        charge = min(self.ch_max[i], room / (self.eta_ch * dt))
        discharge = min(self.dis_max[i], surplus * self.eta_dis / dt)
        if soc < self.soc_min[i] + 0.05:
            discharge = 0.
        return charge, discharge

    def preview(self, actions, subsidy, price, drive_energy, dt, mu, soc):
        """按车型计算下一步电量与实际充放电功率，不改写车队状态。"""
        drive = np.asarray(drive_energy, dtype=float).reshape(-1)
        if drive.size == 1:
            drive = np.full(self.n_types, drive[0])
        if drive.size != self.n_types or len(actions) != self.n_types or len(soc) != self.n_types:
            raise ValueError("EV actions, SOC and driving energy must match the fleet")
        charge = np.zeros(self.n_types)
        discharge = np.zeros(self.n_types)
        next_soc = np.zeros(self.n_types)
        for i, typ in enumerate(self.types):
            ch_max, dis_max = self.power_limits(i, soc[i], drive[i], dt)
            if actions[i] >= 0:
                charge[i] = min(actions[i] * self.ch_max[i], ch_max)
            else:
                request = min(-actions[i] * self.dis_max[i], dis_max)
                willingness = self.sigmoid(typ, price - 0.38, soc[i] / self.cap_by_type[i], mu)
                incentive = 1.0 + typ[12] * max(subsidy, 0.) / max(price, 0.01)
                discharge[i] = request * max(0., min(1., willingness * incentive))
            energy = soc[i] + self.eta_ch * charge[i] * dt - discharge[i] * dt / self.eta_dis - drive[i]
            next_soc[i] = max(self.soc_min[i], min(self.soc_max[i], energy))
        return next_soc, float(charge.sum()), float(discharge.sum()), charge, discharge


def make_profiles(cfg):
    """构造电价、可再生能源和负荷曲线。场景种子与训练种子可独立指定。"""
    T = int(cfg.horizon)
    # 小时合成源荷采用零阶保持，两种分辨率同一场景的日能量相同。
    h = np.arange(T) // round(1 / cfg.dt)
    n = int(cfg.n_buildings)
    rng = np.random.default_rng(cfg.scenario_seed if cfg.scenario_seed is not None else cfg.seed)

    # TOU price: valley -> flat -> peak -> flat/evening peak -> valley.
    price = np.full(T, 0.70, dtype=float)
    price[(h < 7)] = 0.38
    price[(h >= 10) & (h < 15)] = 1.12
    price[(h >= 18) & (h < 21)] = 0.96
    # ---- 计算 price[(h >= 22)] ----
    price[(h >= 22)] = 0.42

    # PV profile, with scenario scaling for robustness experiments.
    pv_peak = float(cfg.pv_peak_kw)
    pv = np.maximum(0.0, np.sin((h - 6) / 12.0 * np.pi)) * pv_peak
    # mild cloud perturbation, deterministic under scenario_seed
    cloud = 1.0 - 0.06 * rng.random(24)[h]
    pv = pv * cloud
    scen = str(cfg.scenario_name).lower()
    if 'high_renewable' in scen or 'high_res' in scen:
        pv *= 1.35
    if 'low_renewable' in scen or 'cloudy' in scen or 'low_res' in scen:
        pv *= 0.60

    # Base load: campus load around 600-950 kW for 10 buildings.
    base_scale = float(cfg.base_load_scale)
    shape = 1.0 + 0.22 * np.maximum(0.0, np.sin((h - 7) / 14.0 * np.pi)) + 0.10 * ((h >= 18) & (h < 21))
    if 'high_load' in scen:
        shape *= 1.20
    base_per_building = 62.0 * base_scale * shape
    # small building heterogeneity
    building_factor = np.linspace(0.92, 1.08, n).reshape(n, 1)
    base = building_factor @ base_per_building.reshape(1, T)

    # Outdoor temperature and internal heat gains.
    tout = 28.0 + 6.0 * np.sin((h - 8) / 24.0 * 2.0 * np.pi) + float(cfg.hot_day_delta)
    if 'high_temperature' in scen or 'hot' in scen:
        tout += 3.0
    internal = np.vstack([np.where((h >= 8) & (h < 18), 1.0, 0.25) for _ in range(n)]) * float(cfg.internal_gain_scale)
    work = ((h >= 8) & (h < 18)).astype(float)
    return dict(price=price[:T], pv=pv[:T], base=base[:, :T], internal=internal[:, :T], tout=tout[:T], work=work[:T])
