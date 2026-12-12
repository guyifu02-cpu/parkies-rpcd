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
        return 1.0 / (1.0 + __import__('numpy').exp(-z))

    def step(self, actions, subsidy, price, drive_energy, dt, mu=0.5):
        """Advance the heterogeneous EV fleet by one step.

        The discharge ceiling reserves this step's driving energy first, so the
        returned ``ed`` is the physically deliverable discharge power and the SOC
        never falls below ``soc_min`` because of the discharge itself.
        """
        ec_t=0.0; ed_t=0.0; soc_new=list(self.soc)
        ec_pt=[0.0]*self.n_types; ed_pt=[0.0]*self.n_types
        # drive_energy may be a scalar (legacy total) or a per-type vector.
        import numpy as _np
        _drive_arr = _np.asarray(drive_energy, dtype=float).reshape(-1)
        _drive_is_vector = _drive_arr.size >= self.n_types
        for i,t in enumerate(self.types):
            a=actions[i] if i<len(actions) else 0.0
            cur_soc=self.soc[i]; cap=t[1]*t[2]
            # 本步行驶能耗每个车型只算一次，且必须先于充/放分支扣除。
            _drive_i = float(_drive_arr[i]) if _drive_is_vector else float(_drive_arr[0])
            if cur_soc < t[7]*cap + 0.05 and a < 0: a=0.0
            if a >= 0:
                ec=min(abs(a)*t[3]*t[1], self.ch_max[i],
                       max((t[8]*cap-cur_soc)/(self.eta_ch*dt),0))
                ed=0.0
            else:
                # P0-6：放电上限预留本步行驶能耗，扣完 drive 后 SOC 仍不低于 soc_min。
                available = max(0.0, cur_soc - _drive_i - t[7]*cap)
                ed_r=min(abs(a)*t[4]*t[1], self.dis_max[i],
                         max(available*self.eta_dis/dt,0))
                w=self.sigmoid(t, price-0.38, cur_soc/max(cap,1), mu)
                w_s=1.0+t[12]*max(subsidy,0)/max(price,0.01) if hasattr(t[12], '__mul__') else 1.0
                ed=ed_r*max(0,min(1,w*w_s))
                ec=0.0
            sen=cur_soc+self.eta_ch*ec*dt-ed*dt/self.eta_dis-_drive_i
            soc_new[i]=max(t[7]*cap, min(t[8]*cap, sen))
            ec_pt[i]=ec; ed_pt[i]=ed; ec_t+=ec; ed_t+=ed
        self.soc=soc_new
        return __import__('numpy').array(soc_new), ec_t, ed_t, __import__('numpy').array(ec_pt), __import__('numpy').array(ed_pt)


"""Standard Park-IES 24h profiles for GES-RPCD-LyDDPG v7.2.

The profiles are intentionally transparent and parameterized for thesis
experiments.  `scenario_seed` controls small stochastic variations, while
`seed` is reserved for training randomness.
"""


def make_profiles(cfg):
    """make_profiles。
    
    """
    T = int(cfg.horizon)
    h = np.arange(T)
    n = int(cfg.n_buildings)
    rng = np.random.default_rng(cfg.scenario_seed if cfg.scenario_seed is not None else cfg.seed)

    # TOU price: valley -> flat -> peak -> flat/evening peak -> valley.
    price = np.full(T, 0.70, dtype=float)
    price[(h < 7)] = 0.38
    # ---- 计算 price[(h >= 10) &… ----
    price[(h >= 10) & (h < 15)] = 1.12
    price[(h >= 18) & (h < 21)] = 0.96
    # ---- 计算 price[(h >= 22)] ----
    price[(h >= 22)] = 0.42

    # PV profile, with scenario scaling for robustness experiments.
    pv_peak = float(cfg.pv_peak_kw)
    if not hasattr(cfg, 'pv_peak_kw') and hasattr(cfg, 'pv_scale'):
        pv_peak = 260.0 * float(getattr(cfg, 'pv_scale', 1.0))
    pv = np.maximum(0.0, np.sin((h - 6) / 12.0 * np.pi)) * pv_peak
    # mild cloud perturbation, deterministic under scenario_seed
    cloud = 1.0 - 0.06 * rng.random(T)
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
