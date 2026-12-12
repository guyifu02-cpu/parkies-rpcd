import numpy as np
from parkies.model import phases
from parkies.model.physics.devices import make_profiles
from parkies.model.physics.devices import WindTurbine, CarbonModel, HeterogeneousEVFleet
from parkies.model.resources.ev import EVController
from parkies.model.physics.carbon import CarbonLoadController
from parkies.model.physics.envelope import GeneralizedStorageMetrics
from parkies.model.physics.envelope import GeneralizedStorageEnvelope
from parkies.model.physics.carbon import CarbonLedger
from parkies.model.constraints.safety import UnifiedGSAOM
from parkies.model.constraints.queues import QUEUE_OBS_NORM as _QN, LyapunovQueues
from parkies.model.resources import ev as _ev_res
from parkies.model.resources import hvac as _hvac_res
from parkies.core.numeric import vec_str
from parkies.core.diagnostics import note_failure

class ParkIESEnv:
    """Park IES environment with Lyapunov-guided DDPG for staged GES coordination.

    P0 default: HVAC-BES generalized storage + electric-carbon coupling.
    EV blocks are disabled unless cfg.ev_enabled=True.
    """
    def __init__(self, cfg):
        """环境初始化：构建配置、物理设备（风机/BES/EV 车队/碳模型）、虚拟队列与各类诊断计数器。

        """
        # ---- 1. 保存配置 ----
        self.cfg = cfg
        # ---- 扩展：用户热舒适偏好随机化（opt-in；默认关闭） ----
        # 不同用户/楼栋的舒适区间存在个性化差异：对上下限做小幅正态扰动。
        # 依据专家意见：原模型假设舒适区间固定，未刻画用户偏好的随机性。
        _pref_sig = float(getattr(cfg, "hvac_pref_sigma", 0.0) or 0.0)
        if _pref_sig > 0.0:
            _hb = getattr(cfg, "behavior_seed", None)
            _hbase = int(_hb) if _hb is not None else int(
                cfg.scenario_seed or cfg.seed
            )
            _hrng = np.random.default_rng(_hbase * 104729 + 7)

            def _band_shift(_lo, _hi):
                # 每栋楼抽一个偏好偏移，舒适带整体平移、带宽不变
                _lo = np.asarray(_lo, dtype=float)
                _hi = np.asarray(_hi, dtype=float)
                _n = min(len(_lo), len(_hi))
                _d = np.array([
                    float(np.clip(_hrng.normal(0.0, _pref_sig),
                                  -3.0 * _pref_sig, 3.0 * _pref_sig))
                    for _ in range(_n)
                ])
                return _lo[:_n] + _d, _hi[:_n] + _d

            _mw, _Mw = _band_shift(cfg.temp_min_work, cfg.temp_max_work)
            _mo, _Mo = _band_shift(cfg.temp_min_off, cfg.temp_max_off)
            cfg.temp_min_work, cfg.temp_max_work = _mw, _Mw
            cfg.temp_min_off, cfg.temp_max_off = _mo, _Mo
        # ---- 2. 生成当日曲线（风光荷价/工况） ----
        self.data = make_profiles(cfg)
        # ---- 3. 物理设备与控制器 ----
        self.wt = WindTurbine(cfg)
        self.ev = HeterogeneousEVFleet(cfg)
        self.ev_ctrl = EVController(cfg)
        self.carbon_load = CarbonLoadController(cfg)
        self.ges = GeneralizedStorageMetrics(cfg)
        self.queues = LyapunovQueues(cfg)
        self.ges_env = GeneralizedStorageEnvelope(cfg)
        self.carbon_ledger = CarbonLedger(cfg)
        self.carbon = CarbonModel(cfg)
        self.gsaom = UnifiedGSAOM(self)
        T = cfg.horizon; t = np.arange(T)
        rng = np.random.default_rng(cfg.scenario_seed if cfg.scenario_seed is not None else cfg.seed)
        ws = rng.weibull(2.0, size=T) * 6.8
        self.wt_power = np.array([self.wt.power(v) for v in ws])
        scen = str(cfg.scenario_name).lower()
        if "high_renewable" in scen or "high_res" in scen:
            self.wt_power = self.wt_power * 1.30
        elif "low_renewable" in scen or "cloudy" in scen or "low_res" in scen:
            self.wt_power = self.wt_power * 0.60
        self.wt_power = np.clip(self.wt_power, 0.0, max(float(cfg.wt_rated), 1.0))
        self.mu_grid_profile = self._make_external_mu_profile(T)
        # Type-specific driving energy.  The old code stored a single total
        # driving profile and subtracted it from every EV type, effectively
        # counting the same trip demand multiple times.  PCD-LyDDPG uses a
        # per-type drive profile consistent with heterogeneous EV behavior.
        self.ev_drive_by_type = np.zeros((self.ev.n_types, T), dtype=float)
        for _i, _typ in enumerate(self.ev.types):
            _name = str(_typ[0]).lower(); _cap = float(_typ[1]) * float(_typ[2])
            if "private" in _name:
                self.ev_drive_by_type[_i, (t>=7)&(t<9)] = 0.080 * _cap
                self.ev_drive_by_type[_i, (t>=17)&(t<19)] = 0.070 * _cap
            elif "taxi" in _name:
                self.ev_drive_by_type[_i, (t>=8)&(t<11)] = 0.045 * _cap
                self.ev_drive_by_type[_i, (t>=14)&(t<18)] = 0.060 * _cap
            elif "bus" in _name:
                self.ev_drive_by_type[_i, (t>=6)&(t<9)] = 0.035 * _cap
                self.ev_drive_by_type[_i, (t>=16)&(t<20)] = 0.045 * _cap
            else:  # logistics / other fleets
                self.ev_drive_by_type[_i, (t>=7)&(t<11)] = 0.060 * _cap
                self.ev_drive_by_type[_i, (t>=15)&(t<17)] = 0.040 * _cap
        self.ev_drive = self.ev_drive_by_type.sum(axis=0)
        self.ev_avail = np.zeros((self.ev.n_types, T), dtype=bool)
        if self.ev.n_types > 0:
            # Default plug-in windows for the four original heterogeneous EV types.
            for _t in range(T):
                if self.ev.n_types > 0:
                    self.ev_avail[0, _t] = (_t>=20 or _t<7) or (_t>=9 and _t<17)
                if self.ev.n_types > 1:
                    self.ev_avail[1, _t] = (_t>=11 and _t<13)
                if self.ev.n_types > 2:
                    self.ev_avail[2, _t] = (_t>=22 or _t<5) or (_t>=10 and _t<14)
                if self.ev.n_types > 3:
                    self.ev_avail[3, _t] = (_t>=18 or _t<8)
                for _i in range(4, self.ev.n_types):
                    self.ev_avail[_i, _t] = True

        # ---- 扩展：EV 出行链三联参数蒙特卡洛（opt-in；默认关闭，不影响原有结果） ----
        # 依据文献（杨哲/钱学尧）：EV 行为不确定性由三个随机参数刻画
        #   ① 起始充电时刻（到达/离开窗口偏移）
        #   ② 初始 SOC
        #   ③ 日行驶里程（决定日行驶能耗）
        if bool(cfg.ev_stochastic) and self.ev.n_types > 0:
            _beh = getattr(cfg, "behavior_seed", None)
            _base_seed = int(_beh) if _beh is not None else int(
                cfg.scenario_seed or cfg.seed
            )
            _srng = np.random.default_rng(_base_seed * 7919 + 13)
            _sig = float(cfg.ev_arrival_sigma)
            _p_no = float(cfg.ev_no_trip_prob)
            _p_early = float(cfg.ev_early_return_prob)
            _soc_sig = float(cfg.ev_soc_sigma)
            # 日行驶里程：按「相对基准的比例」扰动（ev_mileage_sigma），
            # sigma=0 表示需求总量完全不扰动，只做时序重排
            _sig_mile = float(getattr(cfg, "ev_mileage_sigma", 0.0))
            for _i, _typ in enumerate(self.ev.types):
                _name = str(_typ[0]).lower()
                # ① 起始充电时刻：到达/离开窗口整体偏移（正态，小时）
                _shift = int(round(_srng.normal(0.0, _sig)))
                if _shift:
                    # 可用窗口与行驶能耗曲线必须同步平移：
                    # 晚归的车同样晚走，否则会出现"可用却在行驶"的不一致。
                    self.ev_avail[_i] = np.roll(self.ev_avail[_i], _shift)
                    self.ev_drive_by_type[_i, :] = np.roll(
                        self.ev_drive_by_type[_i, :], _shift
                    )
                # ①' 当日不出车 / 提前返场
                _u = float(_srng.random())
                if _u < _p_no:
                    self.ev_avail[_i] = np.ones(self.ev_avail.shape[1], dtype=bool)
                elif _u < _p_no + _p_early:
                    self.ev_avail[_i] = self.ev_avail[_i] | np.ones(
                        self.ev_avail.shape[1], dtype=bool
                    )
                # ③ 日行驶里程 → 按比例缩放日行驶能耗（仅小幅波动，保持需求总量近似守恒）
                if _sig_mile > 0:
                    _lo, _hi = 1.0 - 3.0 * _sig_mile, 1.0 + 3.0 * _sig_mile
                    _ratio = float(np.clip(1.0 + _srng.normal(0.0, _sig_mile), _lo, _hi))
                else:
                    _ratio = 1.0
                if _ratio != 1.0:
                    self.ev_drive_by_type[_i, :] *= _ratio
            # ② 初始 SOC（围绕基准值做截断正态扰动）；
            #    若车型带 trip-chain 基准 SOC，则在其附近按 Beta 形状重新抽样
            try:
                # soc_init 存的是各车型的初始电量（kWh），不是 0~1 比例：
                # 按车型容量 (count x capacity) 的 [5%, 98%] 区间裁剪
                _soc0 = list(getattr(self.ev, "soc_init", []))
                _caps = [float(tp[1]) * float(tp[2]) for tp in self.ev.types]
                self.ev.soc_init = [
                    float(np.clip(float(s0) * (1.0 + _srng.normal(0.0, _soc_sig)),
                                  0.05 * c, 0.98 * c))
                    for s0, c in zip(_soc0, _caps)
                ]
            except Exception:
                note_failure(self, "model.env.__init__")
                pass
            # 日行驶能耗汇总同步更新（保持与 ev_drive 一致）
            self.ev_drive = self.ev_drive_by_type.sum(axis=0)
        from sklearn.cluster import KMeans
        self.use_clusters = hasattr(cfg,"n_clusters") and 0 < cfg.n_clusters < cfg.n_buildings
        if self.use_clusters:
            feat = np.column_stack([cfg.thermal_a, cfg.hvac_b, cfg.internal_gain_b])
            km = KMeans(n_clusters=cfg.n_clusters, random_state=cfg.seed, n_init=5)
            self.cl = km.fit_predict(feat)
        else:
            self.cl = np.arange(cfg.n_buildings)
        self.reset()

    def _make_external_mu_profile(self, T: int):
        """External dynamic grid carbon factor profile.

        Local PV/WT already reduce grid import in the power balance.  Therefore
        v7.2 uses an exogenous grid-carbon signal instead of reducing mu again
        with local PV/WT, avoiding double carbon-counting.
        """
        cfg = self.cfg
        h = np.arange(T)
        base = float(cfg.external_mu_base)
        mu = np.full(T, base, dtype=float)
        # midday cleaner grid, evening and morning higher-carbon system.
        mu += 0.08 * np.exp(-((h - 8.0) / 2.4) ** 2)
        mu += 0.18 * np.exp(-((h - 19.0) / 2.8) ** 2)
        mu -= 0.11 * np.exp(-((h - 13.0) / 3.0) ** 2)
        scen = str(cfg.scenario_name).lower()
        if "high_carbon" in scen or "carbon_spike" in scen:
            mu += 0.10 * np.exp(-((h - 14.0) / 3.0) ** 2)
        lo = float(cfg.external_mu_min)
        hi = float(cfg.external_mu_max)
        return np.clip(mu, lo, hi)

    def _grid_mu(self, t: int, pv: float, wt: float, total_load: float) -> float:
        if bool(self.cfg.use_external_carbon_factor) and hasattr(self, "mu_grid_profile"):
            return float(self.mu_grid_profile[min(int(t), len(self.mu_grid_profile) - 1)])
        return float(self.carbon.mu_grid(pv, wt, total_load))










    # HVAC / EV / BES / 协调的资源逻辑在 parkies/model/resources/*.py 与
    # coordination/marginal.py，调用点一律显式写 _hvac_res.fn(self, ...) 等。

    def reset(self):
        """重置环境到当日初始状态（SOC/温度/队列/累计量清零），返回初始观测。

        """
        cfg = self.cfg
        # ---- 1. 时间与物理状态复位 ----
        self.t = 0
        self.temp = cfg.temp_init.copy()
        self.soc = float(cfg.bes_soc_init)
        self.soc_ev = list(self.ev.soc_init)
        self.ev.soc = list(self.ev.soc_init)
        self.peak_grid = 0.0
        self.prev_grid_buy = 0.0
        self.cum_emission = 0.0
        self.cum_carbon_quota = 0.0
        self.cum_ev_dis = 0.0
        self.cum_ev_ch = 0.0
        # ---- 2. 虚拟队列复位（实现在 queues.py）----
        self.queues.reset(
            n_clusters=cfg.n_clusters if self.use_clusters else cfg.n_buildings,
            n_ev_types=self.ev.n_types)
        self.prev_action = np.zeros(cfg.action_dim, dtype=float)
        # EV green bank for carbon credit tracking
        self.ev_green_bank = [0.0]*self.ev.n_types
        # BES tracking
        self.bes_soc_init = cfg.bes_soc_init
        self.bes_mu_bank = float(cfg.storage_carbon_init)
        self.ev_mu_bank = [float(cfg.storage_carbon_init) for _ in range(self.ev.n_types)]
        self.hvac_virtual_charge_cum = 0.0
        self.hvac_virtual_discharge_cum = 0.0
        self.hvac_carbon_shift_cum = 0.0
        self.bes_avoided_emission_cum = 0.0
        self.ev_avoided_emission_cum = 0.0
        self.ev_low_carbon_charge_cum = 0.0
        self.ev_charge_energy_cum_for_ratio = 0.0
        self.ev_high_carbon_discharge_cum = 0.0
        self.ev_discharge_energy_cum_for_ratio = 0.0
        self.bes_soc_min_reached = cfg.bes_soc_init
        self.bes_soc_end = cfg.bes_soc_init
        # EV tracking
        self.ev_soc_end = list(self.ev.soc_init)
        self.ev_soc_min_reached = list(self.ev.soc_init)
        self.ev_departure_gap = 0.0
        self.ev_departure_events = 0
        # EV audit diagnostics: keep per-type departure service gaps
        # so we can identify which EV class creates a fixed terminal gap (e.g., 112 kWh).
        self.ev_departure_gap_by_type = [0.0] * self.ev.n_types
        self.ev_departure_events_by_type = [0] * self.ev.n_types
        # Light recovery debt from previous V2G discharge.
        # This is used only as a charging marginal-value signal, not as a hard
        # constraint, so it will not force charging in unsafe/expensive periods.
        self.ev_v2g_recovery_debt = [0.0] * self.ev.n_types
        return self._state()




    def _grid_import_cap(self, t: int) -> float:
        cap = float(self.cfg.grid_contract_cap)
        if t >= 21:
            cap = min(cap, float(self.cfg.late_window_grid_cap))
        return float(cap)


    def _scenario_state_features(self, t: int) -> list[float]:
        """Compact source-load-HVAC-EV descriptors for universal E3 training."""
        cfg = self.cfg
        k = int(max(0, min(int(t), int(cfg.horizon) - 1)))
        base = float(self.data["base"][:, k].sum())
        pv = float(self.data["pv"][k])
        wt = float(self.wt_power[k])
        hvac = float(_hvac_res._hvac_neutral_baseline_sum(self, k))
        ev_states = self.ev_ctrl.all_states(self, k)
        ev_must = 0.0
        ev_v2g = 0.0
        ev_gap = 0.0
        ev_cap = 0.0
        for st in ev_states:
            ev_cap += max(st.cap, 1.0)
            ev_gap += max(0.0, st.service_deficit)
            ev_v2g += max(0.0, st.v2g_margin)
            if st.available and st.urgent_deficit > 1e-9:
                ev_must += min(st.p_ch, st.urgent_deficit / max(self.ev.eta_ch * cfg.dt, 1e-6))
        load_ref = max(base + hvac + ev_must, 1.0)
        grid_cap = max(self._grid_import_cap(k), 1.0)
        return [
            (pv + wt) / load_ref,
            _ev_res._ev_grid_headroom(self, k) / grid_cap,
            hvac / grid_cap,
            ev_must / grid_cap,
            ev_gap / max(ev_cap, 1.0),
            ev_v2g / max(ev_cap, 1.0),
        ]










    def _coord_signal(self, signal) -> dict:
        """RPCD 标量归一化（实现见 coordination/rpcd.py）。"""
        from parkies.model.coordination.signals import normalize
        return normalize(signal)

    def _queue_shadow_prices(self) -> dict:
        """四类核心队列的归一化影子价格（实现见 queues.py）。"""
        return self.queues.shadow_prices()




    def _baseline_basic_state(self):
        """Basic physical observation for strict DRL baselines.

        This vector intentionally excludes the proposed RPCD/Lyapunov features:
        carbon-load signal state_features, generalized-storage ESOC features,
        virtual queues, scenario labels, EV recoverability/deadline pressure and
        queue backlog features.  It keeps only directly measurable plant states
        and exogenous signals so DDPG/TD3/SAC are compared as raw DRL + physical
        safety clipping baselines.

        """
        t = min(self.t, self.cfg.horizon - 1); d = self.data; cfg = self.cfg
        nq = cfg.n_clusters if self.use_clusters else cfg.n_buildings
        ct = np.zeros(nq)
        # ---- ① 遍历 range(nq) ----
        for i in range(nq):
            m = self.cl == i
            ct[i] = self.temp[m].mean() if m.sum() > 0 else self.temp[i % len(self.temp)]
        _mu_state = self._grid_mu(t, d["pv"][t], self.wt_power[t], d["base"][:, t].sum() + 1)
        arr = [
            np.sin(2 * np.pi * self.t / 24),
            np.cos(2 * np.pi * self.t / 24),
            d["price"][t] / 1.2,
            d["pv"][t] / 300,
            self.wt_power[t] / max(self.wt.rated, 1),
            (d["tout"][t] - 25) / 10,
            d["base"][:, t].sum() / 250,
            _mu_state / 0.8,
        ]
        # Physical HVAC state only: current cluster/building temperatures.
        arr += list((ct - 24.5) / 6)
        # Physical BES state only.
        arr += [(self.soc - cfg.bes_soc_ref) / max(cfg.soc_scale, 1)]
        # Physical EV state only: SOC ratio, current plug-in availability and
        # charge/discharge power-to-capacity ratios.  No future-recovery,
        # deadline-deficit, laxity or service-pressure features are exposed.
        # ---- ① 遍历 enumerate(self.soc_ev) ----
        for i, s_ev in enumerate(self.soc_ev):
            if i >= len(getattr(self.ev, "types", ()) or ()): continue
            typ = self.ev.types[i]
            cap = max(float(typ[1]) * float(typ[2]), 1.0)
            p_ch = max(float(typ[3]) * float(typ[1]), 1e-6)
            p_dis = max(float(typ[4]) * float(typ[1]), 1e-6)
            avail = 1.0
            if hasattr(self, "ev_avail") and i < self.ev_avail.shape[0] and t < self.ev_avail.shape[1]:
                avail = 1.0 if bool(self.ev_avail[i, t]) else 0.0
            arr += [float(s_ev) / cap, avail, p_ch / cap, p_dis / cap]
        # ---- 返回结果 ----
        return np.asarray(arr, dtype=np.float32)

    def _state(self):
        """构造策略网络使用的观测向量（负荷/价格/队列/SOC/时间编码等）。

        """
        t = min(self.t, self.cfg.horizon-1); d = self.data; cfg = self.cfg
        # ---- 1. 舒适队列状态 ----
        if ((not bool(cfg.lyapunov_enabled))
                and bool(cfg.baseline_basic_state)):
            return self._baseline_basic_state()
        nq = cfg.n_clusters if self.use_clusters else cfg.n_buildings
        ct = np.zeros(nq)
        # ---- ① 遍历 range(nq) ----
        for i in range(nq):
            m = self.cl == i
            ct[i] = self.temp[m].mean() if m.sum()>0 else self.temp[i%len(self.temp)]
        _mu_state = self._grid_mu(t, d["pv"][t], self.wt_power[t], d["base"][:, t].sum()+1)
        # ---- 2. 时间编码与外部信号 ----
        arr = [np.sin(2*np.pi*self.t/24), np.cos(2*np.pi*self.t/24),
               d["price"][t]/1.2, d["pv"][t]/300, self.wt_power[t]/max(self.wt.rated,1),
               (d["tout"][t]-25)/10, d["base"][:,t].sum()/250,
               _mu_state/0.8]
        # Carbon-load signal features: dynamic carbon factor should guide flexible
        # load shifting, but should not appear as several duplicated reward terms.
        try:
            _sig_state = self.carbon_load.signal(
                self, t, price=float(d["price"][t]), mu=float(_mu_state),
                base_load=float(d["base"][:, t].sum()),
                hvac_load=(_hvac_res._hvac_neutral_baseline_sum(self, t) if bool(cfg.hvac_base_in_renewable_signal) else 0.0),
                renewable=float(d["pv"][t] + self.wt_power[t]),
                ev_must_charge=(_ev_res._ev_must_charge_power(self, t) if bool(cfg.ev_must_charge_in_renewable_signal) else 0.0))
            arr += self.carbon_load.state_features(_sig_state)
        except Exception:
            arr += [float(_mu_state)/0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, min(self.queues.carbon / _QN["carbon_state"], 5.0)]
        # ---- 3. 温度状态 ----
        arr += list((ct-24.5)/6)
        if bool(cfg.hvac_esoc_in_state):
            try:
                arr += self.ges.state_features(self, t)
            except Exception:
                arr += [0.5] * (cfg.n_clusters if self.use_clusters else cfg.n_buildings)
        # ---- 4. BES / EV SOC 状态 ----
        arr += [(self.soc-cfg.bes_soc_ref)/max(cfg.soc_scale,1)]
        arr += [s/max(self.ev.types[i][1]*self.ev.types[i][2],1) for i,s in enumerate(self.soc_ev)]
        arr += list(np.clip(self.queues.comfort / _QN["comfort"], 0, 5)) + [min(self.queues.grid / _QN["grid"], 5)]
        arr += [min(self.queues.bes / _QN["bes"], 5)]
        # EV 状态以截止压力为主；q_ev_demand 仅作诊断/惩罚项。
        arr += [min(q / _QN["ev_deadline"], 5) for q in self.queues.ev_deadline]
        arr += [min(q / _QN["ev_demand"], 5) for q in self.queues.ev_demand]
        # Scenario descriptors expose whether the episode is low-RES, high-HVAC,
        # grid-tight, EV-deadline-heavy or V2G-rich.
        arr += self._scenario_state_features(t)
        # Per-type EV future features: availability, recoverability, deadline risk,
        # power/capacity and V2G margin.
        arr += self.ev_ctrl.state_features(self.ev_ctrl.all_states(self, t))
        arr += [min(self.queues.carbon / _QN["carbon_queue"], 5), min(self.queues.peak / _QN["peak"], 5), min(self.queues.subsidy / _QN["subsidy"], 5)]
        arr += [max(0,(0.4*cfg.n_buildings-self.cum_emission)/(1+0.4*cfg.n_buildings))]
        return np.array(arr, dtype=np.float32)

    @staticmethod
    def _diag_vec_str(values, ndigits: int = 6):
        """Stable comma-separated vector formatting for phase-1 safety diagnostics."""
        return vec_str(values, ndigits=ndigits)

    @staticmethod
    def _diag_l1(a, b) -> float:
        """L1 distance between two same-length diagnostic vectors."""
        try:
            aa = np.asarray(a, dtype=float).reshape(-1)
            bb = np.asarray(b, dtype=float).reshape(-1)
            n = min(int(aa.size), int(bb.size))
            if n <= 0:
                return 0.0
            return float(np.sum(np.abs(aa[:n] - bb[:n])))
        except Exception:
            return 0.0









    def _gsaom_is_active(self) -> bool:
        """Common switch for device/carbon GSAOM filters.

        GSAOM is a final safety filter after the GES marginal coordinator.
        It is normally applied only to the proposed Lyapunov-enabled method so
        that raw DRL baselines remain strict baselines.
        """
        cfg = self.cfg
        active = bool(cfg.gsaom_enabled)
        if bool(cfg.gsaom_apply_to_lyapunov_only):
            active = active and bool(cfg.lyapunov_enabled)
        return bool(active)




    def step(self, action):
        """执行一个调度步。

        13 个阶段（HVAC → BES → EV → 协调 → 功率平衡 → 温度 → SOC → 碳 →
        队列 → 可再生能源 → EV 服务 → 漂移 → 奖励 → 记录）已抽到
        :mod:`parkies.model.phases`，本方法只保留骨架。
        """
        return phases.run_step(self, action)
