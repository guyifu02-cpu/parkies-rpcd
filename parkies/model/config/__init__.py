# -*- coding: utf-8 -*-
from __future__ import annotations

"""统一配置：物理 / 控制 / 协议三组参数的合并视图，cfg.dt 等旧写法不变。"""

from dataclasses import dataclass
import numpy as np

from parkies.model.config.plant import ModelCfg
from parkies.model.config.control import RLCfg
from parkies.model.config.protocol import ProtocolCfg


@dataclass
class CampusConfig(ModelCfg, RLCfg, ProtocolCfg):
    """统一配置：三组参数的合并视图，`cfg.dt` 等旧写法保持不变。"""

    def __post_init__(self):
        """所有覆盖合并后，只从原始模板构造一次建筑参数与动作维度。"""
        if not isinstance(self.n_buildings, (int, np.integer)) or self.n_buildings <= 0:
            raise ValueError("n_buildings must be a positive integer")
        if not isinstance(self.horizon, (int, np.integer)) or self.horizon <= 0:
            raise ValueError("horizon must be a positive integer")
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive")
        for key in ("eta_ch", "eta_dis", "ev_eta_ch", "ev_eta_dis"):
            if not 0 < getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in (0, 1]")
        if self.ev_stochastic and not (0 <= self.ev_no_trip_prob <= 1
                                      and 0 <= self.ev_early_return_prob <= 1 - self.ev_no_trip_prob):
            raise ValueError("Invalid EV trip probabilities")

        def _resize_array(x, n, name):
            arr = np.array(x, dtype=float).reshape(-1)
            if not arr.size or not np.isfinite(arr).all():
                raise ValueError(f"{name} must be a non-empty finite template")
            return np.resize(arr, n)

        self.hvac_p_max = _resize_array(self.hvac_p_max, self.n_buildings, "hvac_p_max")
        self.temp_init = _resize_array(self.temp_init, self.n_buildings, "temp_init")
        self.temp_min_work = _resize_array(self.temp_min_work, self.n_buildings, "temp_min_work")
        self.temp_max_work = _resize_array(self.temp_max_work, self.n_buildings, "temp_max_work")
        self.temp_min_off = _resize_array(self.temp_min_off, self.n_buildings, "temp_min_off")
        self.temp_max_off = _resize_array(self.temp_max_off, self.n_buildings, "temp_max_off")
        self.thermal_a = _resize_array(self.thermal_a, self.n_buildings, "thermal_a")
        self.hvac_b = _resize_array(self.hvac_b, self.n_buildings, "hvac_b")
        self.internal_gain_b = _resize_array(self.internal_gain_b, self.n_buildings, "internal_gain_b")

        # Seasonal HVAC mode: cooling chi=-1, heating chi=+1.
        # 制冷/制热由 thermal_chi 符号决定（<0 制冷，>0 制热）；旧 thermal_mode 开关已废弃
        self.thermal_chi = float(getattr(self, "thermal_chi", -1.0))

        _nq = min(self.n_clusters, self.n_buildings) if self.n_clusters > 0 else self.n_buildings
        _default_ev_types = type(self).__dataclass_fields__["ev_types"].default
        if not bool(getattr(self, "ev_enabled", False)):
            # P0: keep the EV model out of the actor/state/reward loop.  Later EV
            # experiments can set ev_enabled=True and reuse the same environment.
            self.ev_types = ()
        elif len(getattr(self, "ev_types", ()) or ()) == 0:
            # 启用 EV 时，空配置使用默认异构车队。
            self.ev_types = _default_ev_types
        _nev = len(getattr(self, "ev_types", ()) or ())
        _has_ev = bool(getattr(self, "ev_enabled", False)) and _nev > 0
        # Action layout.  /P1.2 uses resource-level aggregate actions for
        # scale generalization: no actor dimension depends on cluster/type count.
        if bool(getattr(self, "aggregate_resource_action", True)):
            self.action_dim = 4 + (2 if _has_ev else 0)
        else:
            self.action_dim = _nq + 1 + (_nev if _has_ev else 0) + (1 if (_has_ev and bool(getattr(self, "include_subsidy_action", True))) else 0)
