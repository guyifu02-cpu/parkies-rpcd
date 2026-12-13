"""按领域组合配置，提供兼容已有实验的扁平字段访问。"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import get_type_hints

import numpy as np

from .plant import BuildingConfig, HVACConfig, BESConfig, EVConfig, CarbonConfig
from .control import RPCDConfig, LyapunovConfig, SafetyConfig, RewardConfig
from .protocol import ExperimentConfig


@dataclass(init=False)
class CampusConfig:
    """每个字段只在一个配置域中保存。构造时可传领域对象或传统关键字。"""

    building: BuildingConfig
    hvac: HVACConfig
    bes: BESConfig
    ev: EVConfig
    carbon: CarbonConfig
    rpcd: RPCDConfig
    lyapunov: LyapunovConfig
    safety: SafetyConfig
    reward: RewardConfig
    experiment: ExperimentConfig

    def __init__(self, **values):
        grouped = {name: {} for name in DOMAINS}
        for name, value in values.items():
            if name in DOMAINS:
                if not isinstance(value, DOMAINS[name]):
                    raise TypeError(f"{name} requires {DOMAINS[name].__name__}")
            elif name in FIELD_DOMAIN:
                grouped[FIELD_DOMAIN[name]][name] = value
            else:
                raise TypeError(f"Unknown CampusConfig field {name!r}")
        for name, cls in DOMAINS.items():
            # 拷贝调用方的模板，避免扩展操作改写外部传入的对象。
            instance = replace(values[name], **grouped[name]) if name in values else cls(**grouped[name])
            setattr(self, name, instance)
        self.__post_init__()

    def __copy__(self):
        """浅拷贝保留数组共享语义，修改分组内的标量不会污染原配置。"""
        result = type(self).__new__(type(self))
        result.__dict__.update(self.__dict__)
        for name in DOMAINS:
            setattr(result, name, replace(getattr(self, name)))
        return result

    def flat_values(self) -> dict:
        """返回登记字段的浅拷贝，兼容原实验的扁平键名。"""
        return {key: getattr(getattr(self, domain), key) for key, domain in FIELD_DOMAIN.items()}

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
        if self.omit_signal not in ("", "R", "P", "C", "D"):
            raise ValueError("omit_signal must be empty or one of R, P, C, D")
        if self.ev_stochastic and not (0 <= self.ev_no_trip_prob <= 1
                                      and 0 <= self.ev_early_return_prob <= 1 - self.ev_no_trip_prob):
            raise ValueError("Invalid EV trip probabilities")

        def _resize_array(x, n, name):
            arr = np.array(x, dtype=float).reshape(-1)
            if not arr.size or not np.isfinite(arr).all():
                raise ValueError(f"{name} must be a non-empty finite template")
            return np.resize(arr, n)

        for name in ("hvac_p_max", "temp_init", "temp_min_work", "temp_max_work", "temp_min_off",
                     "temp_max_off", "thermal_a", "hvac_b", "internal_gain_b"):
            setattr(self, name, _resize_array(getattr(self, name), self.n_buildings, name))
        if self.dt not in (1.0, 0.25):
            raise ValueError("dt must be 1 hour or 0.25 hours")
        self.thermal_chi = float(self.thermal_chi)
        if not self.ev_enabled:
            self.ev_types = ()
        elif not self.ev_types:
            self.ev_types = DEFAULTS["ev_types"]
        n_ev = len(self.ev_types)
        if self.aggregate_resource_action:
            self.action_dim = 4 + (2 if n_ev else 0)
        else:
            clusters = min(self.n_clusters, self.n_buildings) if self.n_clusters > 0 else self.n_buildings
            self.action_dim = clusters + 1 + n_ev + int(bool(n_ev and self.include_subsidy_action))


def _flat_alias(domain, key):
    """旧接口和分域接口访问同一个值，避免两份参数不同步。"""
    def read(cfg):
        return getattr(getattr(cfg, domain), key)

    def write(cfg, value):
        setattr(getattr(cfg, domain), key, value)

    return property(read, write)


DOMAINS = get_type_hints(CampusConfig)
FIELD_DOMAIN = {}
DEFAULTS = {}
for _domain, _cls in DOMAINS.items():
    for _field in fields(_cls):
        if _field.name in FIELD_DOMAIN or hasattr(CampusConfig, _field.name):
            raise ValueError(f"Duplicate configuration field {_field.name}")
        FIELD_DOMAIN[_field.name] = _domain
        DEFAULTS[_field.name] = _field.default
        setattr(CampusConfig, _field.name, _flat_alias(_domain, _field.name))
