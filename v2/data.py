"""同一种子在两种时间分辨率下共用小时均值。示范数据视为已知预测。"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Day:
    load: np.ndarray     # kW
    pv: np.ndarray
    wind: np.ndarray
    outdoor: np.ndarray  # °C
    price: np.ndarray    # 元/kWh
    mu: np.ndarray       # kg CO2/kWh

    def validate(self, horizon):
        for name, series in vars(self).items():
            if np.shape(series) != (horizon,) or not np.isfinite(series).all():
                raise ValueError(f"Invalid daily series: {name}")
            if name != "outdoor" and np.any(series < 0):
                raise ValueError(f"Negative {name}")


def scenario(seed, dt):
    rng = np.random.default_rng(seed)
    h = np.arange(24)
    work = (h >= 8) & (h < 18)
    peak = ((h >= 9) & (h < 12)) | ((h >= 17) & (h < 21))
    load = 460 + work * 260 + rng.normal(0, 18, 24)
    pv = rng.uniform(640, 820) * np.maximum(0, np.sin(np.pi * (h - 6) / 12))
    wind = rng.uniform(55, 145, 24)
    outdoor = rng.uniform(29, 32) + 4 * np.cos(np.pi * (h - 15) / 12)
    price = np.where(peak, 1.12, np.where(h < 7, .34, .68))
    mu = .60 + .13 * peak - .25 * pv / 820
    return Day(*(np.repeat(v, round(1 / dt)) for v in (load, pv, wind, outdoor, price, mu)))
