"""24 h 示范园区。设备参数在各自物理模型中定义。"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Config:
    dt: float = 1.0           # h
    grid_limit: float = 1050.0  # kW
    quota: float = 6500.0     # kg CO2 / day
    carbon_price: float = .08  # 元/kg CO2
    curtail_price: float = .15  # 元/kWh
    bes_wear: float = .04     # 元/kWh 吞吐
    ev_charge: float = .03
    ev_discharge: float = .12
    cost_scale: float = 100.0
    drift_weight: float = 1.0
    correction_weight: float = 1.0

    def __post_init__(self):
        if self.dt not in (1., .25) or self.cost_scale <= 0:
            raise ValueError("Expected hourly or quarter-hour steps and positive cost scale")
        if any(not isfinite(v) or v < 0 for v in vars(self).values()):
            raise ValueError("Parameters must be finite and nonnegative")

    @property
    def horizon(self):
        return int(24 / self.dt)
