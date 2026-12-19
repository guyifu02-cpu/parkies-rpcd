"""24 h 示范园区。设备参数在各自物理模型中定义（论文标定值见 docs/V2参数标定.md）。"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Config:
    dt: float = 0.25          # h（15 分钟；本分支只做 15 分钟调度）
    grid_limit: float = 2200.0  # kW，论文 BuildingConfig.grid_contract_cap
    quota: float = 12000.0    # kg CO2 / day，论文 CarbonConfig.carbon_daily_quota
    # 论文 CarbonConfig 三级阶梯（元/t）：超出日配额的累计排放 kg 分档累进。
    carbon_l1: float = 2000.0       # kg，carbon_L1（第一档上限）
    carbon_l2: float = 5000.0       # kg，carbon_L2（第二档上限）
    carbon_lambda1: float = 40.0    # 元/t，carbon_lambda1（= 0.04 元/kg）
    carbon_lambda2: float = 80.0    # 元/t，carbon_lambda2（= 0.08 元/kg）
    carbon_lambda3: float = 150.0   # 元/t，carbon_lambda3（= 0.15 元/kg）
    curtail_price: float = .15  # 元/kWh
    bes_wear: float = .04     # 元/kWh 吞吐
    ev_charge: float = .03
    ev_discharge: float = .12
    cost_scale: float = 120.0   # 论文 CarbonConfig.carbon_cost_scale
    drift_weight: float = 1.0
    correction_weight: float = 1.0

    def __post_init__(self):
        if self.dt != .25:
            raise ValueError("V2 只支持 15 分钟调度（dt=0.25，每天 96 步）；"
                             "1 小时路径已删除")
        if self.cost_scale <= 0:
            raise ValueError("Expected positive cost scale")
        if any(not isfinite(v) or v < 0 for v in vars(self).values()):
            raise ValueError("Parameters must be finite and nonnegative")
        if not 0 < self.carbon_l1 < self.carbon_l2:
            raise ValueError("Carbon tiers must satisfy 0 < L1 < L2")
        if not 0 < self.carbon_lambda1 <= self.carbon_lambda2 <= self.carbon_lambda3:
            raise ValueError("Carbon tier prices must be positive and nondecreasing")

    @property
    def carbon_price(self):
        """兼容旧读法的第一档碳价（元/kg）。阶梯结算见 models/grid.py::carbon_bill。"""
        return self.carbon_lambda1 / 1000.

    @property
    def horizon(self):
        return int(24 / self.dt)
