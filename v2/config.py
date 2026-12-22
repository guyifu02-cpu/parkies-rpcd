"""v2/config.py
24 h 示范园区参数（15 分钟一步，每天 96 步）。
Config：全局共享参数与计费系数（所有算例共用）。
Case  ：单个算例的开关（设备参数、队列权重、行为随机化、基线模式）。
"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Config:
    # ---- 时间尺度 ----
    dt: float = 0.25              # h（15 分钟，只支持 0.25）
    # ---- 园区边界 ----
    grid_limit: float = 2200.0    # kW，电网进线容量（论文 grid_contract_cap）
    quota: float = 12000.0        # kg CO2 / 天，日碳配额
    # ---- 三级阶梯碳价（元/t）：对超出 quota 的累计排放分档累进 ----
    carbon_l1: float = 2000.0     # kg，第一档上限
    carbon_l2: float = 5000.0     # kg，第二档上限
    carbon_lambda1: float = 40.0
    carbon_lambda2: float = 80.0
    carbon_lambda3: float = 150.0
    # ---- 成本系数（元/kWh） ----
    curtail_price: float = .15    # 弃电惩罚
    bes_wear: float = .04         # BES 吞吐磨损
    ev_charge: float = .03        # EV 充电磨损
    ev_discharge: float = .12     # EV 放电磨损
    # ---- 奖励归一化与权重 ----
    cost_scale: float = 120.0     # 论文 carbon_cost_scale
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
    def horizon(self):
        return int(24 / self.dt)


@dataclass(frozen=True)
class Case:
    """单个算例的开关。默认值 = 论文标定的基准算例。

    设备参数：BES 容量/功率/效率、EV 车队构成、HVAC 舒适带。
    控制层：四队列逐项权重、是否启用协调器与安全层。
    不确定性：用户行为随机种子与强度（None 表示确定性）。
    """
    # 设备参数
    bes_capacity: float = 1000.0
    bes_rating: float = 300.0
    bes_eta: float = 0.95
    ev_counts: tuple = (120, 40, 20, 20)     # 私家车 / 出租车 / 公交车 / 物流车
    ev_target_delta: tuple = (0., 0., 0., 0.)  # 各车型目标 SOC 偏移
    ev_v2g_scale: float = 1.0                # 放电功率比例（V2G 意愿）
    hvac_band_scale: float = 1.0             # 舒适带宽度比例（1.0 = 默认）
    hvac_band_shift: float = 0.0             # 舒适带整体平移（°C）
    # 控制层
    queue_weights: tuple = (1., 1., 1., 1.)  # HVAC / BES / EV / 碳队列权重
    use_coordination: bool = True             # 是否启用边际协调器
    use_safety: bool = True                  # 是否启用安全投影（设备区间 + 进线 + 碳预算）
    # 不确定性
    behavior_seed: int | None = None          # 用户行为随机种子
    behavior_scale: float = 0.0               # 随机化强度 0~1
