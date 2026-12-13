"""第四章图表、训练选型所需的字段和约束阈值。"""
from dataclasses import dataclass

TRACE_COLUMNS = ("t", "hour", "pv", "wt", "grid_buy", "bes_dis", "ev_dis", "base_load",
                 "hvac_total", "bes_ch", "ev_ch", "ren_curtail", "cum_emission", "cum_carbon_quota")
CURVE_COLUMNS = ("method", "seed", "episode", "NetCost", "CheckpointViolationFOM")
INTERNAL = ("CarbonQuota", "CurtailmentRate", "RenewableUtil", "BES_FinalSOC",
            "EV_V2G_Discharge", "EV_Throughput", "BESRecoveryTolerance")
GAPS = ("ComfortViolation", "BES_FinalSOCDev", "EV_TerminalGap", "CarbonExcess")
SUCCESS = ("ComfortSuccess", "BESSuccess", "EVSuccess", "CarbonSuccess", "OverallFeasible")
ROBUST = SUCCESS + ("QueueBacklog", "ActionCorrectionMagnitude")
COLUMNS = {
    "E1": ("NetCost", "CompositeViolationIndex", *GAPS),
    "E3": ROBUST,
    "E4": ROBUST,
    "E5": (*GAPS, "OverallFeasible"),
    "E6": ("NetCost", "CO2", "PaperScore", "Q_HVAC_Max", "Q_BES_Max", "Q_EV_Max", "Q_Carbon_Max"),
    "E6b": ("PaperScore", *GAPS),
    "E7": TRACE_COLUMNS,
    "E8": ("DecisionTime_ms",),
    "E9": ("PaperScore",),
    "A1": ("NetCost", "CO2", "PeakGrid", "QueueBacklog", "HVACVirtualThroughput", "HVAC_CarbonResponseScore"),
    "A2": ("PeakGrid", "BES_Throughput", "NetCost", "BES_LowCarbonChargeRatio", "CO2"),
    "A3": ("NetCost", "CO2", "PeakGrid", "QueueBacklog"),
    "A4b": ("NetCost", "CO2", "CarbonExcess"),
    "A5": ("PaperScore", "NetCost", "CO2", "LowCarbonChargeRatio", "PeakGrid"),
    "A6b": ("PaperScore", "Q_Carbon_Mean"),
    "E10": ("NetCost", "CO2", "CarbonExcess", "EV_TerminalGap", "ComfortViolation", "OverallFeasible"),
}


PAPER_COLUMNS = frozenset().union(*COLUMNS.values())


@dataclass
class FeasibilityThresholds:
    """四类长时约束的可行判定阈值（全库唯一真源）。

    指标计算（metrics/compute.py）与检查点选择（framework/checkpoint.py）都只读
    这一份定义。此前仓库里同时存在宽松与严格两套阈值，且写入同名指标列，
    导致同一行里 SuccessRate 与 OverallFeasible 可能互相矛盾。

    默认值对应论文主实验的严格口径：舒适违约与 EV 截止缺口必须为 0，
    碳不得超配额，BES 终端 SOC 允许少量偏差。放宽阈值只应显式传入。
    """
    comfort_violation: float = 1e-9    # °C·h，舒适违约必须为 0
    bes_final_soc_dev: float = 80.0    # kWh，BES 终端 SOC 偏差容忍
    ev_terminal_gap: float = 1e-9      # kWh，EV 截止缺口必须为 0
    carbon_excess: float = 0.0         # kg，CO2 - 配额 <= 0

    # ViolationFOM 的归一化尺度：只影响量级，不影响成功标志
    cv_scale: float = 5.0
    bes_scale: float = 200.0
    ev_scale: float = 200.0
    carbon_scale: float = 1000.0
