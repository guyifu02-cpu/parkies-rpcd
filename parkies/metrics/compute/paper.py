"""单日论文指标。轨迹只汇总一次，选型与论文共用相同的物理量。"""
import math

from parkies.metrics.compute.constraints import feasibility_flags
from parkies.metrics.trajectory_export import summarize_trajectory


def compute_paper_metrics(traj, cfg=None, env=None, thresholds=None):
    b = summarize_trajectory(traj, cfg, env)
    if not b:
        raise ValueError("Empty trajectory cannot be evaluated")
    out = dict(
        NetCost=b["net_cost"], CO2=b["co2"], CarbonQuota=b["carbon_quota"],
        CarbonExcess=b["carbon_excess"], PeakGrid=b["peak"],
        RenewableUtil=b["renewable_utilization"], CurtailmentRate=b["curtailment_rate"],
        ComfortViolation=b["comfort_violation"], HVACVirtualThroughput=b["hvac_virtual_throughput"],
        HVAC_CarbonResponseScore=b["hvac_carbon_response_score"],
        BES_FinalSOC=b["bes_final_soc"], BES_FinalSOCDev=b["bes_dev"], BES_Throughput=b["bes_throughput"],
        BES_LowCarbonChargeRatio=b["bes_low_carbon_charge_ratio"],
        EV_TerminalGap=b["ev_term"], EV_V2G_Discharge=b["ev_dis"], EV_Throughput=b["ev_throughput"],
        LowCarbonChargeRatio=b["storage_low_carbon_charge_ratio"],
        QueueBacklog=b["queue_backlog"], Q_HVAC_Max=b["q_hvac_max"], Q_BES_Max=b["q_bes_max"],
        Q_EV_Max=b["q_ev_max"], Q_Carbon_Max=b["q_carbon_max"], Q_Carbon_Mean=b["q_carbon_mean"],
        ActionCorrectionMagnitude=b["action_correction_magnitude"], DecisionTime_ms=b["decision_time_ms"],
        PaperScore=(b["net_cost"] + 120. * b["comfort_violation"] + b["ev_term"]
                    + 1.5 * b["bes_dev"] + .05 * b["peak"]
                    + 3000. * b["curtailment_rate"] + 20. * b["queue_backlog"]),
    )
    if abs(out["CarbonExcess"]) <= 8 * math.ulp(out["CarbonQuota"]):
        out["CarbonExcess"] = 0.
    if cfg is not None and cfg.bes_recovery_tolerance > 0:
        out["BESRecoveryTolerance"] = cfg.bes_recovery_tolerance
    out.update(feasibility_flags(out, thresholds))
    return {k: round(float(v), 6) for k, v in out.items()}
