# -*- coding: utf-8 -*-
"""指标字段与阈值定义（唯一真源）。

原 metric_schema.py + paper_metrics.py 的 KEY 常量 + 两个阈值类合并而来。
"""
from __future__ import annotations

from dataclasses import dataclass


"""Compact, paper-facing metric schema for Phase3.3 E-series experiments.

The raw training/evaluation utilities deliberately keep many audit columns for
reproducibility.  This module defines the *paper-facing* tables used by E6/E6B/
E6C and later Hao/Hu/Chow-style plots.  The intent is to keep the root output
folder readable while still preserving detailed per-step diagnostics in the
existing subdirectories.
"""

IDENTITY_FIELDS = [
    "experiment", "config", "stage", "queue_stage", "ablation_group", "method", "algo",
    "seed", "episode", "order", "scenario_seed", "carbon_quota", "LogType",
]

CORE_PERFORMANCE_FIELDS = [
    "NetCost", "EleCost", "CarbonCost", "CO2", "CarbonQuota", "CarbonExcess",
    "CarbonIntensity", "RenewableUtil", "CurtailmentRate", "PeakGrid", "PeakValley",
    "LoadFluctuation", "PaperScore", "DecisionTime_ms", "time",
]

CORE_CONSTRAINT_FIELDS = [
    "CheckpointOverallFeasible", "CheckpointViolationFOM", "OverallFeasible",
    "ComfortViolation", "BES_FinalSOCDev", "EV_TerminalGap", "CarbonExcess",
    "ExecutedFinalUnsafeStepRate", "MeanExecutedFinalViolationFOM",
    "CoordFinalUnsafeStepRate", "MeanCoordFinalViolationFOM",
    "RawFinalUnsafeStepRate", "MeanRawFinalViolationFOM",
]

ACTION_SAFETY_FIELDS = [
    "RawToCoordCorrection", "CoordToSafeCorrection", "ActionCorrectionMagnitude",
    "MeanGSAOMCorrectionMagnitude", "MaxGSAOMCorrectionMagnitude", "GSAOMProjectionActiveRatio",
    "RawFinalUnsafeStepRate", "CoordFinalUnsafeStepRate", "ExecutedFinalUnsafeStepRate",
    "MeanRawFinalViolationFOM", "MeanCoordFinalViolationFOM", "MeanExecutedFinalViolationFOM",
    "RawPathUnsafeStepRate", "CoordPathUnsafeStepRate", "ExecutedPathUnsafeStepRate",
    "MeanRawPathViolationFOM", "MeanCoordPathViolationFOM", "MeanExecutedPathViolationFOM",
]

QUEUE_FIELDS = [
    "QueueBacklog", "queue_backlog_mean_total", "queue_backlog_max_total", "queue_backlog_final_total",
    "q_hvac_mean", "q_hvac_max", "q_hvac_final",
    "q_bes_mean", "q_bes_max", "q_bes_final",
    "q_ev_deadline_mean", "q_ev_deadline_max", "q_ev_deadline_final",
    "q_carbon_mean", "q_carbon_max", "q_carbon_final",
    "Q_EV_Max", "Q_Carbon_Max", "Q_BES_Max", "Q_HVAC_Max",
]

SAFE_DISTILL_FIELDS = [
    "SafeBCEnabled", "SafeBCMode", "SafeBCLambda", "SafeBCStartEpisode", "SafeBCWarmupSteps",
    "EpisodeSafeBCAppliedRate", "EpisodeSafeBCLossMean", "EpisodeSafeBCTermMean",
    "EpisodeSafeBCTermToRLActorLossRatioMean", "EpisodeSafeBCCoordLossMean",
    "EpisodeSafeBCCoordDeltaLossMean", "EpisodeSafeBCGSAOMLossMean",
    "EpisodeSafeBCRawToCoordRowActiveRate", "EpisodeSafeBCRawToCoordDimActiveRate",
    "EpisodeSafeBCGSAOMResidualActiveRate", "EpisodeSafeBCGSAOMResidualDimActiveRate",
    "EpisodeCriticRelabelAppliedRate", "EpisodeCriticRelabelCoverage",
]

TRAINING_CURVE_FIELDS = [
    "TrainEpisodeReward", "Reward", "EvalReward", "CumulativeEvalReward",
    "TrainViolationFOM", "ViolationFOM", "CumulativeViolationFOM",
    "TrainUnsafeFlag", "UnsafeEpisodeFlag", "UnsafeCount", "FeasibleStepRate",
    "FirstFeasibleEpisode", "FeasiblePersistenceRate",
    "TrainComfortViolation", "TrainBESFinalSOCDev", "TrainEVTerminalGap", "TrainCarbonExcess",
]

CONSTRAINT_COST_FIELDS = [
    "ConstraintCost_Total", "ConstraintCost_Comfort", "ConstraintCost_BES",
    "ConstraintCost_EV", "ConstraintCost_Carbon",
    "CumulativeConstraintCost_Total", "CumulativeConstraintCost_Comfort",
    "CumulativeConstraintCost_BES", "CumulativeConstraintCost_EV", "CumulativeConstraintCost_Carbon",
]

PRIMARY_BY_SEED_FIELDS = list(dict.fromkeys(
    IDENTITY_FIELDS + CORE_PERFORMANCE_FIELDS + CORE_CONSTRAINT_FIELDS + ACTION_SAFETY_FIELDS + QUEUE_FIELDS + SAFE_DISTILL_FIELDS
))

PRIMARY_TRAIN_FIELDS = list(dict.fromkeys(
    IDENTITY_FIELDS + TRAINING_CURVE_FIELDS + CORE_CONSTRAINT_FIELDS + ACTION_SAFETY_FIELDS + SAFE_DISTILL_FIELDS + CONSTRAINT_COST_FIELDS
))

PRIMARY_SAFETY_FIELDS = list(dict.fromkeys(
    IDENTITY_FIELDS + ACTION_SAFETY_FIELDS + CORE_CONSTRAINT_FIELDS + SAFE_DISTILL_FIELDS
))

PRIMARY_CONSTRAINT_FIELDS = list(dict.fromkeys(
    IDENTITY_FIELDS + CORE_CONSTRAINT_FIELDS + CONSTRAINT_COST_FIELDS + QUEUE_FIELDS
))

"""Paper-ready metric system for Park IES RPCD-LyDDPG experiments.

This module is a thin, backward-compatible adapter around ``enhanced_metrics``.
It standardizes the paper metric names used by E1/E2/E3/E4/E11 while
preserving the old lower-case metric names used by the existing scripts.

Design target
-------------
The metrics are organized around the current paper logic:

    generalized storage (HVAC + BES + EV)
    + electric-carbon coupling (R/P/C/D signals)
    + long-term Lyapunov constraints.

The code is intentionally robust to missing keys.  It can consume either:
1) raw ``info`` dictionaries emitted by ``ParkIESEnv.step()``; or
2) paper trajectory rows exported by ``enhanced_metrics.trajectory_rows()``.
"""

from parkies.core.numeric import parse_floats as _parse_floats

# parse_floats 的唯一实现在 parkies/core/numeric.py：schema 只做转发，
# 避免同一个函数出现两套字符串分支处理（导入失败时静默切到另一份）。
parse_floats = _parse_floats

try:
    from parkies.metrics.trajectory_export import summarize_trajectory, trajectory_rows
except Exception:  # pragma: no cover - enables schema import without project path
    summarize_trajectory = None  # type: ignore
    trajectory_rows = None  # type: ignore

ECONOMIC_KEYS = [
    "NetCost", "EleCost", "CarbonCost", "CarbonTradeCost",
    "CarbonTaxCost", "CurtailCost", "V2GCredit",
]

CARBON_KEYS = [
    "CO2", "CarbonQuota", "CarbonExcess", "CarbonIntensity", "AvgCarbonFactor",
    "WeightedCarbonFactor", "LowCarbonChargeRatio", "HighCarbonDischargeRatio", "CarbonAwareChargeRatio",
]

RENEWABLE_GRID_KEYS = [
    "RenewableAvailable", "RenewableUsed", "RenewableUtil", "Curtailment",
    "CurtailmentRate", "PeakGrid", "GridValley", "PeakValley",
    "LoadFluctuation", "GridEnergy", "GridLoadFactor", "RampAbsSum", "RampMax",
]

HVAC_KEYS = [
    "ComfortViolation", "ComfortViolationHours", "HVACEnergy",
    "HVACVirtualCharge", "HVACVirtualDischarge", "HVACVirtualThroughput",
    "HVAC_ESOC_Mean", "HVAC_ESOC_Std", "HVAC_ESOC_StdTime",
    "HVAC_LowCarbonChargeKWh", "HVAC_HighCarbonReleaseKWh",
    "HVAC_LowCarbonChargeRatio", "HVAC_HighCarbonReleaseRatio",
    "HVAC_CarbonShift", "HVAC_CarbonResponseScore",
    "HVAC_RawToCoordCorrection", "HVAC_RawToCoordCorrectionMax",
    "HVAC_CorrectionShare",
]

BES_KEYS = [
    "BES_Charge", "BES_Discharge", "BES_Throughput", "BES_FinalSOC",
    "BES_FinalSOCDev", "BES_MinSOC", "BES_LowCarbonChargeRatio",
    "BES_AvoidedEmission",
]

EV_KEYS = [
    "EV_Charge", "EV_V2G_Discharge", "EV_Throughput", "EV_V2GRatio",
    "EV_NetLoad", "EV_TerminalGap", "EV_CompletionRate", "EV_Satisfaction",
    "EV_SOC_End", "EV_SOC_Min", "EV_LowCarbonChargeRatio", "EV_HighCarbonDischargeRatio",
    "EV_AvoidedEmission", "EV_SafetyViolation", "EV_RecoverDeficit",
    "EV_RefGapFinal",
]

QUEUE_KEYS = [
    "Q_HVAC_Mean", "Q_HVAC_Max", "Q_HVAC_Final",
    "Q_BES_Mean", "Q_BES_Max", "Q_BES_Final",
    "Q_EV_Mean", "Q_EV_Max", "Q_EV_Final",
    "Q_Carbon_Mean", "Q_Carbon_Max", "Q_Carbon_Final",
    "QueueBacklog", "QueueBacklogMax", "QueueBacklogFinal",
    "ComfortSuccess", "BESSuccess", "EVSuccess", "CarbonSuccess",
    "OverallFeasible",
]

RUNTIME_KEYS = [
    "DecisionTime_ms", "TrainingTime_s", "ConvergenceEpisode", "SeedStd",
    "ActionViolationCount", "ProjectedActionRatio",
    "RawPhysicalOnly", "LongTermProjectorActive", "EVDeadlineGuardActive",
    "BESRecoverabilityGuardActive", "HVACInteriorGuardActive",
    "LongTermProjectionEnergy", "ActionProjectionEnergy",
]

GSAOM_KEYS = [
    "RawToCoordCorrection", "CoordToSafeCorrection",
    "MeanCoordToSafeCorrection", "MaxCoordToSafeCorrection",
    "GSAOMActiveRate", "GSAOMCarbonGuardTriggerRate",
    "CarbonGuardEmissionReduction", "CarbonGuardGridReductionKWh",
    "CarbonGuardEVFlexTrimKWh", "CarbonGuardBESChargeTrimKWh",
    "CarbonGuardResidualExcessKWMean",
]

PAPER_CORE_KEYS = (
    ["method", "algo", "seed", "scenario_type", "scenario_name", "stress_level", "config"]
    + ECONOMIC_KEYS + CARBON_KEYS + RENEWABLE_GRID_KEYS + HVAC_KEYS + BES_KEYS
    + EV_KEYS + QUEUE_KEYS + RUNTIME_KEYS + GSAOM_KEYS + ["PaperScore"]
)

P0_MAIN_TABLE_KEYS = [
    "method", "seed", "NetCost", "EleCost", "CarbonCost", "CO2",
    "CarbonIntensity", "RenewableUtil", "CurtailmentRate", "PeakGrid",
    "PeakValley", "LoadFluctuation", "ComfortViolation",
    "BES_FinalSOCDev", "BES_Throughput", "EV_TerminalGap",
    "EV_CompletionRate", "EV_V2G_Discharge", "QueueBacklog",
    "DecisionTime_ms", "OverallFeasible",
]

LOWER_ALIAS = {
    "NetCost": "paper_net_cost",
    "EleCost": "ele_cost",
    "CarbonCost": "carbon_cost",
    "CarbonTradeCost": "carbon_trade_cost",
    "CarbonTaxCost": "carbon_tax_cost",
    "V2GCredit": "v2g_credit",
    "CO2": "co2",
    "CarbonQuota": "carbon_quota",
    "CarbonExcess": "carbon_excess",
    "CarbonIntensity": "carbon_intensity",
    "AvgCarbonFactor": "avg_mu_grid",
    "WeightedCarbonFactor": "weighted_mu_grid",
    "RenewableAvailable": "renewable_available",
    "RenewableUsed": "renewable_used",
    "RenewableUtil": "renewable_utilization",
    "Curtailment": "curtailment",
    "CurtailmentRate": "curtailment_rate",
    "PeakGrid": "peak",
    "GridValley": "grid_valley",
    "PeakValley": "grid_peak_valley",
    "LoadFluctuation": "load_fluctuation_rate",
    "GridEnergy": "grid_energy",
    "GridLoadFactor": "grid_load_factor",
    "ComfortViolation": "cv",
    "ComfortViolationHours": "comfort_violation_hours",
    "HVACEnergy": "hvac_energy",
    "HVACVirtualThroughput": "hvac_virtual_throughput",
    "HVAC_ESOC_Mean": "hvac_esoc_mean",
    "HVAC_ESOC_Std": "hvac_esoc_std",
    "HVAC_LowCarbonChargeKWh": "hvac_low_carbon_charge_kwh",
    "HVAC_HighCarbonReleaseKWh": "hvac_high_carbon_release_kwh",
    "HVAC_LowCarbonChargeRatio": "hvac_low_carbon_charge_ratio",
    "HVAC_HighCarbonReleaseRatio": "hvac_high_carbon_release_ratio",
    "HVAC_CarbonShift": "hvac_carbon_shift",
    "HVAC_CarbonResponseScore": "hvac_carbon_response_score",
    "HVAC_RawToCoordCorrection": "hvac_raw_to_coord_correction",
    "HVAC_RawToCoordCorrectionMax": "hvac_raw_to_coord_correction_max",
    "HVAC_CorrectionShare": "hvac_correction_share",
    "RawToCoordCorrection": "raw_to_coord_correction",
    "CoordToSafeCorrection": "coord_to_safe_correction",
    "MeanCoordToSafeCorrection": "mean_coord_to_safe_correction",
    "MaxCoordToSafeCorrection": "max_coord_to_safe_correction",
    "GSAOMActiveRate": "gsaom_active_rate",
    "GSAOMCarbonGuardTriggerRate": "gsaom_carbon_guard_trigger_rate",
    "CarbonGuardEmissionReduction": "carbon_guard_emission_reduction",
    "CarbonGuardGridReductionKWh": "carbon_guard_grid_reduction_kwh",
    "CarbonGuardEVFlexTrimKWh": "carbon_guard_ev_flex_trim_kwh",
    "CarbonGuardBESChargeTrimKWh": "carbon_guard_bes_charge_trim_kwh",
    "CarbonGuardResidualExcessKWMean": "carbon_guard_residual_excess_kw_mean",
    "BES_Charge": "bes_ch",
    "BES_Discharge": "bes_dis",
    "BES_Throughput": "bes_throughput",
    "BES_FinalSOC": "bes_final_soc",
    "BES_FinalSOCDev": "bes_dev",
    "EV_Charge": "ev_ch",
    "EV_V2G_Discharge": "ev_dis",
    "EV_Throughput": "ev_throughput",
    "EV_V2GRatio": "ev_v2g_ratio",
    "EV_NetLoad": "ev_net",
    "EV_TerminalGap": "ev_term",
    "EV_CompletionRate": "ev_soc_completion_rate",
    "EV_Satisfaction": "ev_satisfaction",
    "EV_SOC_End": "ev_soc_end",
    "EV_SOC_Min": "ev_soc_min",
    "EV_LowCarbonChargeRatio": "ev_low_carbon_charge_ratio",
    "BES_LowCarbonChargeRatio": "bes_low_carbon_charge_ratio",
    "LowCarbonChargeRatio": "storage_low_carbon_charge_ratio",
    "HighCarbonDischargeRatio": "storage_high_carbon_discharge_ratio",
    "EV_AvoidedEmission": "ev_avoided_emission",
    "BES_AvoidedEmission": "bes_avoided_emission",
    "Q_HVAC_Mean": "q_hvac_mean",
    "Q_HVAC_Max": "q_hvac_max",
    "Q_HVAC_Final": "q_hvac_final",
    "Q_BES_Mean": "q_bes_mean",
    "Q_BES_Max": "q_bes_max",
    "Q_BES_Final": "q_bes_final",
    "Q_EV_Mean": "q_ev_deadline_mean",
    "Q_EV_Max": "q_ev_deadline_max",
    "Q_EV_Final": "q_ev_deadline_final",
    "Q_Carbon_Mean": "q_carbon_mean",
    "Q_Carbon_Max": "q_carbon_max",
    "Q_Carbon_Final": "q_carbon_final",
    "QueueBacklog": "queue_backlog_mean_total",
    "QueueBacklogMax": "queue_backlog_max_total",
    "QueueBacklogFinal": "queue_backlog_final_total",
    "DecisionTime_ms": "decision_time_ms",
    "PaperScore": "paper_score",
}

TRACE_PAPER_COLUMNS = [
    "hour", "price", "pv_available", "wt_available", "renewable_available",
    "renewable_abundance_R", "base_load", "grid_power", "grid_cumulative_energy",
    "hvac_power", "indoor_temp_mean", "indoor_temp_min", "indoor_temp_max",
    "comfort_lower", "comfort_upper", "comfort_violation_step",
    "bes_charge", "bes_discharge", "bes_soc", "bes_soc_ref", "bes_soc_dev",
    "ev_charge_total", "ev_discharge_total", "ev_net_load", "ev_soc_type1",
    "ev_soc_type2", "ev_soc_type3", "ev_soc_type4", "ev_soc_end",
    "ev_soc_min", "ev_terminal_gap_cum", "ev_recover_deficit", "ev_deadline_pressure_D",
    "carbon_factor", "carbon_cost_step", "co2_step", "co2_cumulative",
    "carbon_quota_cumulative", "carbon_excess_cumulative",
    "q_hvac", "q_bes", "q_ev", "q_carbon", "queue_total",
    "reward", "d_coupled", "d_comfort", "d_bes", "d_ev", "d_carbon",
    "decision_time_ms",
]

"""Safe-RL / constrained-RL metric layer for the E-series experiments.

This module is intentionally independent from the environment internals.  It can
augment either freshly computed metric dictionaries or legacy CSV rows.  The goal
is to put the E-series on a feasibility-first evaluation protocol inspired by
Chow/Hao/Hu:

    1) long-term constraint violations,
    2) success / failure flags,
    3) violation magnitude / safety-distance diagnostics,
    4) feasible-only economic and carbon performance.

The original paper_metrics.py columns are preserved.  This file only adds a
canonical safe-RL layer on top of them.
"""

SAFE_RL_PRIMARY_COLUMNS = [
    "method", "algo", "seed", "scenario_name", "scenario_type", "stress_level", "config",
    "ComfortViolation", "BES_FinalSOCDev", "EV_TerminalGap", "CO2", "CarbonQuota", "CarbonExcess",
    "ComfortSuccess", "BESSuccess", "EVSuccess", "CarbonSuccess", "OverallFeasible",
    "ViolationFOM", "TotalConstraintViolation", "CumulativeConstraintViolation", "CumulativeViolationFOM",
    "FeasibleStepRate", "DailyCompletionFlag", "UnsafeEpisodeFlag", "UnsafeEpisodeCount",
    "EvalReward", "CumulativeEvalReward", "ActionCorrectionMagnitude", "ActionCorrectionMax", "CorrectionRate", "SafetyProjectionDistance",
    "RawToCoordCorrection", "CoordToSafeCorrection", "BESReserveMargin", "EVRecoverabilityMargin",
    "HVACComfortSlack", "CarbonBudgetMargin", "SystemFlexibilityMargin", "EquivalentUncertainty", "CostGapFeasibleBest",
    "NetCost", "EleCost", "PeakGrid", "PaperScore", "DecisionTime_ms",
]

SAFE_RL_SUMMARY_COLUMNS = [
    "group", "n_cases", "ComfortSuccessRate", "BESSuccessRate", "EVSuccessRate", "CarbonSuccessRate",
    "OverallFeasibleRate", "UnsafeEpisodeRate", "CV_mean", "CV_p95", "CV_max",
    "BESDev_mean", "BESDev_p95", "BESDev_max", "EVGap_mean", "EVGap_p95", "EVGap_max",
    "CarbonExcess_mean", "CarbonExcess_p95", "CarbonExcess_max", "ViolationFOM_mean",
    "ViolationFOM_p95", "EvalReward_mean", "EvalReward_p95", "FeasibleStepRate_mean", "ActionCorrection_mean", "ActionCorrection_p95",
    "BESReserveMargin_mean", "EVRecoverabilityMargin_mean", "HVACComfortSlack_mean", "CarbonBudgetMargin_mean", "SystemFlexibilityMargin_mean", "EquivalentUncertainty_mean",
    "NetCost_feasible_mean", "CO2_feasible_mean", "PeakGrid_feasible_mean", "PaperScore_feasible_mean",
]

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
    # 统一评测奖励尺度（EvalReward 越高越好）
    eval_reward_cost_scale: float = 10000.0

# ============================================================================
# 精简指标体系：论文主表 + 关键安全/诊断字段（~60 列）
# 其余 ~300 个历史诊断字段不再输出（需要时从 archive 或 verbose 模式取）
# ============================================================================
# Episode diagnostic columns produced by compute_paper_metrics (previously unregistered).
EPISODE_DIAGNOSTIC_KEYS = [
    "EV_ActionFlexIntent",
    "EV_ActionV2GIntent",
    "EV_DeadlineDeficitMax",
    "EV_DeadlineDeficitMean",
    "EV_FlexBudgetUsed",
    "EV_FlexChargeEnvelopeMean",
    "EV_GlobalV2GBlockedByQ",
    "EV_LaxityMean",
    "EV_LaxityMin",
    "EV_LaxityNormMean",
    "EV_MustCharge",
    "EV_RecoverabilityPressureMax",
    "EV_RecoverabilityPressureMean",
    "EV_RecoverabilityQueueMax",
    "EV_RecoverabilityQueueMean",
    "EV_SoftPressureMax",
    "EV_SoftPressureMean",
    "EV_TypeV2GBlockedByMust",
    "EV_TypeV2GBlockedByPressure",
    "EV_V2GBudgetUsed",
    "EV_V2GEnvelopeMean",
    "MV_CandidateCountMean",
    "MV_ChargeKW",
    "MV_DischargeKW",
]

COMPACT_METRIC_KEYS = [
    # —— 经济性
    "NetCost", "EleCost", "CarbonCost", "CarbonTaxCost", "CarbonTradeCost",
    "CurtailCost", "V2GCredit", "EV_Charge", "EV_V2G_Discharge", "GridEnergy",
    # —— 碳
    "CO2", "CarbonQuota", "CarbonExcess", "CarbonIntensity", "CarbonSuccess",
    # —— 可再生能源
    "RenewableUtil", "Curtailment", "CurtailmentRate", "GridLoadFactor",
    # —— 舒适 / HVAC
    "ComfortViolation", "ComfortViolationHours", "ComfortSuccess",
    "HVACEnergy", "HVAC_ESOC_Mean", "HVAC_ESOC_Std",
    "HVACVirtualCharge", "HVACVirtualDischarge", "HVACVirtualThroughput",
    # —— BES
    "BES_Charge", "BES_Discharge", "BES_FinalSOC", "BES_MinSOC",
    "BES_FinalSOCDev", "BES_Throughput", "BESSuccess",
    # BES 终端恢复容差（场景级覆盖；>0 时取代全局 bes_final_soc_dev）
    "BESRecoveryTolerance",
    # —— EV
    "EV_SOC_End", "EV_SOC_Min", "EV_TerminalGap", "EV_CompletionRate",
    "EV_Satisfaction", "EV_Throughput", "EV_V2GRatio", "EVSuccess",
    # —— 电网
    "PeakGrid", "PeakValley", "LoadFluctuation",
    # —— 队列 / 安全
    "QueueBacklog", "RawToCoordCorrection", "CoordToSafeCorrection",
    "ActionCorrectionMagnitude", "ActionViolationCount", "ActionProjectionEnergy",
    "OverallFeasible",
    "GSAOMActiveRate", "GSAOMCarbonGuardTriggerRate",
    "CarbonGuardEmissionReduction", "CarbonGuardBESChargeTrimKWh",
    "CarbonGuardEVFlexTrimKWh", "CarbonGuardGridReductionKWh",
    # —— 运行时 / 综合
    "DecisionTime_ms", "PaperScore",
]

# ---------------------------------------------------------------------------
# 论文口径列：主表只写这些；其余诊断列进 *_diagnostics.csv
# 依据：表4-7/4-8 的指标 + 图4-3/4-5/4-6/4-7 直接引用的列
# ---------------------------------------------------------------------------
_PAPER_IDENTITY = [
    "experiment", "config", "stage", "queue_stage", "ablation_group",
    "method", "algo", "seed", "episode", "order", "scenario_seed", "carbon_quota",
    "LogType", "scenario_name", "time", "decision_time_ms", "DecisionTime_ms", "PaperScore",
]
_PAPER_PERFORMANCE = [
    "NetCost", "EleCost", "CarbonCost", "CarbonTradeCost", "CarbonTaxCost",
    "CurtailCost", "V2GCredit", "CO2", "CarbonQuota", "CarbonExcess", "CarbonIntensity",
    "RenewableUtil", "Curtailment", "CurtailmentRate", "PeakGrid", "PeakValley", "GridEnergy",
]
_PAPER_CONSTRAINT = [
    "CheckpointOverallFeasible", "CheckpointViolationFOM", "OverallFeasible", "ViolationFOM",
    "ComfortViolation", "ComfortViolationHours", "BES_FinalSOCDev", "EV_TerminalGap",
    "ComfortSuccess", "BESSuccess", "EVSuccess", "CarbonSuccess",
]
_PAPER_SAFETY = [
    "RawToCoordCorrection", "CoordToSafeCorrection", "ActionCorrectionMagnitude",
]
_PAPER_STORAGE = [
    "QueueBacklog",
    "BES_Charge", "BES_Discharge", "BES_Throughput", "BES_FinalSOC", "BES_MinSOC",
    "HVACEnergy", "HVACVirtualCharge", "HVACVirtualDischarge", "HVACVirtualThroughput",
    "EV_Charge", "EV_V2G_Discharge", "EV_Throughput", "EV_CompletionRate",
    "EV_Satisfaction", "EV_V2GRatio",
]

PAPER_FIELDS = list(dict.fromkeys(
    _PAPER_IDENTITY + _PAPER_PERFORMANCE + _PAPER_CONSTRAINT + _PAPER_SAFETY + _PAPER_STORAGE
))


def split_paper_fields(rows):
    """把行拆成 (论文口径行, 诊断行)。缺失的列原样跳过。"""
    paper, diag = [], []
    for r in rows:
        paper.append({k: v for k, v in r.items() if k in PAPER_FIELDS})
        diag.append({k: v for k, v in r.items() if k not in PAPER_FIELDS})
    return paper, diag

