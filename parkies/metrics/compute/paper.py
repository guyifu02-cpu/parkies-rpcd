# -*- coding: utf-8 -*-
from __future__ import annotations

"""论文主指标：一条轨迹 -> 扁平指标字典。"""

from parkies.metrics.schema import FeasibilityThresholds
from parkies.metrics.schema import LOWER_ALIAS
from parkies.metrics.schema import PAPER_CORE_KEYS
from parkies.core.numeric import to_float as fval
import math
import numpy as np
from parkies.metrics.trajectory_export import parse_floats
from parkies.metrics.trajectory_export import summarize_trajectory
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from parkies.metrics.compute._helpers import _as_list, _finite_mean, _get, _last, _num, _sum_traj, _traj_array_means
from parkies.metrics.compute.constraints import feasibility_flags
from parkies.core.diagnostics import note_failure


def compute_paper_metrics(
    traj: Sequence[Mapping[str, Any]],
    cfg: Any = None,
    env: Any = None,
    method: Optional[str] = None,
    algo: Optional[str] = None,
    seed: Optional[int] = None,
    scenario_type: str = "nominal",
    scenario_name: str = "nominal",
    stress_level: float = 0.0,
    config: str = "",
    training_time_s: Optional[float] = None,
    thresholds: Optional[FeasibilityThresholds] = None,
    include_aliases: bool = True,
    round_digits: int = 6,
) -> Dict[str, Any]:
    """计算一条轨迹的标准论文指标。

    输入：traj（逐时步记录）、cfg（配置）、env（可选，取 SOC/队列）
    结构：
    1. 基础汇总（_base_summary）与成本分解（电费/碳交易/碳税/弃电/V2G）
    2. EV 完成度与终端 SOC
    3. 四类 Lyapunov 队列统计（均值/最大/末值）
    4. 舒适、可再生、广义储能与可行性/安全指标
    输出：扁平 dict（字段名即论文表格列名）

    """
    traj = _as_list(traj)
    if not traj:
        # 空轨迹不是"零违约且可行"：必须显式标记为无效样本，
        # 否则下游会把舒适/BES/EV/碳四类约束误判为通过。
        zero_row: Dict[str, Any] = {k: 0.0 for k in PAPER_CORE_KEYS}
        if method is not None:
            zero_row["method"] = method
        if seed is not None:
            zero_row["seed"] = seed
        # 违约量写成"必然超阈值"的有限值（constraints.py 是全库唯一实现、不可改动），
        # 保证后续 feasibility_flags 复算时依然判为不可行。
        # 注意：first_num/to_float 会丢弃 inf/nan，用 inf 会被静默回退成 0 而重新被判为可行。
        _th = thresholds or FeasibilityThresholds()
        zero_row["ComfortViolation"] = max(2.0 * _th.comfort_violation, 1.0)
        zero_row["BES_FinalSOCDev"] = max(2.0 * _th.bes_final_soc_dev, 1.0)
        zero_row["EV_TerminalGap"] = max(2.0 * _th.ev_terminal_gap, 1.0)
        # 配额必须为正，否则 constraints 里"无配额不判碳失败"的分支会直接放行碳约束。
        zero_row["CarbonQuota"] = 1.0
        zero_row["CarbonExcess"] = max(2.0 * _th.carbon_excess, 1.0)
        zero_row["ComfortSuccess"] = 0.0
        zero_row["BESSuccess"] = 0.0
        zero_row["EVSuccess"] = 0.0
        zero_row["CarbonSuccess"] = 0.0
        zero_row["OverallFeasible"] = 0.0
        zero_row["UnsafeEpisodeFlag"] = 1.0
        zero_row["DailyCompletionFlag"] = 0.0
        zero_row["EmptyTrajectory"] = 1.0
        return zero_row

    dt = fval(cfg.dt, 1.0) if cfg is not None else 1.0
    base = _base_summary(traj, cfg=cfg, env=env)

    # ---- 派生量分组计算（各组内部顺序与原实现一致）----
    # 成本口径：净成本 / 电费 / 碳交易与碳税 / 弃电成本 / V2G 碳信用
    cost = _cost_terms(traj, base, dt)
    ele = cost["ele"]
    carbon_trade = cost["carbon_trade"]
    carbon_tax = cost["carbon_tax"]
    carbon_cost = cost["carbon_cost"]
    curtail_cost = cost["curtail_cost"]
    v2g_credit = cost["v2g_credit"]
    net_cost = cost["net_cost"]

    # 能量口径：EV 充/放电量 + 并网购电均值/标准差
    energy = _energy_terms(traj, base, dt)
    ev_ch = energy["ev_ch"]
    ev_dis = energy["ev_dis"]
    grid_mean = energy["grid_mean"]
    grid_std = energy["grid_std"]

    ev_soc_end, ev_soc_min, ev_completion = _ev_soc_completion_from_env(traj, env=env)

    # 队列口径：四类 Lyapunov 队列统计 + 队列总量
    queues = _queue_stats(traj, base)
    q_h_mean = queues["q_h_mean"]
    q_h_max = queues["q_h_max"]
    q_h_final = queues["q_h_final"]
    q_b_mean = queues["q_b_mean"]
    q_b_max = queues["q_b_max"]
    q_b_final = queues["q_b_final"]
    q_e_mean = queues["q_e_mean"]
    q_e_max = queues["q_e_max"]
    q_e_final = queues["q_e_final"]
    q_c_mean = queues["q_c_mean"]
    q_c_max = queues["q_c_max"]
    q_c_final = queues["q_c_final"]
    queue_mean = queues["queue_mean"]
    queue_max = queues["queue_max"]
    queue_final = queues["queue_final"]

    # HVAC 电-碳响应诊断：低碳充/高碳放比例与综合评分
    hvac_carbon = _hvac_carbon_response(traj, base, dt)
    hvac_low_carbon_charge_kwh = hvac_carbon["hvac_low_carbon_charge_kwh"]
    hvac_high_carbon_release_kwh = hvac_carbon["hvac_high_carbon_release_kwh"]
    hvac_low_carbon_charge_ratio = hvac_carbon["hvac_low_carbon_charge_ratio"]
    hvac_high_carbon_release_ratio = hvac_carbon["hvac_high_carbon_release_ratio"]
    hvac_carbon_response_score = hvac_carbon["hvac_carbon_response_score"]
    _corr_by_resource = _vec_corr_components(traj)

    # EV deadline-aware recoverability diagnostics.
    ev_recover = _ev_recoverability_stats(traj, base)
    ev_deadline_def_mean = ev_recover["ev_deadline_def_mean"]
    ev_deadline_def_max = ev_recover["ev_deadline_def_max"]
    ev_recover_pressure_mean = ev_recover["ev_recover_pressure_mean"]
    ev_recover_pressure_max = ev_recover["ev_recover_pressure_max"]
    ev_laxity_mean = ev_recover["ev_laxity_mean"]
    ev_laxity_min = ev_recover["ev_laxity_min"]
    ev_laxity_norm_mean = ev_recover["ev_laxity_norm_mean"]

    decision_time = _num(base, "decision_time_ms", default=_finite_mean([_num(d, "decision_time_ms") for d in traj]))

    out: Dict[str, Any] = dict(
        method=method or "", algo=algo or "", seed=seed if seed is not None else "",
        scenario_type=scenario_type, scenario_name=scenario_name, stress_level=stress_level,
        config=config,
        # Economy
        NetCost=net_cost, EleCost=ele,
        CarbonCost=carbon_cost, CarbonTradeCost=carbon_trade, CarbonTaxCost=carbon_tax,
        CurtailCost=curtail_cost, V2GCredit=v2g_credit,
        # Carbon
        CO2=_num(base, "co2", default=_num(traj[-1], "CO2Cum")),
        CarbonQuota=_num(base, "carbon_quota", default=_num(traj[-1], "CarbonQuotaCum")),
        CarbonExcess=_num(base, "carbon_excess", default=_num(traj[-1], "CO2Cum") - _num(traj[-1], "CarbonQuotaCum")),
        CarbonIntensity=_num(base, "carbon_intensity_per_grid_energy", default=_num(traj[-1], "CO2Cum") / max(_sum_traj(traj, "Grid", "grid_buy", "grid_power", dt=dt), 1e-9)),
        AvgCarbonFactor=_num(base, "avg_mu_grid", default=_finite_mean([_num(d, "mu_grid") for d in traj])),
        WeightedCarbonFactor=_num(base, "weighted_mu_grid", default=0.0),
        LowCarbonChargeRatio=_num(base, "storage_low_carbon_charge_ratio", default=0.0),
        HighCarbonDischargeRatio=_num(base, "storage_high_carbon_discharge_ratio", default=0.0),
        CarbonAwareChargeRatio=_num(base, "carbon_aware_charge_ratio", default=_finite_mean([_num(d, "EVcarbonAware") for d in traj])),
        # Renewable / grid
        RenewableAvailable=_num(base, "renewable_available", default=_sum_traj(traj, "ren_available", "RenAvailable", dt=dt)),
        RenewableUsed=_num(base, "renewable_used", default=_sum_traj(traj, "ren_used_total", "RenUsed", dt=dt)),
        RenewableUtil=_num(base, "renewable_utilization", default=(_sum_traj(traj, "ren_used_total", "RenUsed", dt=dt) / max(_sum_traj(traj, "ren_available", "RenAvailable", "Renewable", dt=dt), 1e-9))),
        Curtailment=_num(base, "curtailment", default=_sum_traj(traj, "ren_curtail", "RenCurtail", dt=dt)),
        CurtailmentRate=_num(base, "curtailment_rate", default=(_sum_traj(traj, "ren_curtail", "RenCurtail", dt=dt) / max(_sum_traj(traj, "ren_available", "RenAvailable", "Renewable", dt=dt), 1e-9))),
        PeakGrid=_num(base, "grid_peak", "peak", default=max([_num(d, "grid_buy") for d in traj] or [0.0])),
        GridValley=_num(base, "grid_valley", default=min([_num(d, "grid_buy") for d in traj] or [0.0])),
        PeakValley=_num(base, "grid_peak_valley", default=(max([_num(d, "grid_buy") for d in traj] or [0.0]) - min([_num(d, "grid_buy") for d in traj] or [0.0]))),
        LoadFluctuation=float(grid_std / max(grid_mean, 1e-9)),
        GridEnergy=_num(base, "grid_energy", default=_sum_traj(traj, "grid_buy", "Grid", dt=dt)),
        GridLoadFactor=_num(base, "grid_load_factor", default=(grid_mean / max(max([_num(d, "grid_buy") for d in traj] or [0.0]), 1e-9))),
        RampAbsSum=_num(base, "grid_ramp_abs_sum", default=0.0),
        RampMax=_num(base, "grid_ramp_max", default=0.0),
        # HVAC-GES
        ComfortViolation=_num(base, "comfort_violation", "cv", default=_sum_traj(traj, "comfort_violation", "CV", dt=1.0)),
        ComfortViolationHours=_num(base, "comfort_violation_hours", default=0.0),
        HVACEnergy=_num(base, "hvac_energy", default=_sum_traj(traj, "hvac_total", "HVAC", dt=dt)),
        HVACVirtualCharge=_num(base, "hvac_virtual_charge", default=_sum_traj(traj, "hvac_virtual_charge", "HVACvch", dt=dt)),
        HVACVirtualDischarge=_num(base, "hvac_virtual_discharge", default=_sum_traj(traj, "hvac_virtual_discharge", "HVACvdis", dt=dt)),
        HVACVirtualThroughput=_num(base, "hvac_virtual_throughput", default=0.0),
        HVAC_ESOC_Mean=_num(base, "hvac_esoc_mean", default=_finite_mean([_num(d, "ESOCm") for d in traj])),
        HVAC_ESOC_Std=_num(base, "hvac_esoc_std", default=_finite_mean([_num(d, "ESOCstd") for d in traj])),
        HVAC_ESOC_StdTime=_num(base, "hvac_esoc_std_time", default=0.0),
        HVAC_LowCarbonChargeKWh=_num(base, "hvac_low_carbon_charge_kwh", default=hvac_low_carbon_charge_kwh),
        HVAC_HighCarbonReleaseKWh=_num(base, "hvac_high_carbon_release_kwh", default=hvac_high_carbon_release_kwh),
        HVAC_LowCarbonChargeRatio=_num(base, "hvac_low_carbon_charge_ratio", default=hvac_low_carbon_charge_ratio),
        HVAC_HighCarbonReleaseRatio=_num(base, "hvac_high_carbon_release_ratio", default=hvac_high_carbon_release_ratio),
        HVAC_CarbonShift=_num(base, "hvac_carbon_shift", default=_num(traj[-1], "HVACcarbonShiftCum")),
        HVAC_CarbonResponseScore=_num(base, "hvac_carbon_response_score", default=hvac_carbon_response_score),
        HVAC_RawToCoordCorrection=_corr_by_resource.get("HVAC_RawToCoordCorrection", 0.0),
        HVAC_RawToCoordCorrectionMax=_corr_by_resource.get("HVAC_RawToCoordCorrectionMax", 0.0),
        HVAC_CorrectionShare=_corr_by_resource.get("HVAC_CorrectionShare", 0.0),
        # BES
        BES_Charge=_num(base, "bes_ch", default=_sum_traj(traj, "bes_ch", "BESch", dt=dt)),
        BES_Discharge=_num(base, "bes_dis", default=_sum_traj(traj, "bes_dis", "BESdis", dt=dt)),
        BES_Throughput=_num(base, "bes_throughput", default=0.0),
        BES_FinalSOC=_num(base, "bes_final_soc", default=_num(traj[-1], "BESsoc")),
        BES_FinalSOCDev=_num(base, "bes_dev", "bes_deviation", default=_num(traj[-1], "BESdev")),
        BES_MinSOC=_num(base, "bes_soc_min", default=0.0),
        BES_LowCarbonChargeRatio=_num(base, "bes_low_carbon_charge_ratio", default=0.0),
        BES_AvoidedEmission=_num(base, "bes_avoided_emission", default=_num(traj[-1], "BESavoidCum")),
        # EV
        EV_Charge=ev_ch, EV_V2G_Discharge=ev_dis,
        EV_Throughput=_num(base, "ev_throughput", default=ev_ch + ev_dis),
        EV_V2GRatio=_num(base, "ev_v2g_ratio", default=ev_dis / max(ev_ch, 1e-9)),
        EV_NetLoad=float(ev_ch - ev_dis),
        EV_TerminalGap=_num(base, "ev_term", "ev_terminal_violation", default=_num(traj[-1], "EVtermCum")),
        EV_CompletionRate=ev_completion,
        EV_Satisfaction=_num(base, "ev_satisfaction", default=0.0),
        EV_SOC_End=ev_soc_end, EV_SOC_Min=ev_soc_min,
        EV_LowCarbonChargeRatio=_num(base, "ev_low_carbon_charge_ratio", default=_num(traj[-1], "ev_low_carbon_charge_ratio")),
        EV_HighCarbonDischargeRatio=_num(base, "ev_high_carbon_discharge_ratio", default=_num(traj[-1], "ev_high_carbon_discharge_ratio")),
        EV_AvoidedEmission=_num(base, "ev_avoided_emission", default=_num(traj[-1], "EVavoidCum")),
        EV_SafetyViolation=_num(base, "ev_safety_violation_sum", default=_sum_traj(traj, "ev_safety_violation", dt=1.0)),
        EV_RecoverDeficit=_num(base, "ev_recover_deficit_sum", default=_sum_traj(traj, "ev_recover_deficit", "EVrecoverDef", dt=1.0)),
        EV_DeadlineDeficitMean=ev_deadline_def_mean,
        EV_DeadlineDeficitMax=ev_deadline_def_max,
        EV_RecoverabilityPressureMean=ev_recover_pressure_mean,
        EV_RecoverabilityPressureMax=ev_recover_pressure_max,
        EV_LaxityMean=ev_laxity_mean,
        EV_LaxityMin=ev_laxity_min,
        EV_LaxityNormMean=ev_laxity_norm_mean,
        EV_MustCharge=_sum_traj(traj, "ges_ev_must_ch", dt=dt),
        EV_FlexChargeEnvelopeMean=_finite_mean([_num(d, "ges_ev_flex_ch_max") for d in traj]),
        EV_V2GEnvelopeMean=_finite_mean([_num(d, "ges_ev_dis_max") for d in traj]),
        EV_SoftPressureMean=_finite_mean([_num(d, "ges_ev_soft_pressure") for d in traj]),
        EV_SoftPressureMax=max([_num(d, "ges_ev_soft_pressure_max") for d in traj] or [0.0]),
        EV_GlobalV2GBlockedByQ=_sum_traj(traj, "EV_GlobalV2GBlockedByQ", dt=1.0),
        EV_TypeV2GBlockedByMust=_sum_traj(traj, "EV_TypeV2GBlockedByMust", dt=1.0),
        EV_TypeV2GBlockedByPressure=_sum_traj(traj, "EV_TypeV2GBlockedByPressure", dt=1.0),
        EV_FlexBudgetUsed=_sum_traj(traj, "EV_FlexBudgetUsed", dt=dt),
        EV_V2GBudgetUsed=_sum_traj(traj, "EV_V2GBudgetUsed", dt=dt),
        EV_ActionFlexIntent=_finite_mean([_num(d, "EV_ActionFlexIntent") for d in traj]),
        EV_ActionV2GIntent=_finite_mean([_num(d, "EV_ActionV2GIntent") for d in traj]),
        MV_CandidateCountMean=_finite_mean([_num(d, "mv_candidate_count") for d in traj]),
        MV_ChargeKW=_sum_traj(traj, "mv_charge_kw", dt=dt),
        MV_DischargeKW=_sum_traj(traj, "mv_discharge_kw", dt=dt),
        EV_RecoverabilityQueueMean=q_e_mean,
        EV_RecoverabilityQueueMax=q_e_max,
        EV_RefGapFinal=_num(base, "ev_ref_gap_final", default=_num(traj[-1], "EVrefGap")),
        # Queues
        Q_HVAC_Mean=q_h_mean, Q_HVAC_Max=q_h_max, Q_HVAC_Final=q_h_final,
        Q_BES_Mean=q_b_mean, Q_BES_Max=q_b_max, Q_BES_Final=q_b_final,
        Q_EV_Mean=q_e_mean, Q_EV_Max=q_e_max, Q_EV_Final=q_e_final,
        Q_Carbon_Mean=q_c_mean, Q_Carbon_Max=q_c_max, Q_Carbon_Final=q_c_final,
        QueueBacklog=queue_mean, QueueBacklogMax=queue_max, QueueBacklogFinal=queue_final,
        # Runtime
        DecisionTime_ms=decision_time,
        TrainingTime_s=float(training_time_s) if training_time_s is not None else 0.0,
        ConvergenceEpisode=0.0, SeedStd=0.0, ActionViolationCount=0.0,
        ProjectedActionRatio=0.0,
        RawPhysicalOnly=_num(base, "raw_physical_only", default=_finite_mean([_num(d, "RawPhysicalOnly") for d in traj])),
        LongTermProjectorActive=_num(base, "long_term_projector_active", default=_finite_mean([_num(d, "LongTermProjectorActive") for d in traj])),
        EVDeadlineGuardActive=_num(base, "ev_deadline_guard_active", default=_finite_mean([_num(d, "EVDeadlineGuardActive") for d in traj])),
        BESRecoverabilityGuardActive=_num(base, "bes_recoverability_guard_active", default=_finite_mean([_num(d, "BESRecoverabilityGuardActive") for d in traj])),
        HVACInteriorGuardActive=_num(base, "hvac_interior_guard_active", default=_finite_mean([_num(d, "HVACInteriorGuardActive") for d in traj])),
        LongTermProjectionEnergy=_num(base, "long_term_projection_energy", default=_sum_traj(traj, "LongTermProjectionEnergy", dt=dt)),
        ActionProjectionEnergy=_num(base, "action_projection_energy", default=_sum_traj(traj, "ActionProjectionEnergy", dt=dt)),
        # Action-safety observability.
        ActionCorrectionMagnitude=_num(base, "action_correction_magnitude", default=_finite_mean([_num(d, "ActionCorrectionMagnitude") for d in traj])),
        ActionCorrectionMax=_num(base, "action_correction_max", default=max([_num(d, "ActionCorrectionMagnitude") for d in traj] or [0.0])),
        CorrectionRate=_num(base, "correction_rate", default=_finite_mean([_num(d, "CorrectionRate") for d in traj])),
        SafetyProjectionDistance=_num(base, "safety_projection_distance", default=_finite_mean([_num(d, "SafetyProjectionDistance") for d in traj])),
        RawToCoordCorrection=_num(base, "raw_to_coord_correction", default=_finite_mean([_num(d, "RawToCoordCorrection") for d in traj])),
        CoordToSafeCorrection=_num(base, "coord_to_safe_correction", default=_finite_mean([_num(d, "CoordToSafeCorrection") for d in traj])),
        MeanCoordToSafeCorrection=_num(base, "mean_coord_to_safe_correction", default=_finite_mean([_num(d, "CoordToSafeCorrection") for d in traj])),
        MaxCoordToSafeCorrection=_num(base, "max_coord_to_safe_correction", default=max([_num(d, "CoordToSafeCorrection") for d in traj] or [0.0])),
        GSAOMActiveRate=_num(base, "gsaom_active_rate", default=_finite_mean([_num(d, "GSAOMActive") for d in traj])),
        GSAOMCarbonGuardTriggerRate=_num(base, "gsaom_carbon_guard_trigger_rate", default=_finite_mean([_num(d, "GSAOMCarbonGuardTriggered") for d in traj])),
        CarbonGuardEmissionReduction=_num(base, "carbon_guard_emission_reduction", default=sum([_num(d, "CarbonGuardEmissionReduction") for d in traj])),
        CarbonGuardGridReductionKWh=_num(base, "carbon_guard_grid_reduction_kwh", default=sum([_num(d, "CarbonGuardGridReductionKW") for d in traj]) * dt),
        CarbonGuardEVFlexTrimKWh=_num(base, "carbon_guard_ev_flex_trim_kwh", default=sum([_num(d, "CarbonGuardEVFlexTrimKW") for d in traj]) * dt),
        CarbonGuardBESChargeTrimKWh=_num(base, "carbon_guard_bes_charge_trim_kwh", default=sum([_num(d, "CarbonGuardBESChargeTrimKW") for d in traj]) * dt),
        CarbonGuardResidualExcessKWMean=_num(base, "carbon_guard_residual_excess_kw_mean", default=_finite_mean([_num(d, "CarbonGuardResidualExcessKW") for d in traj])),
    )
    # BES 终端恢复容差（场景级）：>0 时取代全局 bes_final_soc_dev 判定阈值，
    # 与 GSAOM BES 守卫的目标带同源（见 model/constraints/safety.py）。
    _bes_tol = 0.0
    if cfg is not None:
        try:
            _bes_tol = float(cfg.bes_recovery_tolerance or 0.0)
        except Exception:
            _bes_tol = 0.0
    if _bes_tol > 0.0:
        out["BESRecoveryTolerance"] = _bes_tol
    # 逐时累加与配额相减可能残留几个 ULP。只消除浮点舍入误差，保留真实超额。
    if abs(out["CarbonExcess"]) <= 8 * math.ulp(float(out["CarbonQuota"])):
        out["CarbonExcess"] = 0.0
    out.update(feasibility_flags(out, thresholds))
    # A separate scalar for sorting/diagnostic only; not a paper claim.
    out["PaperScore"] = (
        out["NetCost"] + 120.0 * out["ComfortViolation"] + 1.0 * out["EV_TerminalGap"]
        + 1.5 * out["BES_FinalSOCDev"] + 0.05 * out["PeakGrid"]
        + 3000.0 * out["CurtailmentRate"] + 20.0 * out["QueueBacklog"]
    )

    # Add aliases from base summary first, then paper aliases.  This preserves old
    # keys while allowing new scripts to use CamelCase columns.
    if include_aliases:
        for k, v in base.items():
            out.setdefault(k, v)
        for ck, lk in LOWER_ALIAS.items():
            out[lk] = out.get(ck, 0.0)
        out["net_cost"] = out.get("NetCost", 0.0)
        out["paper_net_cost"] = out.get("NetCost", 0.0)
        # Extra aliases used by current scripts.
        out["carbon_tax"] = out.get("CarbonTaxCost", 0.0)
        out["ev_carbon"] = out.get("V2GCredit", 0.0)
        out["load_factor"] = out.get("GridLoadFactor", 0.0) * 100.0
        out["ren"] = out.get("RenewableUsed", 0.0)
        out["ren_curtail"] = out.get("Curtailment", 0.0)
        out["evsat"] = out.get("EV_Satisfaction", 0.0)
        out["bes_end"] = out.get("BES_FinalSOC", 0.0)
        out["bes_min"] = out.get("BES_MinSOC", 0.0)
        out["q_carbon_end"] = out.get("Q_Carbon_Final", 0.0)
        out["q_bes_end"] = out.get("Q_BES_Final", 0.0)
        out["q_peak_end"] = _num(traj[-1], "q_peak", default=0.0)
        out["total_queue_backlog"] = out.get("QueueBacklogFinal", 0.0)
        out["long_term_projection_energy"] = out.get("LongTermProjectionEnergy", 0.0)
        out["action_projection_energy"] = out.get("ActionProjectionEnergy", 0.0)
        out["raw_physical_only"] = out.get("RawPhysicalOnly", 0.0)
        out["score"] = out.get("PaperScore", 0.0)

    # Stable CSV formatting: round numeric values, keep strings/lists intact.
    rounded: Dict[str, Any] = {}
    for k, v in out.items():
        if isinstance(v, (float, int, np.floating, np.integer)):
            y = float(v)
            rounded[k] = round(y, round_digits) if math.isfinite(y) else 0.0
        else:
            rounded[k] = v
    return rounded



def _cost_terms(traj: Sequence[Mapping[str, Any]], base: Mapping[str, Any],
                dt: float) -> Dict[str, Any]:
    """成本口径派生量：净成本 / 电费 / 碳交易与碳税 / 弃电成本 / V2G 碳信用。

    来自 :func:`compute_paper_metrics` 原实现里的成本分解段：先用 enhanced_metrics
    的 base 汇总，取不到时回落到轨迹原始字段（`Price`×`Grid` 等）。
    供主函数组装宽行 dict 时取用；求值顺序与原实现一致。
    """
    # Core values from enhanced_metrics if available; fallback to direct trace fields.
    legacy_net = _num(base, "net_cost", default=np.nan)
    if not math.isfinite(legacy_net):
        ele0 = _sum_traj(traj, "ele_cost", "EleCost", dt=1.0)
        if abs(ele0) < 1e-12:
            ele0 = float(sum(_num(d, "Price") * _num(d, "Grid") * dt for d in traj))
        carbon0 = _sum_traj(traj, "carbon_cost", "CarbonTrade", dt=1.0) + _sum_traj(traj, "carbon_tax", dt=1.0)
        # 兜底路径同样计入弃电成本，取值口径与主路径的 curtail_cost 一致。
        curtail0 = _num(base, "curtail_cost", default=_sum_traj(traj, "curtail_cost", dt=1.0))
        v2g0 = _sum_traj(traj, "r_ev_carbon", "V2GCredit", dt=1.0)
        legacy_net = ele0 + carbon0 + curtail0 - v2g0

    ele = _num(base, "ele_cost", default=np.nan)
    if not math.isfinite(ele) or abs(ele) < 1e-12:
        ele = _sum_traj(traj, "ele_cost", "EleCost", dt=1.0)
        if abs(ele) < 1e-12:
            ele = float(sum(_num(d, "Price") * _num(d, "Grid") * dt for d in traj))
    carbon_trade = _num(base, "carbon_trade_cost", default=_sum_traj(traj, "carbon_cost", "CarbonTrade", dt=1.0))
    carbon_tax = _num(base, "carbon_tax_cost", default=_sum_traj(traj, "carbon_tax", dt=1.0))
    carbon_cost = _num(base, "carbon_cost", default=carbon_trade + carbon_tax)
    curtail_cost = _num(base, "curtail_cost", default=_sum_traj(traj, "curtail_cost", dt=1.0))
    v2g_credit = _num(base, "v2g_credit", default=_sum_traj(traj, "r_ev_carbon", dt=1.0))
    return {
        "legacy_net": legacy_net,
        "ele": ele,
        "carbon_trade": carbon_trade,
        "carbon_tax": carbon_tax,
        "carbon_cost": carbon_cost,
        "curtail_cost": curtail_cost,
        "v2g_credit": v2g_credit,
        "net_cost": float(legacy_net),
    }


def _energy_terms(traj: Sequence[Mapping[str, Any]], base: Mapping[str, Any],
                  dt: float) -> Dict[str, Any]:
    """能量口径派生量：EV 充/放电量与并网购电的均值/标准差。

    来自 :func:`compute_paper_metrics` 原实现里的 EV 电量与并网统计段。
    供主函数组装宽行 dict 时取用（EV_Throughput / EV_V2GRatio / LoadFluctuation
    / GridLoadFactor 都由这里的量算出）。
    """
    ev_ch = _num(base, "ev_ch", default=_sum_traj(traj, "ev_ch", "EVch", dt=dt))
    ev_dis = _num(base, "ev_dis", default=_sum_traj(traj, "ev_dis", "EVdis", dt=dt))
    grid_mean = _num(base, "grid_mean", default=_finite_mean([_num(d, "grid_buy") for d in traj]))
    grid_std = _num(base, "grid_std", default=float(np.std([_num(d, "grid_buy") for d in traj])))
    return {
        "ev_ch": ev_ch,
        "ev_dis": ev_dis,
        "grid_mean": grid_mean,
        "grid_std": grid_std,
    }


def _queue_stats(traj: Sequence[Mapping[str, Any]], base: Mapping[str, Any]) -> Dict[str, Any]:
    """四类 Lyapunov 队列的均值/最大/末值，以及三种队列总量。

    来自 :func:`compute_paper_metrics` 原实现里的队列统计段。
    供主函数组装宽行 dict 时取用（Q_* 与 QueueBacklog* 两组列）。
    """
    _qh_vals = _traj_array_means(traj, "Q_HVAC_mean", "q_hvac")
    q_h_mean = _num(base, "q_hvac_mean", default=_finite_mean(_qh_vals))
    q_h_max = _num(base, "q_hvac_max", default=max(_qh_vals or [0.0]))
    q_h_final = _num(base, "q_hvac_final", default=(_qh_vals[-1] if _qh_vals else 0.0))
    q_b_mean = _num(base, "q_bes_mean", default=_finite_mean([_num(d, "Q_BES") for d in traj]))
    q_b_max = _num(base, "q_bes_max", default=max([_num(d, "Q_BES") for d in traj] or [0.0]))
    q_b_final = _num(base, "q_bes_final", default=_num(traj[-1], "Q_BES"))
    _qe_vals = _traj_array_means(traj, "Q_EV_mean", "q_ev_deadline")
    q_e_mean = _num(base, "q_ev_deadline_mean", default=_finite_mean(_qe_vals))
    q_e_max = _num(base, "q_ev_deadline_max", default=max(_qe_vals or [0.0]))
    q_e_final = _num(base, "q_ev_deadline_final", default=(_qe_vals[-1] if _qe_vals else 0.0))
    q_c_mean = _num(base, "q_carbon_mean", default=_finite_mean([_num(d, "Q_Carbon") for d in traj]))
    q_c_max = _num(base, "q_carbon_max", default=max([_num(d, "Q_Carbon") for d in traj] or [0.0]))
    q_c_final = _num(base, "q_carbon_final", default=_num(traj[-1], "Q_Carbon"))
    return {
        "q_h_mean": q_h_mean, "q_h_max": q_h_max, "q_h_final": q_h_final,
        "q_b_mean": q_b_mean, "q_b_max": q_b_max, "q_b_final": q_b_final,
        "q_e_mean": q_e_mean, "q_e_max": q_e_max, "q_e_final": q_e_final,
        "q_c_mean": q_c_mean, "q_c_max": q_c_max, "q_c_final": q_c_final,
        "queue_mean": q_h_mean + q_b_mean + q_e_mean + q_c_mean,
        "queue_max": q_h_max + q_b_max + q_e_max + q_c_max,
        "queue_final": q_h_final + q_b_final + q_e_final + q_c_final,
    }


def _hvac_carbon_response(traj: Sequence[Mapping[str, Any]], base: Mapping[str, Any],
                          dt: float) -> Dict[str, Any]:
    """HVAC 电-碳响应诊断量：低碳时段充/高碳时段放的比例与综合评分。

    来自 :func:`compute_paper_metrics` 原实现里的 HVAC 电-碳响应段。
    这些量只暴露 HVAC 虚拟充放是否与碳信号对齐，不改变 HVAC 控制本身。
    供主函数组装宽行 dict 时取用。
    """
    _mu_vals = [_num(d, "mu_grid") for d in traj]
    _mu_low_vals = [_num(d, "mu_low", default=float("nan")) for d in traj]
    _mu_high_vals = [_num(d, "mu_high", default=float("nan")) for d in traj]
    _mu_low_clean = [x for x in _mu_low_vals if math.isfinite(x)]
    _mu_high_clean = [x for x in _mu_high_vals if math.isfinite(x)]
    _mu_low = float(np.mean(_mu_low_clean)) if _mu_low_clean else (float(np.quantile(_mu_vals, 0.35)) if _mu_vals else 0.5)
    _mu_high = float(np.mean(_mu_high_clean)) if _mu_high_clean else (float(np.quantile(_mu_vals, 0.70)) if _mu_vals else 0.6)
    hvac_low_carbon_charge_kwh = float(sum(
        _num(d, "hvac_virtual_charge") * dt
        for d in traj if _num(d, "mu_grid") <= _mu_low
    ))
    hvac_high_carbon_release_kwh = float(sum(
        _num(d, "hvac_virtual_discharge") * dt
        for d in traj if _num(d, "mu_grid") >= _mu_high
    ))
    hvac_virtual_charge_total = _num(base, "hvac_virtual_charge", default=_sum_traj(traj, "hvac_virtual_charge", "HVACvch", dt=dt))
    hvac_virtual_discharge_total = _num(base, "hvac_virtual_discharge", default=_sum_traj(traj, "hvac_virtual_discharge", "HVACvdis", dt=dt))
    hvac_low_carbon_charge_ratio = float(hvac_low_carbon_charge_kwh / max(hvac_virtual_charge_total, 1e-9))
    hvac_high_carbon_release_ratio = float(hvac_high_carbon_release_kwh / max(hvac_virtual_discharge_total, 1e-9))
    hvac_carbon_response_score = float(0.5 * hvac_low_carbon_charge_ratio + 0.5 * hvac_high_carbon_release_ratio)
    return {
        "hvac_low_carbon_charge_kwh": hvac_low_carbon_charge_kwh,
        "hvac_high_carbon_release_kwh": hvac_high_carbon_release_kwh,
        "hvac_low_carbon_charge_ratio": hvac_low_carbon_charge_ratio,
        "hvac_high_carbon_release_ratio": hvac_high_carbon_release_ratio,
        "hvac_carbon_response_score": hvac_carbon_response_score,
    }


def _ev_recoverability_stats(traj: Sequence[Mapping[str, Any]],
                              base: Mapping[str, Any]) -> Dict[str, Any]:
    """EV 截止期/可恢复性/松弛度的派生统计量。

    来自 :func:`compute_paper_metrics` 原实现里的 EV deadline-aware
    recoverability diagnostics 段。
    供主函数组装宽行 dict 时取用（EV_DeadlineDeficit* /
    EV_RecoverabilityPressure* / EV_Laxity* 三组列）。
    """
    _ev_deadline_def_vals = _traj_array_means(traj, "ev_deadline_deficit_by_type")
    _ev_pressure_vals = _traj_array_means(traj, "ev_recoverability_pressure_by_type")
    _ev_lax_mean_vals = _traj_array_means(traj, "ev_laxity_by_type")
    _ev_lax_norm_vals = _traj_array_means(traj, "ev_laxity_norm_by_type")
    _ev_lax_min_vals: List[float] = []
    for _d in traj:
        _arr = parse_floats(_get(_d, "ev_laxity_by_type", default=""))
        if _arr:
            _ev_lax_min_vals.append(float(np.min([fval(x, np.nan) for x in _arr])))
    ev_deadline_def_mean = _num(base, "ev_deadline_deficit_mean", default=_finite_mean(_ev_deadline_def_vals))
    ev_deadline_def_max = _num(base, "ev_deadline_deficit_max", default=max(_ev_deadline_def_vals or [0.0]))
    ev_recover_pressure_mean = _num(base, "ev_recoverability_pressure_mean", default=_finite_mean(_ev_pressure_vals))
    ev_recover_pressure_max = _num(base, "ev_recoverability_pressure_max", default=max(_ev_pressure_vals or [0.0]))
    ev_laxity_mean = _num(base, "ev_laxity_mean", default=_finite_mean(_ev_lax_mean_vals))
    ev_laxity_min = _num(base, "ev_laxity_min", default=min(_ev_lax_min_vals or [0.0]))
    ev_laxity_norm_mean = _num(base, "ev_laxity_norm_mean", default=_finite_mean(_ev_lax_norm_vals))
    return {
        "ev_deadline_def_mean": ev_deadline_def_mean,
        "ev_deadline_def_max": ev_deadline_def_max,
        "ev_recover_pressure_mean": ev_recover_pressure_mean,
        "ev_recover_pressure_max": ev_recover_pressure_max,
        "ev_laxity_mean": ev_laxity_mean,
        "ev_laxity_min": ev_laxity_min,
        "ev_laxity_norm_mean": ev_laxity_norm_mean,
    }


def _vec_corr_components(traj: Sequence[Mapping[str, Any]],
                         raw_key: str = "decoded_actor_action",
                         coord_key: str = "coord_action") -> Dict[str, float]:
    """Decompose Phase-1 raw-to-coordinate correction by aggregate resource.

    Aggregate action order: [HVAC_ch, HVAC_dis, BES_ch, BES_dis, EV_flex, EV_v2g].
    Diagnostic only; it does not imply a certified GSAOM shield.
    """
    hvac_vals: List[float] = []
    bes_vals: List[float] = []
    ev_vals: List[float] = []
    total_vals: List[float] = []
    for d in traj:
        raw = parse_floats(_get(d, raw_key, default=""))
        coord = parse_floats(_get(d, coord_key, default=""))
        if len(raw) < 6 or len(coord) < 6:
            continue
        diff = np.abs(np.asarray(coord[:6], dtype=float) - np.asarray(raw[:6], dtype=float))
        hvac = float(np.sum(diff[0:2]))
        bes = float(np.sum(diff[2:4]))
        ev = float(np.sum(diff[4:6]))
        total = float(np.sum(diff))
        hvac_vals.append(hvac); bes_vals.append(bes); ev_vals.append(ev); total_vals.append(total)
    total_mean = _finite_mean(total_vals)
    return dict(
        HVAC_RawToCoordCorrection=_finite_mean(hvac_vals),
        HVAC_RawToCoordCorrectionMax=max(hvac_vals or [0.0]),
        BES_RawToCoordCorrection=_finite_mean(bes_vals),
        EV_RawToCoordCorrection=_finite_mean(ev_vals),
        HVAC_CorrectionShare=float(_finite_mean(hvac_vals) / max(total_mean, 1e-9)),
    )


def _ev_soc_completion_from_env(traj: Sequence[Mapping[str, Any]], env: Any = None) -> Tuple[str, str, float]:
    """Return EV SOC end/min strings and mean completion rate using env.ev.types if available."""
    if not traj:
        return "", "", 0.0
    ev_soc_end = parse_floats(_last(traj, "ev_soc_end", "EVsocEnd", "EV_SOC_End", default=""))
    ev_soc_min = parse_floats(_last(traj, "ev_soc_min", "EVsocMin", "EV_SOC_Min", default=""))
    if not ev_soc_end:
        return "", "", 0.0
    completion: List[float] = []
    ev_types = getattr(getattr(env, "ev", None), "types", []) if env is not None else []
    for i, end in enumerate(ev_soc_end):
        if i < len(ev_types):
            # type tuple in current code: (..., capacity_per_vehicle, n_vehicles, ..., target_ratio, min_ratio)
            try:
                cap = float(ev_types[i][1]) * float(ev_types[i][2])
                ref = float(ev_types[i][6]) * cap
            except Exception:
                ref = max(end, 1.0)
        else:
            # Fallback: if no model is available, approximate from final ref gap.
            ref = max(end + fval(_last(traj, "ev_ref_gap_snapshot", "EVrefGap", default=0.0)), 1.0)
        completion.append(max(0.0, min(1.2, float(end) / max(ref, 1e-9))))
    return (
        ",".join(str(round(x, 3)) for x in ev_soc_end),
        ",".join(str(round(x, 3)) for x in ev_soc_min),
        float(np.mean(completion)) if completion else 0.0,
    )


def _base_summary(traj: Sequence[Mapping[str, Any]], cfg: Any = None, env: Any = None) -> Dict[str, Any]:
    # If rows already look like enhanced/paper trace rows, do not feed them back
    # into enhanced_metrics.summarize_trajectory(), because that function expects
    # raw env info keys such as grid_buy/ev_ch/q_soc.
    if traj and ("Grid" in traj[0] or "grid_power" in traj[0] or "Hour" in traj[0]):
        return {}
    if summarize_trajectory is not None:
        try:
            return dict(summarize_trajectory(traj, cfg=cfg, env=env))
        except Exception:
            note_failure(env, "metrics.compute.paper._base_summary")
            pass
    return {}
