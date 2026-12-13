"""把协调器与安全层的物理功率换算成策略预算，供回放和轨迹导出共用。"""
import numpy as np

from parkies.core.numeric import parse_floats, to_float

_CAPACITIES = ("ges_hvac_ch_max", "ges_hvac_dis_max", "ges_bes_ch_max",
               "ges_bes_dis_max", "ges_ev_flex_ch_max", "ges_ev_dis_max")


def _vector(info, *keys):
    for key in keys:
        values = parse_floats(info.get(key))
        if values:
            return values
    return []


def _target(actor, physical, capacities, must_charge):
    """没有容量的维度保留原动作并屏蔽。EV 只学习强制充电以外的预算。"""
    target = actor.copy()
    mask = np.zeros_like(actor)
    for j, (power, cap) in enumerate(zip(physical, capacities)):
        if cap <= 1e-6:
            continue
        if j == 4:
            power = max(power - must_charge, 0.)
        target[j] = min(max(power / cap, 0.), 1.)
        mask[j] = 1.
    mse = np.sum((target - actor) ** 2 * mask) / max(mask.sum(), 1.)
    return target.tolist(), mask.tolist(), float(mse)


def actor_targets(raw, info):
    """两个教师共用同一组容量，沿用安全层的有效维度掩码。"""
    actor = np.asarray(raw, dtype=float).reshape(-1)
    caps = _vector(info, "GSAOMActorCapacityVector") or [to_float(info.get(k)) for k in _CAPACITIES]
    caps = caps[:actor.size]
    must = to_float(info.get("ges_ev_must_ch"))
    coord = _vector(info, "GSAOMInputCoordAction", "coord_action")
    safe = _vector(info, "GSAOMOutputSafeAction", "executed_action")
    c, _, c_mse = _target(actor, coord, caps, must)
    s, mask, s_mse = _target(actor, safe, caps, must)
    return dict(actor_action=actor.tolist(), coord_action=coord, safe_action=safe,
                coord_actor_target=c, safe_actor_target=s, safe_actor_target_mask=mask,
                coord_actor_target_mse=c_mse, safe_actor_target_mse=s_mse)


def replay_payload(raw, action, info):
    data = actor_targets(raw, info)
    coord, safe = data["coord_action"], data["safe_action"]
    delta = _vector(info, "GSAOMDeltaAction")
    if not delta and len(coord) == len(safe):
        delta = [s - c for s, c in zip(safe, coord)]
    data.update(env_input_action=np.asarray(action, dtype=float).reshape(-1).tolist(),
                raw_action=_vector(info, "decoded_actor_action", "raw_action"), delta_action=delta,
                correction_norm=to_float(info.get("GSAOMCorrectionMagnitude", info.get(
                    "CoordToSafeCorrection", info.get("ActionCorrectionMagnitude")))))
    for scope in ("Final", "Path"):
        for stage in ("Raw", "Coord", "Executed"):
            value = info.get(f"{stage}{scope}ViolationFOM", info.get(f"{stage}ViolationFOM"))
            data[f"{stage.lower()}_{scope.lower()}_violation_fom"] = to_float(value)
    return data
