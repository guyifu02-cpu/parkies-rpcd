"""把安全层的物理功率换算成策略预算，供经验回放使用。"""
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


def _target(actor, physical, capacities, must_charge, before):
    """无容量维度不参与净动作拟合。EV 只学习强制充电以外的预算。"""
    target = np.zeros_like(actor) if before else actor.copy()
    mask = np.zeros_like(actor)
    for j, (power, cap) in enumerate(zip(physical, capacities)):
        if cap <= 1e-6:
            continue
        floor = must_charge if j == 4 else 0.
        target[j] = min(max((power - floor) / cap, 0.), 1.)
        # 仅蒸馏安全层实际改变的预算。旧轨迹缺少投影输入时，以提交动作作参照。
        previous = min(max((before[j] - floor) / cap, 0.), 1.) if j < len(before) else actor[j]
        mask[j] = float(abs(target[j] - previous) > 1e-6)
    return dict(safe_actor_target=target.tolist(), safe_actor_target_mask=mask.tolist())


def replay_payload(raw, info):
    """训练回放只保存归一化目标和有效容量掩码。"""
    actor = np.asarray(raw, dtype=float).reshape(-1)
    caps = _vector(info, "GSAOMActorCapacityVector") or [to_float(info.get(k)) for k in _CAPACITIES]
    safe = _vector(info, "GSAOMOutputSafeAction", "executed_action")
    before = _vector(info, "GSAOMInputCoordAction")
    return _target(actor, safe, caps[:actor.size], to_float(info.get("ges_ev_must_ch")), before)
