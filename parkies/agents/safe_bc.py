"""只在有效维度上拟合最终安全动作，权重由训练配置给定。"""
import torch


def masked_loss(pred, meta):
    pairs = [meta.get(k) for k in ("safe_actor_target", "safe_actor_target_mask")]
    if any(not isinstance(p, tuple) or len(p) != 2 for p in pairs):
        return None
    (target, rows), (valid, masks) = [
        tuple(torch.as_tensor(x, dtype=pred.dtype, device=pred.device) for x in pair) for pair in pairs
    ]
    if target.shape != pred.shape or valid.shape != pred.shape:
        return None
    if rows.shape != (len(pred), 1) or masks.shape != rows.shape:
        return None
    mask = valid.clamp(0., 1.) * (rows * masks).clamp(0., 1.)
    if pred.shape[1] in (4, 6):
        # 每一对通道是同一自由度的正负两路（充/放）。监督目标必须还原成
        # 有符号净量，否则设备接口（6 维）与自由度数（3 维）量纲不一致；
        # EV 两路同理：安全层给的是逐车动作，净量才是策略能表达的形式。
        def net(x):
            parts = [x[:, 0:1] - x[:, 1:2], x[:, 2:3] - x[:, 3:4]]
            if x.shape[1] == 6:
                parts.append(x[:, 4:5] - x[:, 5:6])
            return torch.cat(parts, dim=1)

        def pair_mask(m):
            parts = [torch.maximum(m[:, 0:1], m[:, 1:2]), torch.maximum(m[:, 2:3], m[:, 3:4])]
            if m.shape[1] == 6:
                parts.append(torch.maximum(m[:, 4:5], m[:, 5:6]))
            return torch.cat(parts, dim=1)

        pred, target = net(pred), net(target)
        mask = pair_mask(mask)
    count = mask.sum()
    if count.item() <= 0:
        return None
    return ((pred - target).square() * mask).sum() / count
