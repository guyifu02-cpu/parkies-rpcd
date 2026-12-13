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
        # 有符号净动作的两侧共用一个自由度。方向相反时仍需有越过零点的梯度。
        def net(x):
            return torch.cat((x[:, :4:2] - x[:, 1:4:2], x[:, 4:]), dim=1)

        pred, target = net(pred), net(target)
        mask = torch.cat((torch.maximum(mask[:, :4:2], mask[:, 1:4:2]), mask[:, 4:]), dim=1)
    count = mask.sum()
    if count.item() <= 0:
        return None
    return ((pred - target).square() * mask).sum() / count
