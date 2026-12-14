"""聚合预算的探索、投影监督及反向传播契约。"""
import pytest
import torch

from parkies.agents.ddpg import DDPGConfig
from parkies.agents.networks import BudgetActor
from parkies.agents.safe_bc import masked_loss
from parkies.framework.setup import make_cfg
from parkies.framework.supervision import replay_payload


def _meta(raw, before, after, caps):
    row = replay_payload(raw, dict(GSAOMActorCapacityVector=caps, ges_ev_must_ch=12,
                                   GSAOMInputCoordAction=before, GSAOMOutputSafeAction=after))
    return {k: ([v], [[1.]]) for k, v in row.items()}


@pytest.mark.parametrize("dim", [4, 6])
def test_no_safety_intervention_has_no_teacher(dim):
    # 预算与协调后的物理量不同，但安全投影未改变协调结果。
    physical = [1., 0., 0., 7., 19., 3.][:dim]
    meta = _meta([.8, 0., .9, 0., .2, .1][:dim], physical, physical, [10.] * dim)
    assert masked_loss(torch.ones(1, dim), meta) is None


def test_net_loss_crosses_direction_and_masks_other_resources():
    # BES 必须从放电转为充电，另一侧物理容量为零时不能引入旧动作。
    meta = _meta([.3, 0., 0., .4], [1., 0., 0., 0.], [1., 0., 5., 0.], [10., 10., 10., 0.])
    latent = torch.tensor([[.3, -.4]], requires_grad=True)
    loss = masked_loss(BudgetActor.decode(latent), meta)
    assert loss.item() == pytest.approx(.9 ** 2)
    loss.backward()
    torch.testing.assert_close(latent.grad, torch.tensor([[0., -1.8]]))


def test_mandatory_charge_not_a_learned_correction():
    # EV 两路是同一自由度的正负两面，监督目标按净量比较：
    # 强制充电被扣掉后只剩 V2G 0.2，净量目标就是 -0.2。
    meta = _meta([0.] * 6, [0., 0., 0., 0., 0., 4.], [0., 0., 0., 0., 12., 2.], [10.] * 6)
    pred = torch.ones(1, 6, requires_grad=True)
    loss = masked_loss(pred, meta)
    assert loss.item() == pytest.approx(.2 ** 2)
    loss.backward()
    torch.testing.assert_close(pred.grad, torch.tensor([[0., 0., 0., 0., .4, -.4]]))


def test_paper_noise_schedule_does_not_change_baseline():
    cfg = make_cfg(2024)
    budget = DDPGConfig.from_cfg(cfg, safe_bc=True)
    plain = DDPGConfig.from_cfg(cfg, safe_bc=False)
    assert (budget.noise_std_init, budget.noise_std_min) == (.35, .04)
    assert (plain.noise_std_init, plain.noise_std_min) == (.14, .035)
    assert not plain.safe_bc_enabled
