# -*- coding: utf-8 -*-
"""三维有符号净动作的契约钉。

动作布局：
    自由度（3）  HVAC 净 / BES 净 / EV 净
    设备接口（6）HVAC 充·放 / BES 充·放 / EV 充·放

每个自由度用���个 [-1,1] 的有符号量表示"方向 + 幅度"，解码时拆成正负两路，
因此同一资源在结构上不可能同时充放电。旧版是 4 个自由度（HVAC 净、BES 净、
EV 弹性充电预算、EV V2G 预算），EV 两路各自独立、可以同时非零。
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from parkies.agents.networks import BudgetActor


def test_freedom_count_is_half_of_device_interface():
    assert BudgetActor(8, 6, 16).net[-2].out_features == 3
    assert BudgetActor(8, 4, 16).net[-2].out_features == 2


def test_each_freedom_decodes_to_a_mutually_exclusive_pair():
    latent = torch.tensor([[.6, -.3, -.2]])
    out = BudgetActor.decode(latent)
    assert out.shape == (1, 6)
    assert float(out[0, 0]) > 0 and float(out[0, 1]) == 0
    assert float(out[0, 2]) == 0 and float(out[0, 3]) > 0
    # EV 合并成一个有符号净量：充放电互斥。
    assert float(out[0, 4]) == 0 and float(out[0, 5]) > 0


def test_decode_keeps_magnitude_and_sign():
    latent = torch.tensor([[.6, -.3, -.2]])
    out = BudgetActor.decode(latent)
    # 净量 = 充 - 放，与自由度一一对应。
    assert pytest.approx(0.6, abs=1e-6) == float(out[0, 0] - out[0, 1])
    assert pytest.approx(-0.3, abs=1e-6) == float(out[0, 2] - out[0, 3])
    assert pytest.approx(-0.2, abs=1e-6) == float(out[0, 4] - out[0, 5])


def test_sign_flip_swaps_the_two_sides():
    latent = torch.tensor([[.6, -.3, -.2]])
    out = BudgetActor.decode(latent)
    flipped = BudgetActor.decode(-latent)
    for j in (0, 2, 4):
        assert float(flipped[0, j]) == float(out[0, j + 1])
        assert float(flipped[0, j + 1]) == float(out[0, j])


def test_decode_is_differentiable_into_every_freedom():
    latent = torch.tensor([[.6, -.3, -.2]], requires_grad=True)
    BudgetActor.decode(latent).sum().backward()
    # 每个自由度都有非零梯度：正侧给 +1，负侧给 -1。
    assert latent.grad is not None
    assert torch.all(latent.grad.abs() > 0)


def test_environment_still_expects_six_device_channels():
    from parkies.framework.setup import make_env

    cfg, env = make_env(2024)
    assert cfg.action_dim == 6
    action = np.zeros(cfg.action_dim, dtype=np.float32)
    env.reset()
    env.step(action)
