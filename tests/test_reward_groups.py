# -*- coding: utf-8 -*-
"""奖励四组分量的回归测试。

标量目标 = -(经济 econ + 碳排放 carbon + 约束漂移 drift + 必要终端惩罚 terminal)。

防的回归：
1. 标量目标被改回"一个长表达式"：四组边界漂移、某项被漏加或重复加；
2. 被移除的 EV 重复惩罚项又混回标量目标；
3. 基线路径（论文表 4-7 对照口径）被一起改掉；
4. 被移除项的诊断量不再产出（论文图表缺列）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import parkies.model.phases as phases  # noqa: E402
from helpers import make_env as _make_env  # noqa: E402

#: 论文协议下基线档（论文表 4-7 对照口径）的奖励序列钉值。
#: 基线分支不在四组收敛范围内：这组数字必须与重构前逐位一致。
BASELINE_REWARD_PIN = (
    -41.13252226212836,
    -40.30887949064257,
    -40.73215703297234,
    -40.561783451120625,
)

def _steps(cfg, env, n: int, action=None):
    """跑 n 步并抓取每步的 RewardState / ResourceState / CarbonState / QueueState。"""
    captured = []
    original = phases.compute_reward

    def _spy(ctx, intent, res, carbon, queues, costs):
        original(ctx, intent, res, carbon, queues, costs)
        captured.append((costs, res, carbon, queues, ctx))

    phases.compute_reward = _spy
    try:
        out = []
        for _ in range(int(n)):
            a = np.zeros(int(cfg.action_dim), dtype=float) if action is None else action
            _obs, reward, _done, info = env.step(a)
            costs, res, carbon, queues, ctx = captured[-1]
            out.append((float(reward), info, costs, res, carbon, queues, ctx))
    finally:
        phases.compute_reward = original
    return out


def test_reward_state_declares_four_group_fields():
    """RewardState 必须声明 econ/carbon/drift/terminal 四个分量字段。"""
    from parkies.model.phases_state import RewardState

    fields = RewardState.__dataclass_fields__
    for name in ("r_econ", "r_carbon", "r_drift", "r_terminal"):
        assert name in fields, f"RewardState 缺少分量字段 {name}"
    # 未写入前默认 0.0：基线路径不写分量，读它不会抛 AttributeError。
    assert float(RewardState().r_econ) == 0.0


def test_reward_is_negative_sum_of_four_groups():
    """reward = -(econ + carbon + drift + terminal)，四组必须恰好覆盖全部目标项。"""
    cfg, env = _make_env(True, {})
    env.reset()
    for reward, _info, costs, _res, _carbon, _queues, _ctx in _steps(cfg, env, 3):
        total = float(costs.r_econ) + float(costs.r_carbon) + float(costs.r_drift) + float(costs.r_terminal)
        assert reward == pytest.approx(-total, abs=1e-9)


def test_group_membership_matches_the_declared_formulas():
    """四组内部归属必须与声明口径一致（防止某项被挪组或漏加）。"""
    cfg, env = _make_env(True, {})
    env.reset()
    steps = _steps(cfg, env, 2)
    for reward, info, costs, res, carbon, queues, ctx in steps:
        dt = float(cfg.dt)
        # 经济组：购电成本 + 弃电 + 退化成本 + 动作平滑 + 电网峰值/爬坡软惩罚。
        known_econ = (
            float(cfg.V_medium) * (float(info["ele_cost"]) / float(cfg.cost_scale))
            + float(info["curtail_obj"])
            + float(info["grid_peak_soft"])
            + float(info["grid_ramp_soft"])
        )
        # 平滑项与退化成本都非负，故经济组不小于已知部分。
        assert float(costs.r_econ) >= known_econ - 1e-3
        assert float(costs.r_econ) - known_econ <= 10.0
        # 碳组：碳账本目标（carbon_load_core 为真时）。
        assert float(costs.r_carbon) == pytest.approx(float(info["carbon_objective"]), abs=1e-9)
        # 约束漂移组：队列耦合漂移 + HVAC 队列漂移 + BES 瞬时 SOC 偏差 + 协调裁剪。
        expected_drift = (
            float(info["d_coupled"]) / float(cfg.drift_scale)
            + float(info["hvac_soc_drift_cost"])
            + float(cfg.soc_instant_w) * (float(info["soc_error"]) / float(cfg.soc_scale)) ** 2 * dt
            + float(info["coord_trim_pen"])
        )
        assert float(costs.r_drift) == pytest.approx(expected_drift, abs=1e-5)
        # 终端组：离站缺口终端惩罚；末时段另加 2 倍日末 BES 偏差。
        expected_terminal = float(costs.c_terminal) * float(res.terminal_gap)
        if int(ctx.t) == int(cfg.horizon) - 1:
            expected_terminal += 2.0 * float(res.bes_terminal_dev)
        assert float(costs.r_terminal) == pytest.approx(expected_terminal, abs=1e-9)
        assert reward == pytest.approx(
            -(float(costs.r_econ) + float(costs.r_carbon) + float(costs.r_drift) + float(costs.r_terminal)),
            abs=1e-9,
        )


def test_terminal_group_only_adds_bes_deviation_at_last_step():
    """日末 BES 偏差惩罚只能出现在末时段（否则会变成每步惩罚）。"""
    cfg, env = _make_env(True, {})
    env.reset()
    steps = _steps(cfg, env, int(cfg.horizon))
    for _reward, _info, costs, res, _carbon, _queues, ctx in steps:
        expected = float(costs.c_terminal) * float(res.terminal_gap)
        if int(ctx.t) == int(cfg.horizon) - 1:
            expected += 2.0 * float(res.bes_terminal_dev)
        assert float(costs.r_terminal) == pytest.approx(expected, abs=1e-9)


def test_baseline_path_is_untouched():
    """基线路径（论文表 4-7 对照口径）不得参与四组收敛：奖励逐位不变。"""
    cfg, env = _make_env(False, {})
    env.reset()
    steps = _steps(cfg, env, len(BASELINE_REWARD_PIN))
    assert int(steps[0][1]["BaselineInstantReward"]) == 1
    for (reward, _info, costs, _res, _carbon, _queues, _ctx), pinned in zip(steps, BASELINE_REWARD_PIN):
        assert reward == pytest.approx(pinned, abs=1e-9), "基线口径的奖励被改动了"
        # 基线分支不写四组分量（默认 0.0）。
        assert float(costs.r_econ) == 0.0
        assert float(costs.r_carbon) == 0.0
        assert float(costs.r_drift) == 0.0
        assert float(costs.r_terminal) == 0.0
