"""钉住"第 1 批死代码清理"的边界：被删的量确实不存在，被保留的输出列仍然产出。

对应 docs/优化分析_第六轮.md 第 3.2 / 5.1 节：本批删掉的是"算了但没人用"的
量、恒不生效的分支和只声明不使用的字段；论文图表需要的指标列一个都不动。

三组断言：
1. 被删的量确实不存在（死方法 / 状态字段 / env 计数器 / 死分支源码）；
2. 仍在使用的碳机制接口没被误删（avoided_emission、carbon_tax_cost 等）；
3. 依赖 r_ev_carbon / carbon_tax 的输出列（v2g_credit -> NetCost、碳税列）仍然产出。
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from parkies.framework.setup import make_env
from parkies.metrics import schema as MS
from parkies.metrics.trajectory_export import summarize_trajectory
from parkies.model import dispatch
from parkies.model.phases_state import CarbonState, RewardState
from parkies.model.physics.carbon import CarbonLedger, CarbonLoadController
from parkies.model.resources import bes as _bes


#: 本批删除的 env 计数器（只累加不读，全仓无读取点）
DEAD_ENV_COUNTERS = (
    # 第 3 项：6 个只累加不读的 EV 碳计数器
    "ev_green_bank",
    "ev_avoided_emission_cum",
    "ev_low_carbon_charge_cum",
    "ev_charge_energy_cum_for_ratio",
    "ev_high_carbon_discharge_cum",
    "ev_discharge_energy_cum_for_ratio",
    # 顺带清理：同样只写不读的 HVAC / EV / SOC 跟踪量
    "hvac_virtual_charge_cum",
    "hvac_virtual_discharge_cum",
    "hvac_carbon_shift_cum",
    "cum_ev_ch",
    "cum_ev_dis",
    "ev_soc_end",
    "ev_soc_min_reached",
    "bes_soc_min_reached",
    "bes_soc_end",
)

#: 本批删除的状态字段：(dataclass, 字段名)
DEAD_STATE_FIELDS = (
    (RewardState, "baseline_ev_carbon_action_bias"),
    (CarbonState, "ev_avoided_emission"),
    (CarbonState, "ev_charge_mus"),
    (CarbonState, "ev_charge_energies"),
)

# ---------------------------------------------------------------- 1. 被删的量


def test_dead_method_removed():
    """CarbonLedger.carbon_aware_charge_ratio 全仓 0 调用。"""
    assert not hasattr(CarbonLedger, "carbon_aware_charge_ratio")
    assert "carbon_aware_charge_ratio" not in inspect.getsource(CarbonLedger)


@pytest.mark.parametrize("cls,name", DEAD_STATE_FIELDS,
                         ids=lambda v: getattr(v, "__name__", v))
def test_dead_state_field_removed(cls, name):
    """只声明、从未写也从未读的状态字段。"""
    assert name not in set(cls.__dataclass_fields__)
    assert name not in getattr(cls, "__slots__", ())


def test_env_has_no_dead_counters():
    """env 上不再挂只累加不读的计数器（复位前后都确认）。"""
    _, env = make_env(2024, lyapunov_enabled=True, ly_safety_layer=True)
    for name in DEAD_ENV_COUNTERS:
        assert not hasattr(env, name), name
    env.reset()
    for name in DEAD_ENV_COUNTERS:
        assert not hasattr(env, name), name


def test_prepare_actions_has_no_full_branch():
    """safe_mode 恒为 "lite"，dispatch._prepare_actions 的 "full" 分支已删。"""
    src = inspect.getsource(dispatch._prepare_actions)
    assert chr(34) + "full" + chr(34) not in src
    assert "safe_mode ==" not in src


def test_carbon_quota_step_has_no_hourly_compat_branch():
    """carbon_hourly_quota 字段已不存在，quota_step 只走日配额/horizon。"""
    src = inspect.getsource(CarbonLoadController.quota_step)
    assert "carbon_hourly_quota" not in src
    assert "hasattr" not in src


# ------------------------------------------------- 2. 仍在使用的机制没被误删


def test_kept_carbon_interfaces():
    """仍被其它层读取的碳机制接口必须保留。"""
    assert hasattr(CarbonLedger, "avoided_emission")
    assert hasattr(CarbonLedger, "source_intensity")
    assert hasattr(CarbonLedger, "update_storage_intensity")
    assert hasattr(CarbonLoadController, "carbon_tax_cost")
    assert hasattr(CarbonLoadController, "incremental_trade_cost")
    assert hasattr(_bes, "guard_recovery")


def test_bes_guard_recovery_lite_semantics_unchanged():
    """lite 模式的 1e-9 正缺口阈值与放电上限保持不变（生产路径）。"""
    from parkies.model.config import BESConfig

    cfg = BESConfig(eta_ch=1.0)
    soc = cfg.bes_soc_ref - 5e-10
    bc, bd, floor, future, required = _bes.guard_recovery(
        cfg, soc, 0, 1.0, "lite", -1.0, 0.0, 100.0
    )
    assert bc == 0.0
    assert bd == 0.0
    assert required > 0.0


# ------------------------------------------------ 3. 论文需要的输出列仍然产出


def _short_rollout(n_steps: int = 3):
    cfg, env = make_env(2024, lyapunov_enabled=True, ly_safety_layer=True)
    traj = []
    for _ in range(n_steps):
        _, _, _, info = env.step(np.zeros(cfg.action_dim))
        traj.append(info)
    return cfg, env, traj


def test_v2g_credit_and_carbon_tax_info_keys_still_produced():
    """r_ev_carbon / carbon_tax 两个 info 键必须仍在（trajectory_export 消费它们）。"""
    _, _, traj = _short_rollout()
    for info in traj:
        assert "r_ev_carbon" in info
        assert "carbon_tax" in info
        # 绿色银行扩展删除后 V2G 碳信用恒为 0（与删除前 carbon_load_core 主路径一致）
        assert float(info["r_ev_carbon"]) == 0.0
        assert float(info["carbon_tax"]) == 0.0


def test_trajectory_summary_still_exports_net_cost():
    """v2g_credit / 碳税仍参与 NetCost 的合成，列名不变。"""
    cfg, env, traj = _short_rollout()
    summary = summarize_trajectory(traj, cfg, env)
    assert "net_cost" in summary
    assert np.isfinite(float(summary["net_cost"]))
    assert "NetCost" in MS.PAPER_COLUMNS
    assert "CO2" in MS.PAPER_COLUMNS
    assert "CarbonExcess" in MS.PAPER_COLUMNS