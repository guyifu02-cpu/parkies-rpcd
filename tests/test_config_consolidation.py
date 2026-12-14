"""跨场景配置边界与旧参数归一化。"""
import pytest

from experiments import EXPERIMENTS
from parkies.framework.setup import make_cfg


def test_all_registered_cases_allow_both_config_profiles():
    for exp in EXPERIMENTS.values():
        for case in exp.resolve_cases():
            overrides = {**exp.base(None), **case.overrides}
            for ly in (False, True):
                cfg = make_cfg(2024, lyapunov_enabled=ly, overrides=overrides)
                assert cfg.lyapunov_enabled == ly
                if not ly:
                    assert not cfg.aggregate_resource_action
                    assert not cfg.ev_deadline_recoverability_guard


def test_method_profile_is_consistent_with_overrides():
    cfg = make_cfg(2024, overrides={"lyapunov": {"lyapunov_enabled": False}},
                   allow_constant_overrides=True)
    assert not cfg.aggregate_resource_action
    with pytest.raises(ValueError, match="lyapunov_enabled"):
        make_cfg(2024, False, overrides={"lyapunov_enabled": True})


def test_ev_margin_has_one_canonical_name():
    old = "ev_v2g_recover_margin_default_unlocked"
    new = "ev_v2g_recover_margin_effective"
    cfg = make_cfg(2024, overrides={old: .03})
    assert cfg.ev_v2g_recover_margin_effective == .03
    assert not hasattr(cfg, old)
    for overrides in ({old: .03, new: .07}, {new: .07, old: .03}):
        with pytest.raises(ValueError, match="Duplicate"):
            make_cfg(2024, overrides=overrides)


def test_reject_obsolete_threshold_and_invalid_signal():
    for name, value in (("mv_balance_tolerance_kw", 5.), ("omit_signal", "RP")):
        with pytest.raises(ValueError, match=name):
            make_cfg(2024, overrides={name: value})
