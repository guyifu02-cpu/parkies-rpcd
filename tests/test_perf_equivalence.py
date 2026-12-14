# -*- coding: utf-8 -*-
"""性能改造的逐位等价性测试。

三处热点做了缓存 / 向量化，但不得改变任何数值：

* ``parkies/model/resources/ev.py``：恢复窗口的逐时段电网余量改为批量计算；
* ``parkies/model/resources/hvac.py``：HVAC 中性基线改为一次 (N, n_buildings) 计算；
* ``parkies/model/coordination/signals.py``：RPCD 六个分位阈值按曲线内容签名缓存。

参考实现只放在测试里：用 monkeypatch 关掉缓存入口，让生产代码退回逐点计算，
再逐步比对观测 / reward / info 的每一个数值（浮点按位比较）。
"""
from __future__ import annotations

import numpy as np
import pytest

from parkies.framework.policies import rule_policy
from parkies.framework.setup import make_env
from parkies.model.coordination import signals as sig_mod
from parkies.model.resources import ev as ev_res
from parkies.model.resources import hvac as hv_mod

STEPS = 6


def _boom(*_args, **_kwargs):
    """让批处理入口失败，生产代码应自动退回逐点参考路径。"""
    raise RuntimeError("cache disabled for the reference implementation")


def _uncached_thresholds(env, stop):
    """绕过阈值缓存的重算版本（参考实现）。"""
    sig_mod._RPCD_THRESHOLD_CACHE.clear()
    return sig_mod._compute_profile_thresholds(env, stop)


def _rollout(env, steps: int = STEPS):
    """按 rule 策略跑若干步，返回 (obs, reward, info) 列表。"""
    obs = env.reset()
    obs_list, rew_list, info_list = [obs], [], []
    for _ in range(steps):
        action = rule_policy(obs, env, env.t)
        obs, reward, done, info = env.step(action)
        obs_list.append(obs)
        rew_list.append(reward)
        info_list.append(info)
    return obs_list, rew_list, info_list


def _two_episodes(env, steps: int = 4):
    """连跑两段（中间 reset），用于检查缓存不会跨 episode 污染。"""
    obs1, rew1, info1 = _rollout(env, steps=steps)
    obs2, rew2, info2 = _rollout(env, steps=steps)
    return obs1 + obs2, rew1 + rew2, info1 + info2


def _assert_same_value(a, b, path: str) -> None:
    """逐位比较两个 info 数值（浮点按十六进制位模式比较）。"""
    if isinstance(a, dict) or isinstance(b, dict):
        assert isinstance(a, dict) and isinstance(b, dict), path
        assert sorted(a.keys()) == sorted(b.keys()), path
        for key in sorted(a.keys()):
            _assert_same_value(a[key], b[key], "%s.%s" % (path, key))
        return
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        assert isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)), path
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same_value(x, y, "%s[%d]" % (path, i))
        return
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=path)
        return
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        assert bool(a) == bool(b), path
        return
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        assert float(a).hex() == float(b).hex(), path
        return
    assert a == b, path


def _assert_same_rollout(fast, ref) -> None:
    obs_f, rew_f, info_f = fast
    obs_r, rew_r, info_r = ref
    assert len(obs_f) == len(obs_r)
    for i, (a, b) in enumerate(zip(obs_f, obs_r)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b),
                                       err_msg="obs[%d]" % i)
    for i, (a, b) in enumerate(zip(rew_f, rew_r)):
        assert float(a).hex() == float(b).hex(), "reward[%d]" % i
    for i, (a, b) in enumerate(zip(info_f, info_r)):
        assert sorted(a.keys()) == sorted(b.keys()), "info[%d] key set" % i
        _assert_same_value(a, b, "info[%d]" % i)


def test_hvac_neutral_baseline_series_matches_scalar_reference():
    """向量化中性基线与逐点实现逐位一致。"""
    cfg, env = make_env(2024)
    env.reset()
    ks = np.arange(int(cfg.horizon))
    fast = hv_mod.comfort_neutral_baseline_power_series(env, ks)
    ref = np.array([
        float(np.sum(hv_mod.comfort_neutral_baseline_power(
            env, int(k), *hv_mod.comfort_bounds(env, int(k)))))
        for k in ks
    ])
    np.testing.assert_array_equal(fast, ref)
    assert fast.shape == ref.shape


def test_recovery_window_headroom_matches_scalar_reference(monkeypatch):
    """批量电网余量与逐点 _ev_grid_headroom 逐位一致。"""
    cfg, env = make_env(2024)
    env.reset()
    env.ev_avail[:] = True
    fast = ev_res._recovery_window(env, 0)
    ref = np.zeros_like(fast.headroom_kw)
    for k in range(1, int(cfg.horizon)):
        ref[k - 1] = ev_res._ev_grid_headroom(env, k)
    np.testing.assert_array_equal(fast.headroom_kw, ref)
    # 关掉批处理入口后，生产代码应退回逐点路径并给出同样的结果
    monkeypatch.setattr(ev_res, "_headroom_inputs", _boom)
    ref_window = ev_res._recovery_window(env, 0)
    np.testing.assert_array_equal(ref_window.headroom_kw, ref)
    np.testing.assert_array_equal(ref_window.total_charger_kw, fast.total_charger_kw)


def test_rpcd_threshold_cache_matches_uncached_and_survives_profile_change():
    """阈值缓存命中后取值不变，曲线变化后自动失效。"""
    cfg, env = make_env(2024)
    env.reset()
    stop = cfg.experiment.forecast_stop(0)
    sig_mod._RPCD_THRESHOLD_CACHE.clear()
    first = sig_mod._profile_thresholds(env, stop)
    assert sig_mod._RPCD_THRESHOLD_CACHE, "阈值应当被缓存"
    assert sig_mod._profile_thresholds(env, stop) is first, "第二次应当命中缓存"
    uncached = sig_mod._compute_profile_thresholds(env, stop)
    assert first == uncached
    # 换 episode / 就地改写曲线后，签名变化，缓存必须失效
    before = first["price"][0]
    env.data["price"] = np.asarray(env.data["price"]) * 1.7
    after = sig_mod._profile_thresholds(env, stop)
    assert after["price"][0] != before
    assert after == sig_mod._compute_profile_thresholds(env, stop)


def test_build_rpcd_cache_hit_returns_identical_signals():
    """缓存命中后 RPCD 信号逐位不变。"""
    cfg, env = make_env(2024)
    env.reset()
    t = 4
    kw = dict(price=float(env.data["price"][t]), mu=0.55, base_load=100.0,
              hvac_load=20.0, renewable=50.0)
    sig_mod._RPCD_THRESHOLD_CACHE.clear()
    first = sig_mod.build_rpcd(env, t, **kw)
    second = sig_mod.build_rpcd(env, t, **kw)
    third = sig_mod.build_rpcd(env, t, **kw)
    assert first == second == third
    assert sig_mod._RPCD_THRESHOLD_CACHE, "阈值应当被缓存"


def test_rollout_is_bit_identical_with_caches_disabled(monkeypatch):
    """关掉三处缓存后，同种子同策略的 rollout 必须逐位一致。"""
    _cfg, env_fast = make_env(2024)
    fast = _rollout(env_fast)
    _cfg2, env_ref = make_env(2024)
    monkeypatch.setattr(ev_res, "_headroom_inputs", _boom)
    monkeypatch.setattr(sig_mod, "_profile_thresholds", _uncached_thresholds)
    ref = _rollout(env_ref)
    _assert_same_rollout(fast, ref)


def test_rollout_across_episodes_is_bit_identical_with_caches_disabled(monkeypatch):
    """跨 episode 的缓存不得污染后一段轨迹。"""
    _cfg, env_fast = make_env(2024)
    fast = _two_episodes(env_fast)
    _cfg2, env_ref = make_env(2024)
    monkeypatch.setattr(ev_res, "_headroom_inputs", _boom)
    monkeypatch.setattr(sig_mod, "_profile_thresholds", _uncached_thresholds)
    ref = _two_episodes(env_ref)
    _assert_same_rollout(fast, ref)
