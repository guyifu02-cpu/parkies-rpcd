# -*- coding: utf-8 -*-
"""测试脚手架：构造真实环境的公共助手。

原先 tests/test_invariants.py 与 tests/test_core_modules.py 各写了一份完全相同的
_make_env()，现合并到本文件，两个测试文件共用。
"""
from __future__ import annotations


def make_env(lyapunov: bool, overrides: dict, allow_constant_overrides: bool = False):
    """构造真实环境（不 mock 物理）。

    测试若为隔离物理而需要关闭某个模型常量门控（如 HVAC 守卫），
    显式传 ``allow_constant_overrides=True``；生产路径默认拒绝。
    """
    from parkies.framework.setup import make_env as _make

    return _make(2024, lyapunov_enabled=lyapunov, ly_safety_layer=True,
                 overrides=overrides, allow_constant_overrides=allow_constant_overrides)

