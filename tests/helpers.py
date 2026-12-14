# -*- coding: utf-8 -*-
"""测试脚手架：构造真实环境的公共助手。

原先 tests/test_invariants.py 与 tests/test_core_modules.py 各写了一份完全相同的
_make_env()，现合并到本文件，两个测试文件共用。
"""
from __future__ import annotations


def make_env(lyapunov: bool, overrides: dict, allow_constant_overrides: bool = True):
    """构造真实环境（不 mock 物理）。

    测试夹具为隔离物理/边界，经常需要覆盖模型常量（如建筑数、HVAC 守卫、
    步长等），因此测试脚手架默认 ``allow_constant_overrides=True``；
    生产路径 ``make_env``/``make_cfg`` 仍默认拒绝常量覆盖（
    ``test_constraint_spec::test_model_constants_are_frozen`` 直接钉住）。
    """
    from parkies.framework.setup import make_env as _make

    return _make(2024, lyapunov_enabled=lyapunov, ly_safety_layer=True,
                 overrides=overrides, allow_constant_overrides=allow_constant_overrides)

