# -*- coding: utf-8 -*-
"""实验设计：参数网格、方法清单与算例定义。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from parkies.framework.grid import Case


# ======================================================================
# 规格 → Case 的唯一转换点
# ----------------------------------------------------------------------
# 历史上每个规格函数返回不同形状（2 元组 / 三种 4 元组 / dataclass），
# 调用方只能靠长度和类型猜。现在每个函数用 @as_cases("<kind>") 自己
# 声明语义，对外统一返回 list[Case]，调用方不再做任何判断。
# ======================================================================
def _conv_pair(x):
    label, ov = x
    return Case(str(label), dict(ov or {}))


def _conv_leveled(x):
    group, label, level, ov = x
    return Case(str(label), dict(ov or {}), group=str(group),
                flags={"stress_level": level})


def _conv_parameter(x):
    label, pname, pval, ov = x
    return Case(str(label), dict(ov or {}),
                flags={"parameter_name": pname, "parameter_value": pval})


def _conv_mechanism(x):
    label, ov, ly, safety = x
    return Case(str(label), dict(ov or {}),
                flags={"lyapunov": bool(ly), "safety": bool(safety)}, train=True)


def _conv_object(x):
    ov = getattr(x, "overrides", {})
    if callable(ov):
        ov = ov()
    label = (getattr(x, "name", None) or getattr(x, "config", None)
             or getattr(x, "case_id", None) or str(x))
    return Case(str(label), dict(ov or {}),
                note=str(getattr(x, "description", "") or ""),
                group=str(getattr(x, "group", "") or ""),
                flags={"safety": bool(getattr(x, "ly_safety_layer", True))})


_CONVERTERS = {
    "pair": _conv_pair,
    "leveled": _conv_leveled,
    "parameter": _conv_parameter,
    "mechanism": _conv_mechanism,
    "object": _conv_object,
}


def as_cases(kind: str):
    """把一个返回旧规格形状的函数，包成返回 list[Case]。"""
    conv = _CONVERTERS[kind]

    def deco(fn):
        def wrapper(*args, **kwargs):
            return [conv(x) for x in fn(*args, **kwargs)]
        wrapper.__name__ = fn.__name__
        wrapper.__doc__ = fn.__doc__
        return wrapper

    return deco


@dataclass(frozen=True)
class EVExperimentSpec:
    group: str
    name: str
    description: str
    overrides: Dict[str, Any]
    literature_tag: str = ""
    expected_mechanism: str = ""

def _spec(group: str, name: str, desc: str, ev_types=None, overrides=None, tag="", mech="") -> EVExperimentSpec:
    ov = dict(overrides or {})
    if ev_types is not None:
        ov["ev_types"] = ev_types
    return EVExperimentSpec(group=group, name=name, description=desc, overrides=ov,
                            literature_tag=tag, expected_mechanism=mech)
