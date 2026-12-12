# -*- coding: utf-8 -*-
"""数值小工具（唯一实现）。

在此之前 ``fval`` / ``fnum`` / ``_as_float`` / ``_get`` / ``_first_available`` /
``_vec_str`` / ``_clip`` 在 model / metrics / framework 里各写了一份，行为略有
差异（向量精度 6 位 vs 8 位、异常是否吞掉）。这里收敛为单一实现，各模块保留
同名别名，因此调用点无需改动，但不再有第二份逻辑。

``parse_floats``（向量 / 逗号串解析）与 ``row_num``（行内多别名取数）同样只有
这一份实现：`metrics/trajectory_export.py` 与 `metrics/schema.py` 都从这里转发，
避免同一个函数出现两套字符串分支处理。

本模块只依赖 numpy / math / re（外加 core.diagnostics 计数），不 import 其它
parkies 子模块，避免循环依赖。
"""
from __future__ import annotations

import math
import re
from typing import Any, List, Mapping

import numpy as np
from parkies.core.diagnostics import note_failure


def to_float(x: Any, default: float = 0.0) -> float:
    """标量 / 单元素数组 → float；失败或 NaN/Inf 时返回 default。"""
    try:
        if isinstance(x, np.ndarray):
            if x.size == 0:
                return float(default)
            x = np.asarray(x).reshape(-1)[0]
        if isinstance(x, (list, tuple)):
            if not x:
                return float(default)
            x = x[0]
        if x is None:
            return float(default)
        y = float(x)
        return float(default) if math.isnan(y) or math.isinf(y) else y
    except Exception:
        return float(default)


def to_float_or_none(x: Any) -> float | None:
    """严格标量转换：转不成 float 时返回 None；NaN / Inf 原样返回（不做兜底）。

    与 ``to_float`` 的区别：不吞异常、不把 NaN/Inf 换成 default，也不取数组首元素，
    因此可以用来区分"解析失败"与"解析出非有限值"。
    """
    try:
        return float(x)
    except Exception:
        return None


def first_value(row: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    """按顺序取第一个既不是 None、也不是空串的值（不转 float）。"""
    for k in keys:
        if k in row:
            v = row.get(k)
            if v is None or (isinstance(v, str) and v == ""):
                continue
            return v
    return default


def row_num(row: Mapping[str, Any], *keys: str, default: float = 0.0,
            strict: bool = False) -> float:
    """行内多别名取数（``_num`` / ``fnum`` 的唯一实现）。

    strict=False：取第一个既不是 None、也不是空串的值，用 ``to_float`` 转换；
        转换失败 / NaN / Inf → default（旧 ``_num`` 语义）。
    strict=True：跳过转不出有限 float 的别名，继续找后面的别名；都取不到 → default
        （旧 ``fnum`` / ``first_num`` 语义）。
    """
    for k in keys:
        if k not in row:
            continue
        v = row.get(k)
        if v is None:
            continue
        if strict:
            if isinstance(v, str) and v == "":  # 空串视为缺失（与旧 first_num 一致）
                continue
            try:
                y = float(v)
            except Exception:
                continue
            if math.isfinite(y):
                return y
            continue
        if isinstance(v, str) and v == "":
            continue
        return to_float(v, default)
    if strict:
        return float(default)
    return to_float(default, default)


def first_num(row: Mapping[str, Any], *keys: str, default: float = 0.0) -> float:
    """按顺序取第一个能转成有限 float 的值。"""
    return row_num(row, *keys, default=default, strict=True)


def vec_str(values: Any, ndigits: int = 8) -> str:
    """稳定向量字符串（诊断列用）；不可转换时返回空串。

    ndigits 用 ``%g`` 语义：8 位用于 action/raw 诊断，6 位用于安全审计报文。
    """
    try:
        arr = np.asarray(values, dtype=float).reshape(-1)
        return ",".join(f"{float(v):.{ndigits}g}" for v in arr.tolist())
    except Exception:
        return ""


def parse_floats(x: Any) -> List[float]:
    """Parse comma-separated strings, lists, tuples or ndarrays into floats."""
    if x is None:
        return []
    if isinstance(x, np.ndarray):
        return [to_float(v) for v in np.asarray(x).reshape(-1)]
    if isinstance(x, (list, tuple)):
        return [to_float(v) for v in x]
    if isinstance(x, str):
        if not x.strip():
            return []
        cleaned = (x.replace("[", " ").replace("]", " ")
                    .replace("np.float64", " ").replace("(", " ").replace(")", " "))
        parts = [p for p in re.split(r"[,\s]+", cleaned.strip()) if p]
        return [to_float(p) for p in parts]
    return [to_float(x)]


def clip(x: float, lo: float, hi: float) -> float:
    """标量裁剪到 [lo, hi]。"""
    return float(np.clip(float(x), lo, hi))


# ---- RPCD 用的两个纯工具（原 signals._quantile / _profiles）----
def quantile(x, q: float, default: float) -> float:
    try:
        arr = np.asarray(x, dtype=float).reshape(-1)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            return float(np.quantile(arr, q))
    except Exception:
        note_failure(None, "core.numeric.quantile")
        pass
    return float(default)


def profiles(env):
    d = getattr(env, "data", {})
    pv = np.asarray(d.get("pv", []), dtype=float)
    base = np.asarray(d.get("base", []), dtype=float)
    base_sum = base.sum(axis=0) if base.ndim == 2 else base
    wt = np.asarray(getattr(env, "wt_power", np.zeros_like(pv)), dtype=float)
    n = min(len(pv), len(wt), len(base_sum))
    return pv[:n], wt[:n], base_sum[:n]

def finite_mean(values, default: float = 0.0) -> float:
    """Mean over finite scalars only."""
    valid = [v for x in values if math.isfinite(v := to_float(x, np.nan))]
    return float(np.mean(valid)) if valid else float(default)
