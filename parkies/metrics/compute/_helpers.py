# -*- coding: utf-8 -*-
from __future__ import annotations

"""通用取值与统计小工具：轨迹取数、别名解析、向量解析、统计量。"""

from parkies.core.numeric import first_num
from parkies.core.numeric import first_value
from parkies.core.numeric import parse_floats
from parkies.core.numeric import row_num
from parkies.core.numeric import to_float as fval
from parkies.core.numeric import to_float_or_none
import math
import numpy as np
from typing import Any, Iterable, List, Mapping, Sequence
from parkies.core.diagnostics import note_failure


def _as_list(traj: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    return list(traj or [])


def _finite_mean(xs: Iterable[Any], default: float = 0.0) -> float:
    vals: List[float] = []
    for x in xs:
        y = fval(x, np.nan)
        if math.isfinite(y):
            vals.append(y)
    return float(np.mean(vals)) if vals else float(default)


def _traj_array_means(traj: Sequence[Mapping[str, Any]], *keys: str) -> List[float]:
    vals: List[float] = []
    for d in traj:
        raw = _get(d, *keys, default=None)
        arr = parse_floats(raw)
        if arr:
            vals.append(float(np.mean(arr)))
    return vals


def _get(m: Mapping[str, Any], *keys: str, default: Any = 0.0) -> Any:
    return first_value(m, *keys, default=default)


def _num(m: Mapping[str, Any], *keys: str, default: float = 0.0) -> float:
    """行内多别名取数（宽松口径：取第一个非空别名再转换）。

    与 ``fnum`` 共用 core.numeric.row_num 这一份实现，区别只在 strict 口径。
    """
    return row_num(m, *keys, default=default, strict=False)


def _last(traj: Sequence[Mapping[str, Any]], *keys: str, default: Any = 0.0) -> Any:
    if not traj:
        return default
    return _get(traj[-1], *keys, default=default)


def _sum_traj(traj: Sequence[Mapping[str, Any]], *keys: str, dt: float = 1.0) -> float:
    s = 0.0
    for d in traj:
        s += _num(d, *keys, default=0.0) * dt
    return float(s)


def _finite(x: Any) -> bool:
    """是否有限数；浮点转换委托给 core.numeric.to_float_or_none。"""
    y = to_float_or_none(x)
    return y is not None and math.isfinite(y)


def fnum(row: Mapping[str, Any], *keys: str, default: float = 0.0) -> float:
    """行内多别名取数（严格口径：跳过转不出有限 float 的别名）。

    与 ``_num`` 共用 core.numeric.row_num 这一份实现。
    """
    return first_num(row, *keys, default=default)


def _parse_vector(x: Any) -> List[float]:
    """向量字段解析：数组/列表只保留有限值，字符串按逗号/分号切分。

    与 core.numeric.parse_floats 的区别：本函数丢弃非有限值（NaN/Inf）与解析
    不出来的项，浮点转换统一委托给 core.numeric。
    """
    if x is None:
        return []
    if isinstance(x, np.ndarray):
        return [float(v) for v in x.reshape(-1).tolist() if _finite(v)]
    if isinstance(x, (list, tuple)):
        return [float(v) for v in x if _finite(v)]
    s = str(x).replace("[", "").replace("]", "").replace(";", ",")
    vals: List[float] = []
    for p in s.split(","):
        p = p.strip()
        if not p:
            continue
        y = to_float_or_none(p)
        if y is None:
            note_failure(None, "metrics.compute._helpers._parse_vector")
            continue
        vals.append(y)
    return vals


def _first_available(row: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    """转发 core.numeric.first_value：按顺序取第一个非 None、非空串的值。"""
    return first_value(row, *keys, default=default)


def _stat(vals: Sequence[float], kind: str) -> float:
    vals = [float(v) for v in vals if math.isfinite(float(v))]
    if not vals:
        return 0.0
    if kind == "mean":
        return float(np.mean(vals))
    if kind == "p95":
        return float(np.percentile(vals, 95))
    if kind == "max":
        return float(np.max(vals))
    if kind == "std":
        return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    raise ValueError(kind)
