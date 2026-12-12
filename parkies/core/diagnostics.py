"""运行期诊断：把"静默降级"变成可观测计数。

约定
----
* ``note_failure(target, name)``：记一次降级。``target`` 可为环境对象（计数写进
  ``_fail_counts``）或 ``None``（仅告警）。同名只告警一次，后续只计数。
* ``failure_counts(target)``：取出计数器（正常运行时应为空 dict）。
"""
from __future__ import annotations

_WARNED: set[str] = set()


def note_failure(target, name: str) -> None:
    """记录一次降级；首次出现时发 RuntimeWarning，避免日志被刷屏。"""
    try:
        if target is not None:
            counts = target.__dict__.setdefault("_fail_counts", {})
            counts[name] = int(counts.get(name, 0)) + 1
    except Exception:
        pass
    if name not in _WARNED:
        _WARNED.add(name)
        import warnings as _w

        _w.warn(f"[degraded] {name}", RuntimeWarning, stacklevel=3)


def failure_counts(target) -> dict:
    """返回某对象上累计的降级次数（无记录时为空 dict）。"""
    return dict(getattr(target, "_fail_counts", {}) or {})
