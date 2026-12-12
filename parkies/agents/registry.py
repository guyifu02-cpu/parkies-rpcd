# -*- coding: utf-8 -*-
"""算法注册表：方法名 → Agent 构造。

原先 ``train.py:build_agent`` 用 if/elif 手写四种分支和它们的全部超参，
新增一个算法要改两处（算法文件 + train.py）。

现在每个算法模块在自己末尾用 ``@register("名字")`` 注册一个工厂，``train.py``
只负责查表。**新增算法 = 在算法文件加一行装饰器，train.py 不动。**

注册是惰性的：``build_agent`` 第一次调用时才导入算法模块并触发注册，
避免 registry ↔ agents 的循环导入。
"""
from __future__ import annotations

from importlib import import_module
from typing import Any, Callable, Dict, List, Optional

_FACTORIES: Dict[str, Callable[..., Any]] = {}
_loaded = False


def register(*names: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """把一个工厂函数注册到一个或多个方法名（别名）。

    工厂签名约定为 ``factory(cfg, state_dim, device) -> agent``。
    """

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        for name in names:
            key = name.lower()
            if key in _FACTORIES and _FACTORIES[key] is not fn:
                raise KeyError(f"算法 {key!r} 已被注册为 {_FACTORIES[key].__name__}")
            _FACTORIES[key] = fn
        return fn

    return deco


def _ensure_loaded() -> None:
    """首次使用时导入全部算法模块，触发它们自己的 @register。"""
    global _loaded
    if _loaded:
        return
    # 只在这里 import，避免模块级循环依赖
    for module in ("ddpg", "sac_agent", "td3_agent"):
        import_module(f"parkies.agents.{module}")

    _loaded = True


def available() -> List[str]:
    """已注册的方法名（排序后）。"""
    _ensure_loaded()
    return sorted(_FACTORIES)


def build_agent(algo: str, cfg: Any, state_dim: int, device: Optional[str] = None) -> Any:
    """按方法名构造 agent，并把方法名写进 agent.algo（检查点元信息用）。

    未注册则抛 ValueError（附带可用清单）。
    """
    _ensure_loaded()
    key = str(algo).lower()
    factory = _FACTORIES.get(key)
    if factory is None:
        raise ValueError(
            f"Unsupported DRL algorithm: {algo}. Available: {', '.join(available())}"
        )
    agent = factory(cfg, state_dim, device)
    agent.algo = key
    return agent
