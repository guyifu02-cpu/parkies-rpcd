# -*- coding: utf-8 -*-
"""实验网格的数据模型：把"扫描什么"变成数据，而不是控制流。

一个实验 = 基准场景 × 扫描取值 × 重复种子 × 方法 × 输出。
所有来源统一用 ``Case`` 表达，并显式声明自己的语义（``kind=``）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any, Callable, Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class Case:
    """一次扫描中的一个取值（统一协议）。"""

    label: str
    overrides: Dict[str, Any] = field(default_factory=dict)
    note: str = ""
    group: str = ""
    # 该取值单独训练一次（False = 用基准 agent 冻结评测）
    train: bool = False
    # 环境/算法开关，例如 {"lyapunov": True, "safety": False}
    flags: Dict[str, Any] = field(default_factory=dict)


def axes(**spec: Sequence[Any]) -> List[Case]:
    """笛卡尔积生成 Case 列表。

    轴的名字会进入 label；取值可以是标量或 ``{"label":..., "overrides":{...}}``。
    """
    names = list(spec)
    out: List[Case] = []
    for combo in product(*(spec[n] for n in names)):
        parts: List[str] = []
        ov: Dict[str, Any] = {}
        for name, value in zip(names, combo):
            if isinstance(value, dict):
                ov.update(value.get("overrides", {}))
                parts.append(str(value.get("label", name)))
            else:
                ov[name] = value
                parts.append(f"{name}={value}")
        out.append(Case("_".join(parts), ov))
    return out


@dataclass(frozen=True)
class Experiment:
    """一个实验的完整声明（4 个词说清：基准 / 扫描 / 种子 / 方法）。"""

    id: str
    title: str
    out_label: str
    base: Callable[[Any], Dict[str, Any]]
    # 可以是 tuple，也可以是 args -> tuple（依赖命令行参数的实验，如 E4 的扰动档位）
    cases: Any
    seeds: Tuple[int, ...]
    methods: Tuple[str, ...]
    eval_every: int
    # True: 每个 case 单独训练；False: 训练一次基准，再冻结遍历所有 case
    train_per_case: bool = False
    group_keys: Tuple[str, ...] = ("method",)
    table_prefix: str = ""
    include_trace: bool = False
    # 检查点选择协议：E1/E2 用 same_seed_then_validation，扫描类用 validation_3seed
    ckpt_mode: str = "validation_3seed"
    log_file: str = ""
    trace_file: str = ""
    style: str = "episode"          # episode / sweep / train_sweep
    # 逐 case 的额外指标（例如 A1 的 HVAC 灵活性诊断列）
    extra_metrics: Callable[[Any], Dict[str, Any]] | None = None
    post: Callable[..., Any] | None = None

    def resolve_cases(self, args: Any = None) -> Tuple[Case, ...]:
        """把 cases 解析成 tuple（可调用则用 args 现算）。"""
        cases = self.cases
        if callable(cases):
            return tuple(cases(args))
        return tuple(cases)

