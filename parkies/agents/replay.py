# -*- coding: utf-8 -*-
"""元信息回放池。

除 state/action/reward 外，还保存安全动作、安全 mask 与违反量，供安全行为克隆
（agents/safe_bc.py）与训练诊断使用。附加字段统一以 meta 字典传入。
"""
from __future__ import annotations

import random
from collections import deque
from typing import Any, Dict, Optional

import numpy as np
from parkies.core.diagnostics import note_failure

# 每次更新只组装损失实际使用的字段。完整 sample 接口保留审计列。
_TARGETS = ("coord_actor_target", "safe_actor_target", "safe_actor_target_mask")
_CORRECTIONS = ("raw_action", "coord_action", "safe_action", "delta_action")
_RISKS = ("correction_norm", "raw_final_violation_fom", "coord_final_violation_fom")

_VEC_KEYS = (
    "actor_action", "env_input_action",
    *_CORRECTIONS, *_TARGETS,
)
_SCALAR_KEYS = (
    "coord_actor_target_mse", "safe_actor_target_mse", "correction_norm",
    "raw_final_violation_fom", "coord_final_violation_fom", "executed_final_violation_fom",
    "raw_path_violation_fom", "coord_path_violation_fom", "executed_path_violation_fom",
)


class ReplayBuffer:
    def __init__(self, cap: int):
        self.buf = deque(maxlen=cap)
        self.push_count = 0

    def push(self, s, a, r, ns, d, drift=None,
             meta: Optional[Dict[str, Any]] = None) -> None:
        """存一条转移。

        meta 是安全蒸馏用的附加字段（raw/coord/safe 三层动作、actor 空间目标、
        违反量等），由 framework.supervision 的 payload 构造；不需要时传 None。
        """
        record = dict(meta or {})
        record["replay_index"] = float(self.push_count)
        self.buf.append((s, a, r, ns, d, drift, record))
        self.push_count += 1

    def __len__(self) -> int:
        return len(self.buf)

    @staticmethod
    def _meta(item) -> Dict[str, Any]:
        return item[6] if len(item) > 6 and isinstance(item[6], dict) else {}

    @staticmethod
    def _arrays(batch):
        s, a, r, ns, done = (np.asarray([item[k] for item in batch], dtype=np.float32) for k in range(5))
        return s, a, r.reshape(-1, 1), ns, done.reshape(-1, 1)

    def _metadata(self, batch, dim, vectors, scalars=(), *, age=False):
        records = [self._meta(item) for item in batch]
        result = {}
        for key in (*vectors, *scalars):
            width = dim if key in vectors else 1
            values = np.zeros((len(batch), width), dtype=np.float32)
            valid = np.zeros((len(batch), 1), dtype=np.float32)
            for i, record in enumerate(records):
                value = record.get(key)
                if value is None:
                    continue
                if key in vectors:
                    vec = np.asarray(value, dtype=np.float32).reshape(-1)
                    if not vec.size:
                        continue
                    values[i, :vec.size] = vec[:width]
                else:
                    try:
                        values[i, 0] = float(value)
                    except (TypeError, ValueError, OverflowError):
                        note_failure(None, "agents.replay.scalar")
                        continue
                valid[i, 0] = 1.
            result[key] = values, valid
        if age:
            ages = np.zeros((len(batch), 1), dtype=np.float32)
            valid = np.zeros_like(ages)
            for i, record in enumerate(records):
                index = record.get("replay_index")
                if index is not None:
                    ages[i, 0] = max(0., self.push_count - float(index))
                    valid[i, 0] = 1.
            result["transition_age"] = ages, valid
        return result

    def training_batch(self, n, *, targets=False, distill=False):
        """一次随机采样，基线跳过监督字段，预热期只构造重标记目标。"""
        batch = random.sample(self.buf, n)
        data = self._arrays(batch)
        if distill:
            return data, self._metadata(batch, data[1].shape[1], _TARGETS + _CORRECTIONS, _RISKS, age=True)
        if targets:
            return data, self._metadata(batch, data[1].shape[1], _TARGETS)
        return data, {}

    def sample(self, n: int, *, meta: bool = True):
        """兼容公共回放接口，按需保留漂移分量、完整安全诊断和样本年龄。"""
        batch = random.sample(self.buf, n)
        data = self._arrays(batch)
        if not meta:
            return data
        rows = [np.asarray(item[5]).reshape(-1) if len(item) > 5 and item[5] is not None else ()
                for item in batch]
        drift = np.zeros((n, max(1, max(map(len, rows)))), dtype=np.float32)
        for i, row in enumerate(rows):
            drift[i, :len(row)] = row
        return (*data, drift, self._metadata(batch, data[1].shape[1], _VEC_KEYS, _SCALAR_KEYS, age=True))
