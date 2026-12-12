# -*- coding: utf-8 -*-
"""元信息回放池。

除 state/action/reward 外，还保存安全动作、安全 mask 与违反量，供安全行为克隆
（agents/safe_bc.py）与训练诊断使用。附加字段统一以 meta 字典传入。
"""
from __future__ import annotations

import random
from collections import deque
from typing import Any, Dict, Optional, Tuple

import numpy as np
from parkies.core.diagnostics import note_failure

#: sample() 会在安全元信息里额外组装的字段
_VEC_KEYS = (
    "actor_action", "env_input_action",
    "raw_action", "coord_action", "safe_action", "delta_action",
    "coord_actor_target", "safe_actor_target", "safe_actor_target_mask",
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
        违反量等），由 framework.evaluate 的 payload 构造；不需要时传 None。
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
    def _batch_vec_from_meta(batch, key: str, dim: int) -> Tuple[np.ndarray, np.ndarray]:
        """把 meta 里的向量字段拼成 (值, 行掩码)；缺失行留零并把掩码置 0。"""
        arr = np.zeros((len(batch), dim), dtype=np.float32)
        mask = np.zeros((len(batch), 1), dtype=np.float32)
        for k, b in enumerate(batch):
            v = ReplayBuffer._meta(b).get(key, None)
            if v is None:
                continue
            vv = np.asarray(v, dtype=np.float32).reshape(-1)
            if vv.size <= 0:
                continue
            arr[k, :min(dim, vv.size)] = vv[:dim]
            mask[k, 0] = 1.0
        return arr, mask

    @staticmethod
    def _batch_scalar_from_meta(batch, key: str) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.zeros((len(batch), 1), dtype=np.float32)
        mask = np.zeros((len(batch), 1), dtype=np.float32)
        for k, b in enumerate(batch):
            v = ReplayBuffer._meta(b).get(key, None)
            if v is None:
                continue
            try:
                arr[k, 0] = float(v)
                mask[k, 0] = 1.0
            except Exception:
                note_failure(None, "agents.replay._batch_scalar_from_meta")
                pass
        return arr, mask

    def sample(self, n: int, *, meta: bool = True):
        """采样一个批次；meta=True 时附带安全元信息与样本年龄。

        样本年龄 transition_age 用于给过期的蒸馏目标降权：安全目标是历史策略
        产生的，越旧越不可信。
        """
        batch = random.sample(self.buf, n)
        s = np.array([b[0] for b in batch], dtype=np.float32)
        a = np.array([b[1] for b in batch], dtype=np.float32)
        r = np.array([b[2] for b in batch], dtype=np.float32).reshape(-1, 1)
        ns = np.array([b[3] for b in batch], dtype=np.float32)
        d = np.array([b[4] for b in batch], dtype=np.float32).reshape(-1, 1)

        if not meta:
            return s, a, r, ns, d

        drift_list = [b[5] if len(b) > 5 else None for b in batch]
        if any(x is not None for x in drift_list):
            drift = np.array(
                [np.array(x).flatten() if x is not None else np.zeros(1) for x in drift_list],
                dtype=np.float32,
            )
        else:
            drift = np.zeros((n, 1), dtype=np.float32)

        act_dim = a.shape[1]
        safety_meta: Dict[str, Any] = {
            k: self._batch_vec_from_meta(batch, k, act_dim) for k in _VEC_KEYS
        }
        safety_meta.update({
            k: self._batch_scalar_from_meta(batch, k) for k in _SCALAR_KEYS
        })

        age_arr = np.zeros((len(batch), 1), dtype=np.float32)
        age_mask = np.zeros((len(batch), 1), dtype=np.float32)
        for k, b in enumerate(batch):
            idx = ReplayBuffer._meta(b).get("replay_index", None)
            if idx is None:
                continue
            try:
                age_arr[k, 0] = max(0.0, float(self.push_count) - float(idx))
                age_mask[k, 0] = 1.0
            except Exception:
                note_failure(self, "agents.replay.sample")
                pass
        safety_meta["transition_age"] = (age_arr, age_mask)

        return s, a, r, ns, d, drift, safety_meta
