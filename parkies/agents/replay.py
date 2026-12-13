"""回放池只对安全蒸馏读取目标与掩码，可选漂移向量供审计。"""
import random
from collections import deque
from typing import Any, Dict, Optional

import numpy as np

_TARGETS = ("safe_actor_target", "safe_actor_target_mask")


class ReplayBuffer:
    def __init__(self, cap: int):
        self.buf = deque(maxlen=cap)
        self.push_count = 0

    def push(self, s, a, r, ns, d, drift=None,
             meta: Optional[Dict[str, Any]] = None) -> None:
        self.buf.append((s, a, r, ns, d, drift, dict(meta or {})))
        self.push_count += 1

    def __len__(self) -> int:
        return len(self.buf)

    @staticmethod
    def _arrays(batch):
        s, a, r, ns, done = (np.asarray([item[k] for item in batch], dtype=np.float32) for k in range(5))
        return s, a, r.reshape(-1, 1), ns, done.reshape(-1, 1)

    @staticmethod
    def _metadata(batch, dim):
        result = {}
        for key in _TARGETS:
            values = np.zeros((len(batch), dim), dtype=np.float32)
            valid = np.zeros((len(batch), 1), dtype=np.float32)
            for i, row in enumerate(batch):
                value = row[6].get(key)
                if value is None:
                    continue
                vector = np.asarray(value, dtype=np.float32)
                if vector.shape == (dim,) and np.isfinite(vector).all():
                    values[i] = vector
                    valid[i] = 1.
            result[key] = values, valid
        return result

    def training_batch(self, n, *, targets=False):
        """一次随机采样，基线跳过监督字段，蒸馏期只取安全目标和掩码。"""
        batch = random.sample(self.buf, n)
        data = self._arrays(batch)
        if targets:
            return data, self._metadata(batch, data[1].shape[1])
        return data, {}

    def sample(self, n: int, *, meta: bool = True):
        """兼容公共回放接口，按需保留漂移分量、安全目标和掩码。"""
        batch = random.sample(self.buf, n)
        data = self._arrays(batch)
        if not meta:
            return data
        rows = [np.asarray(item[5]).reshape(-1) if len(item) > 5 and item[5] is not None else ()
                for item in batch]
        drift = np.zeros((n, max(1, max(map(len, rows)))), dtype=np.float32)
        for i, row in enumerate(rows):
            drift[i, :len(row)] = row
        return (*data, drift, self._metadata(batch, data[1].shape[1]))
