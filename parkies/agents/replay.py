"""回放池存转移；可选漂移向量只供审计，不参与梯度更新。"""
import random
from collections import deque

import numpy as np


class ReplayBuffer:
    def __init__(self, cap: int):
        self.buf = deque(maxlen=cap)
        self.push_count = 0

    def push(self, s, a, r, ns, d, drift=None) -> None:
        self.buf.append((s, a, r, ns, d, drift))
        self.push_count += 1

    def __len__(self) -> int:
        return len(self.buf)

    @staticmethod
    def _arrays(batch):
        s, a, r, ns, done = (np.asarray([item[k] for item in batch], dtype=np.float32) for k in range(5))
        return s, a, r.reshape(-1, 1), ns, done.reshape(-1, 1)

    def training_batch(self, n):
        """一次随机采样；训练目标只需要状态、动作、奖励、下一状态与终止标志。"""
        batch = random.sample(self.buf, n)
        return self._arrays(batch)

    def sample(self, n):
        """兼容公共回放接口：额外返回逐步审计用的漂移向量。"""
        batch = random.sample(self.buf, n)
        data = self._arrays(batch)
        rows = [np.asarray(item[5]).reshape(-1) if len(item) > 5 and item[5] is not None else ()
                for item in batch]
        drift = np.zeros((n, max(1, max(map(len, rows)))), dtype=np.float32)
        for i, row in enumerate(rows):
            drift[i, :len(row)] = row
        return (*data, drift)
