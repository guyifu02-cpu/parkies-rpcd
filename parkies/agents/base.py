# -*- coding: utf-8 -*-
"""所有强化学习算法的统一接口。

对外契约（训练与评估循环只依赖这四个方法，不再按算法名分支）::

    agent.act(state, explore)                  -> np.ndarray   [-1,1]、float32、长度 action_dim
    agent.update()                             -> dict | None  一步梯度更新 + 诊断量
    agent.push(s, a, r, ns, done, drift, meta)                 写入回放池
    agent.save(path, episode=, metrics=) / agent.load(path)    检查点

子类只需实现 _act / _update / _state_dict / _load_state_dict。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


class AgentBase:
    """算法基类：固定对外签名，收敛探索噪声、软更新与检查点等样板。"""

    algo: str = ""
    action_dim: int
    current_ep: int = 0
    update_steps: int = 0

    # ------------------------------------------------------------------
    # 子类实现
    # ------------------------------------------------------------------
    def _act(self, state: np.ndarray, explore: bool) -> np.ndarray:
        raise NotImplementedError

    def _update(self) -> Dict[str, float]:
        raise NotImplementedError

    def _state_dict(self) -> Dict[str, Any]:
        raise NotImplementedError

    def _load_state_dict(self, state: Dict[str, Any]) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # 统一对外接口
    # ------------------------------------------------------------------
    def act(self, state: np.ndarray, explore: bool = False) -> np.ndarray:
        """返回 [-1,1] 内的 float32 动作向量。"""
        a = np.asarray(self._act(state, explore), dtype=np.float32).reshape(-1)
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def update(self) -> Optional[Dict[str, float]]:
        """一步梯度更新；回放池不足一个批次时返回 None。"""
        if len(self.buf) < self.cfg.batch_size:
            return None
        self.update_steps += 1
        return dict(self._update())

    def push(self, s, a, r, ns, done, drift=None,
             meta: Optional[Dict[str, Any]] = None) -> None:
        self.buf.push(s, a, r, ns, done, drift=drift, meta=meta)

    def save(self, path, *, episode: int = 0,
             metrics: Optional[Dict[str, Any]] = None) -> None:
        """保存网络权重与训练上下文。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "algo": self.algo,
            "episode": int(episode),
            "metrics": dict(metrics or {}),
            "state": self._state_dict(),
        }, str(path))

    def load(self, path) -> Dict[str, Any]:
        """加载网络权重，返回检查点里的上下文（algo/episode/metrics）。"""
        # weights_only=False：检查点是我们自己产生的，里面还有非张量负载，
        # 而 torch>=2.6 把默认值改成了 True。
        payload = torch.load(str(path), map_location=self.device, weights_only=False)
        # 兼容旧格式：重构前权重直接放在顶层，没有 "state" 这一层
        self._load_state_dict(payload.get("state", payload))
        return payload

    # ------------------------------------------------------------------
    # 探索与训练节奏
    # ------------------------------------------------------------------
    def random_action(self) -> np.ndarray:
        return np.random.uniform(-1.0, 1.0, self.action_dim).astype(np.float32)

    def decay_noise(self) -> None:
        self.noise_std = max(self.cfg.noise_std_min, self.noise_std * self.cfg.noise_decay)

    def set_episode(self, ep: int) -> None:
        self.current_ep = int(ep)

    def update_stats(self) -> Dict[str, float]:
        """最近一步更新的诊断量，供训练日志使用。"""
        return dict(getattr(self, "last_update_info", None) or {})

    def soft_update(self, target: torch.nn.Module, src: torch.nn.Module) -> None:
        """目标网络软更新：target <- (1-tau)*target + tau*src。"""
        with torch.no_grad():
            for tp, p in zip(target.parameters(), src.parameters()):
                tp.data.mul_(1.0 - self.cfg.tau).add_(p.data, alpha=self.cfg.tau)

    @staticmethod
    def make_noise_scales(action_dim: int) -> np.ndarray:
        """按动作维度生成探索噪声尺度；基准长度不足时用 0.20 补齐。"""
        base = np.array([0.10, 0.10, 0.10, 0.20, 0.35, 0.35, 0.35, 0.35, 0.20],
                        dtype=np.float32)
        if base.size >= action_dim:
            return base[:action_dim]
        return np.pad(base, (0, action_dim - base.size), constant_values=0.20)
