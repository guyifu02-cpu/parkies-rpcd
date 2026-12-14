# -*- coding: utf-8 -*-
"""所有强化学习算法的统一接口。

对外契约（训练与评估循环只依赖这四个方法，不再按算法名分支）::

    agent.act(state, explore)                  -> np.ndarray   [-1,1]、float32、长度 action_dim
    agent.update()                             -> dict | None  一步梯度更新 + 诊断量
    agent.push(s, a, r, ns, done, drift, meta)                 写入回放池
    agent.save(path, episode=, metrics=) / agent.load(path)    检查点

子类声明权重名称并实现动作和梯度更新。
"""
from __future__ import annotations

import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from .networks import Actor
from .optimization import Batch
from .replay import ReplayBuffer


class AgentBase:
    """算法基类：固定对外签名，收敛探索噪声、软更新与检查点等样板。"""

    algo: str = ""
    action_dim: int
    current_ep: int = 0
    update_steps: int = 0

    network_names: tuple[str, ...] = ()
    uses_supervision = False

    def __init__(self, action_dim, cfg):
        self.cfg = cfg
        self.action_dim = action_dim
        self.device = torch.device(cfg.device)
        self.buf = ReplayBuffer(cfg.buffer_size)
        self.last_update_info = {}

    def _act(self, state: np.ndarray, explore: bool) -> np.ndarray:
        raise NotImplementedError

    def _update(self) -> Dict[str, Any]:
        raise NotImplementedError

    def _state_dict(self):
        return {key: getattr(self, key).state_dict() for key in self.network_names}

    def _load_state_dict(self, state):
        for key in self.network_names:
            getattr(self, key).load_state_dict(state[key])

    def _sample(self, *, targets=False):
        arrays, meta = self.buf.training_batch(self.cfg.batch_size, targets=targets)
        batch = Batch(*(torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in arrays))
        return batch, meta

    # ------------------------------------------------------------------
    # 统一对外接口
    # ------------------------------------------------------------------
    def act(self, state: np.ndarray, explore: bool = False) -> np.ndarray:
        """返回 [-1,1] 内的 float32 动作向量。"""
        a = np.asarray(self._act(state, explore), dtype=np.float32).reshape(-1)
        if a.size != self.action_dim or not np.isfinite(a).all():
            raise ValueError("Invalid action returned by policy")
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def update(self) -> Optional[Dict[str, float]]:
        """一步梯度更新；回放池不足一个批次时返回 None。"""
        if len(self.buf) < self.cfg.batch_size:
            return None
        self.update_steps += 1
        self.last_update_info = self._update()
        return dict(self.last_update_info)

    def push(self, s, a, r, ns, done, drift=None,
             meta: Optional[Dict[str, Any]] = None) -> None:
        if np.shape(a) != (self.action_dim,) or not all(np.isfinite(x).all() for x in (s, a, r, ns)):
            raise ValueError("Invalid replay transition")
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

    def _optimizers(self):
        return {k: v for k, v in vars(self).items() if isinstance(v, torch.optim.Optimizer)}

    def save_training(self, path) -> None:
        """在更新边界保存智能体、回放池及随机数状态，不保存环境或实验调度器。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        counters = ("current_ep", "update_steps", "total_it", "noise_std")
        torch.save({
            "format": "parkies.agent.v1",
            "algo": self.algo,
            "config": asdict(self.cfg),
            "action_dim": self.action_dim,
            "state": self._state_dict(),
            "optimizers": {k: v.state_dict() for k, v in self._optimizers().items()},
            "progress": {k: getattr(self, k) for k in counters if hasattr(self, k)},
            "replay": self.buf.buf,
            "push_count": self.buf.push_count,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
        }, path)

    def load_training(self, path) -> None:
        """恢复同配置的可信训练快照，包括进程的 Python、NumPy 和 PyTorch 随机数状态。"""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("format") != "parkies.agent.v1":
            raise ValueError("Expected training snapshot, use load() for policy weights")
        optimizers = self._optimizers()
        if (payload["algo"] != self.algo or payload["config"] != asdict(self.cfg)
                or payload["action_dim"] != self.action_dim
                or payload["optimizers"].keys() != optimizers.keys()
                or payload["replay"].maxlen != self.buf.buf.maxlen):
            raise ValueError("Incompatible training snapshot")
        self._load_state_dict(payload["state"])
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(payload["optimizers"][name])
        for name, value in payload["progress"].items():
            setattr(self, name, value)
        self.buf.buf = payload["replay"]
        self.buf.push_count = payload["push_count"]
        random.setstate(payload["python_rng"])
        np.random.set_state(payload["numpy_rng"])
        torch.set_rng_state(payload["torch_rng"])
        if payload["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(payload["cuda_rng"])

    # ------------------------------------------------------------------
    # 探索与训练节奏
    # ------------------------------------------------------------------
    def random_action(self) -> np.ndarray:
        return np.random.uniform(-1.0, 1.0, self.action_dim).astype(np.float32)

    def decay_noise(self) -> None:
        self.noise_std = max(self.cfg.noise_std_min, self.noise_std * self.cfg.noise_decay)

    def set_episode(self, ep: int) -> None:
        self.current_ep = int(ep)

    def update_stats(self) -> Dict[str, Any]:
        """最近一步更新的诊断量，供训练日志使用。"""
        return dict(self.last_update_info)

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


class DeterministicAgent(AgentBase):
    """DDPG 和 TD3 的确定性策略及外加探索噪声。"""

    def __init__(self, state_dim, action_dim, cfg, actor_type=Actor):
        super().__init__(action_dim, cfg)
        ref_dim = int(getattr(cfg, "ref_dim", 0))
        ref_gain = float(getattr(cfg, "ref_gain", 1.0))
        self.actor = actor_type(state_dim, action_dim, cfg.hidden, ref_dim, ref_gain).to(self.device)
        self.actor_target = actor_type(state_dim, action_dim, cfg.hidden, ref_dim, ref_gain).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.noise_std = cfg.noise_std_init
        self.noise_scales = self.make_noise_scales(action_dim)

    @torch.no_grad()
    def _act(self, state, explore):
        x = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        action = self.actor(x).cpu().numpy()[0]
        if explore:
            action = action + np.random.normal(0., self.noise_std, size=self.action_dim) * self.noise_scales
        return action
