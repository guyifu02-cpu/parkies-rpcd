"""三维净预算 TD3。双价值网络取小、目标策略平滑、延迟策略更新。"""
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .ddpg import Replay, mlp

# 超参出处：TD3 原论文给出延迟更新与策略平滑参数，批量、缓冲容量、
# 网络宽度与学习率同 v2/agents/ddpg.py 对齐，使对比只反映算法差异。
BATCH = 32
TAU = .005
ACTOR_LR = 1e-4
CRITIC_LR = 1e-3
POLICY_DELAY = 2      # 每两次价值更新同步一次策略与目标网络
POLICY_NOISE = .2     # 目标策略平滑噪声标准差
NOISE_CLIP = .5       # 平滑噪声截断范围
EXPLORE_NOISE = .15   # 交互探索噪声，与 DDPG 相同


class TD3:
    def __init__(self, state_dim, seed):
        self.rng = np.random.default_rng(seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.actor = nn.Sequential(mlp(state_dim, 3), nn.Tanh())
            self.critic1 = mlp(state_dim + 3, 1)
            self.critic2 = mlp(state_dim + 3, 1)
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.target_critic1 = deepcopy(self.critic1).requires_grad_(False)
        self.target_critic2 = deepcopy(self.critic2).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=ACTOR_LR)
        self.critic1_opt = torch.optim.Adam(self.critic1.parameters(), lr=CRITIC_LR)
        self.critic2_opt = torch.optim.Adam(self.critic2.parameters(), lr=CRITIC_LR)
        self.widths = (state_dim, 3, 1, state_dim, 1)
        self.replay = Replay(self.widths)
        self.updates = 0
        self.actor_updates = 0
        self.validation = {}

    @property
    def count(self):
        """已写入经验池的交互数。"""
        return self.replay.count

    @torch.no_grad()
    def act(self, obs, explore=False):
        action = self.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        if explore:
            action += self.rng.normal(0., EXPLORE_NOISE, 3)
        return action.clip(-1., 1.)

    def learn(self, obs, action, reward, next_obs, done, gamma):
        """保存一次交互，经验充足后执行一次 TD3 更新。"""
        row = np.concatenate((obs, action, [reward], next_obs, [done]))
        if not np.isfinite(row).all():
            raise ValueError("Non-finite experience")
        self.replay.push(row)
        if self.replay.count < BATCH:
            return
        self.updates += 1
        batch = self.replay.sample(self.rng, BATCH)
        s, a, r, ns, terminal = torch.from_numpy(batch).split(self.widths, dim=1)
        with torch.no_grad():
            # 目标动作加平滑噪声，抑制价值函数对动作误差的敏感。
            noise = (torch.randn_like(a) * POLICY_NOISE).clamp(-NOISE_CLIP, NOISE_CLIP)
            next_a = (self.target_actor(ns) + noise).clamp(-1., 1.)
            q_next = torch.min(self.target_critic1(torch.cat((ns, next_a), dim=1)),
                               self.target_critic2(torch.cat((ns, next_a), dim=1)))
            target = r + gamma * (1 - terminal) * q_next
        loss1 = nn.functional.mse_loss(self.critic1(torch.cat((s, a), dim=1)), target)
        self.critic1_opt.zero_grad()
        loss1.backward()
        self.critic1_opt.step()
        loss2 = nn.functional.mse_loss(self.critic2(torch.cat((s, a), dim=1)), target)
        self.critic2_opt.zero_grad()
        loss2.backward()
        self.critic2_opt.step()

        if self.updates % POLICY_DELAY == 0:
            self.critic1.requires_grad_(False)
            self.critic2.requires_grad_(False)
            loss = -self.critic1(torch.cat((s, self.actor(s)), dim=1)).mean()
            self.actor_opt.zero_grad()
            loss.backward()
            self.actor_opt.step()
            self.critic1.requires_grad_(True)
            self.critic2.requires_grad_(True)
            self.actor_updates += 1
            with torch.no_grad():
                for online, target_net in ((self.actor, self.target_actor),
                                           (self.critic1, self.target_critic1),
                                           (self.critic2, self.target_critic2)):
                    for param, delayed in zip(online.parameters(), target_net.parameters()):
                        delayed.lerp_(param, TAU)

    def save(self, path):
        """仅保存推理策略和验证结果，不用于断点续训。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(actor=self.actor.state_dict(), validation=self.validation), path)

    def load(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.actor.load_state_dict(payload["actor"])
        self.target_actor.load_state_dict(payload["actor"])
        self.validation = payload["validation"]
        return self
