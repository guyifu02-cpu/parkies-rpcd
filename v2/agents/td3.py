"""v2/agents/td3.py
三维净预算 TD3：双 Critic 取小、目标策略平滑、延迟策略更新。
超参同 ddpg.py（隐层 128、回放 1e5、批量 128），保证对比只反映算法差异。
"""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from .ddpg import (ACTOR_LR, BATCH, CRITIC_LR, EXPLORE_NOISE, _DeterministicAgent,
                   Replay, mlp, remember, soft_update)

# ---- TD3 专属超参 ----
POLICY_DELAY = 2       # 每两次价值更新同步一次策略与目标网络
POLICY_NOISE = 0.2    # 目标策略平滑噪声标准差
NOISE_CLIP = 0.5


class TD3(_DeterministicAgent):
    def __init__(self, state_dim, seed):
        # 1) 随机数
        self.rng = np.random.default_rng(seed)
        self.generator = torch.Generator().manual_seed(seed)
        # 2) 网络：Actor + 双 Critic
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.actor = nn.Sequential(mlp(state_dim, 3), nn.Tanh())
            self.critic1 = mlp(state_dim + 3, 1)
            self.critic2 = mlp(state_dim + 3, 1)
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.target_critic1 = deepcopy(self.critic1).requires_grad_(False)
        self.target_critic2 = deepcopy(self.critic2).requires_grad_(False)

        # 3) 优化器、经验池、计数器
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=ACTOR_LR)
        self.critic1_opt = torch.optim.Adam(self.critic1.parameters(), lr=CRITIC_LR)
        self.critic2_opt = torch.optim.Adam(self.critic2.parameters(), lr=CRITIC_LR)
        self.widths = (state_dim, 3, 1, state_dim, 1)
        self.replay = Replay(self.widths)
        self.explore_noise = EXPLORE_NOISE
        self.updates = 0
        self.actor_updates = 0
        self.validation = {}

    def learn(self, obs, action, reward, next_obs, done, gamma):
        # 1) 存经验
        if not remember(self.replay, obs, action, reward, next_obs, done):
            return
        self.updates += 1

        # 2) 取一批
        batch = self.replay.sample(self.rng, BATCH)
        s, a, r, ns, terminal = torch.from_numpy(batch).split(self.widths, dim=1)

        # 3) 目标 Q：平滑后的下一动作，双 Critic 取小
        with torch.no_grad():
            noise = (torch.randn(a.shape, generator=self.generator, dtype=a.dtype)
                     * POLICY_NOISE).clamp(-NOISE_CLIP, NOISE_CLIP)
            next_a = (self.target_actor(ns) + noise).clamp(-1., 1.)
            q_next = torch.min(self.target_critic1(torch.cat((ns, next_a), dim=1)),
                               self.target_critic2(torch.cat((ns, next_a), dim=1)))
            target = r + gamma * (1 - terminal) * q_next

        # 4) 双 Critic 更新
        loss1 = nn.functional.mse_loss(self.critic1(torch.cat((s, a), dim=1)), target)
        self.critic1_opt.zero_grad()
        loss1.backward()
        self.critic1_opt.step()
        loss2 = nn.functional.mse_loss(self.critic2(torch.cat((s, a), dim=1)), target)
        self.critic2_opt.zero_grad()
        loss2.backward()
        self.critic2_opt.step()

        # 5) 延迟策略更新 + 目标网络软更新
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
            soft_update((self.actor, self.target_actor),
                        (self.critic1, self.target_critic1),
                        (self.critic2, self.target_critic2))
