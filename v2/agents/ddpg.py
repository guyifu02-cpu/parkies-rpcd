"""三维净预算 DDPG。Critic 学习提交给环境的预算，物理投影属于环境转移。"""
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn


def _mlp(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, outputs),
    )


class DDPG:
    def __init__(self, state_dim, seed):
        self.rng = np.random.default_rng(seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.actor = nn.Sequential(_mlp(state_dim, 3), nn.Tanh())
            self.critic = _mlp(state_dim + 3, 1)
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.target_critic = deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=1e-3)
        self.widths = (state_dim, 3, 1, state_dim, 1)
        self.replay = np.empty((50_000, sum(self.widths)), dtype=np.float32)
        self.count = 0
        self.validation = {}

    @torch.no_grad()
    def act(self, obs, explore=False):
        action = self.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        if explore:
            action += self.rng.normal(0., .15, 3)
        return action.clip(-1., 1.)

    def learn(self, obs, action, reward, next_obs, done, gamma):
        """保存一次交互，经验充足后执行一次 DDPG 更新。"""
        row = np.concatenate((obs, action, [reward], next_obs, [done]))
        if not np.isfinite(row).all():
            raise ValueError("Non-finite experience")
        self.replay[self.count % len(self.replay)] = row
        self.count += 1
        if self.count < 32:
            return
        idx = self.rng.choice(min(self.count, len(self.replay)), 32, replace=False)
        s, a, r, ns, terminal = torch.from_numpy(self.replay[idx]).split(self.widths, dim=1)
        with torch.no_grad():
            q_next = self.target_critic(torch.cat((ns, self.target_actor(ns)), dim=1))
            target = r + gamma * (1 - terminal) * q_next
        q = self.critic(torch.cat((s, a), dim=1))
        self.critic_opt.zero_grad()
        nn.functional.mse_loss(q, target).backward()
        self.critic_opt.step()

        self.critic.requires_grad_(False)
        loss = -self.critic(torch.cat((s, self.actor(s)), dim=1)).mean()
        self.actor_opt.zero_grad()
        loss.backward()
        self.actor_opt.step()
        self.critic.requires_grad_(True)
        with torch.no_grad():
            for online, target_net in ((self.actor, self.target_actor), (self.critic, self.target_critic)):
                for param, delayed in zip(online.parameters(), target_net.parameters()):
                    delayed.lerp_(param, .005)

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
