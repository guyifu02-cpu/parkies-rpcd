"""v2/agents/sac.py
三维净预算 SAC：双 Critic、熵正则、压缩高斯策略。
超参同 ddpg.py（隐层 128、回放 1e5、批量 128）。
"""
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .ddpg import (ACTOR_LR, BATCH, CRITIC_LR, HIDDEN, Replay, mlp, remember,
                   soft_update)

# ---- SAC 专属超参 ----
ALPHA_LR = 1e-4
INIT_ALPHA = 0.2
LOG_STD_MIN = -5.
LOG_STD_MAX = 2.
TARGET_ENTROPY = -3.       # 负的动作维数


# %% 1. 压缩高斯 Actor：动作经 tanh 压缩到 [-1, 1]
class GaussianActor(nn.Module):
    def __init__(self, state_dim, action_dim=3):
        super().__init__()
        self.trunk = mlp(state_dim, HIDDEN)
        self.mean = nn.Linear(HIDDEN, action_dim)
        self.log_std = nn.Linear(HIDDEN, action_dim)

    def forward(self, state):
        hidden = self.trunk(state)
        log_std = self.log_std(hidden).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return self.mean(hidden), log_std

    def sample(self, state, generator=None):
        # 1) 重参数化采样
        mean, log_std = self.forward(state)
        std = log_std.exp()
        if generator is None:
            raw = mean + std * torch.randn_like(mean)
        else:
            raw = mean + std * torch.randn(mean.shape, generator=generator, dtype=mean.dtype)
        action = torch.tanh(raw)
        # 2) 对数概率含 tanh 压缩项
        logp = Normal(mean, std).log_prob(raw) - torch.log(1. - action.pow(2) + 1e-6)
        return action, logp.sum(-1, keepdim=True)

    def deterministic(self, state):
        mean, _ = self.forward(state)
        return torch.tanh(mean)


# %% 2. SAC：双 Critic + 熵正则 + 目标熵自动调温
class SAC:
    def __init__(self, state_dim, seed):
        # 1) 随机数
        self.rng = np.random.default_rng(seed)
        self.generator = torch.Generator().manual_seed(seed)
        # 2) 网络：高斯 Actor + 双 Critic
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.actor = GaussianActor(state_dim)
            self.critic1 = mlp(state_dim + 3, 1)
            self.critic2 = mlp(state_dim + 3, 1)
        self.target_critic1 = deepcopy(self.critic1).requires_grad_(False)
        self.target_critic2 = deepcopy(self.critic2).requires_grad_(False)

        # 3) 优化器、熵系数 α、经验池、计数器
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=ACTOR_LR)
        self.critic1_opt = torch.optim.Adam(self.critic1.parameters(), lr=CRITIC_LR)
        self.critic2_opt = torch.optim.Adam(self.critic2.parameters(), lr=CRITIC_LR)
        self.log_alpha = torch.tensor(np.log(INIT_ALPHA), dtype=torch.float32, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=ALPHA_LR)
        self.widths = (state_dim, 3, 1, state_dim, 1)
        self.replay = Replay(self.widths)
        self.validation = {}

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs, explore=False):
        # 训练按分布采样，评估取分布均值
        state = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        if explore:
            action = self.actor.sample(state, self.generator)[0]
        else:
            action = self.actor.deterministic(state)
        return action.numpy()[0].clip(-1., 1.)

    def learn(self, obs, action, reward, next_obs, done, gamma):
        # 1) 存经验
        if not remember(self.replay, obs, action, reward, next_obs, done):
            return

        # 2) 取一批
        batch = self.replay.sample(self.rng, BATCH)
        s, a, r, ns, terminal = torch.from_numpy(batch).split(self.widths, dim=1)

        # 3) 目标 Q：含下一状态熵项
        with torch.no_grad():
            next_a, next_logp = self.actor.sample(ns, self.generator)
            q_next = torch.min(self.target_critic1(torch.cat((ns, next_a), dim=1)),
                               self.target_critic2(torch.cat((ns, next_a), dim=1)))
            target = r + gamma * (1 - terminal) * (q_next - self.alpha.detach() * next_logp)

        # 4) 双 Critic 更新
        loss1 = nn.functional.mse_loss(self.critic1(torch.cat((s, a), dim=1)), target)
        self.critic1_opt.zero_grad()
        loss1.backward()
        self.critic1_opt.step()
        loss2 = nn.functional.mse_loss(self.critic2(torch.cat((s, a), dim=1)), target)
        self.critic2_opt.zero_grad()
        loss2.backward()
        self.critic2_opt.step()

        # 5) 策略更新：最小化 α·log π - min Q
        pi_a, logp = self.actor.sample(s, self.generator)
        q_pi = torch.min(self.critic1(torch.cat((s, pi_a), dim=1)),
                         self.critic2(torch.cat((s, pi_a), dim=1)))
        policy_loss = (self.alpha.detach() * logp - q_pi).mean()
        self.actor_opt.zero_grad()
        policy_loss.backward()
        self.actor_opt.step()

        # 6) 温度自动调整
        alpha_loss = -(self.log_alpha * (logp + TARGET_ENTROPY).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # 7) 目标 Critic 软更新
        soft_update((self.critic1, self.target_critic1),
                    (self.critic2, self.target_critic2))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(actor=self.actor.state_dict(),
                        log_alpha=self.log_alpha.detach().clone(),
                        validation=self.validation), path)

    def load(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.actor.load_state_dict(payload["actor"])
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        if "log_alpha" in payload:
            with torch.no_grad():
                self.log_alpha.copy_(payload["log_alpha"])
        self.validation = payload["validation"]
        return self
