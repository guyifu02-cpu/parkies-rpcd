"""v2/agents/ddpg.py
三维净预算 DDPG：Actor 输出 [HVAC, BES, EV] 三个动作 ∈ [-1, 1]，
Critic 学习提交给环境的预算；物理投影属于环境转移。
超参按论文表 4-2：隐层 128、回放 1e5、批量 128、Actor lr 1e-4、Critic lr 1e-3、软更新 0.005。
"""
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

# ---- 超参（论文表 4-2） ----
HIDDEN = 128
REPLAY_CAPACITY = 100_000
BATCH = 128
ACTOR_LR = 1e-4
CRITIC_LR = 1e-3
TAU = 0.005
EXPLORE_NOISE = 0.35          # 初始探索噪声
EXPLORE_NOISE_MIN = 0.04     # 最小探索噪声


def mlp(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
        nn.Linear(HIDDEN, outputs),
    )


class Replay:
    """定长环形经验池：每行依次为 (s, a, r, s', done)。"""

    def __init__(self, widths, capacity=REPLAY_CAPACITY):
        self.widths = tuple(int(w) for w in widths)
        self.capacity = int(capacity)
        self.buffer = np.empty((self.capacity, sum(self.widths)), dtype=np.float32)
        self.count = 0

    def push(self, row):
        self.buffer[self.count % self.capacity] = row
        self.count += 1

    def sample(self, rng, batch):
        # 在已有样本中无放回抽样，随机数顺序由调用方 rng 决定
        idx = rng.choice(min(self.count, self.capacity), batch, replace=False)
        return self.buffer[idx]


def remember(replay, obs, action, reward, next_obs, done):
    # 存一条经验；返回经验池是否已够一批
    row = np.concatenate((obs, action, [reward], next_obs, [done]))
    if not np.isfinite(row).all():
        raise ValueError("Non-finite experience")
    replay.push(row)
    return replay.count >= BATCH


def soft_update(*pairs, tau=TAU):
    # 目标网络软更新：θ' ← τθ + (1-τ)θ'
    with torch.no_grad():
        for online, target in pairs:
            for param, delayed in zip(online.parameters(), target.parameters()):
                delayed.lerp_(param, tau)


class _DeterministicAgent:
    """DDPG 与 TD3 共用的确定性 Actor 接口：探索、存载、验证结果。"""

    def set_explore_noise(self, value: float) -> None:
        # 训练循环按回合衰减探索噪声
        self.explore_noise = float(value)

    @torch.no_grad()
    def act(self, obs, explore=False):
        action = self.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        if explore:
            action += self.rng.normal(0., self.explore_noise, 3)
        return action.clip(-1., 1.)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(actor=self.actor.state_dict(), validation=self.validation), path)

    def load(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.actor.load_state_dict(payload["actor"])
        self.target_actor.load_state_dict(payload["actor"])
        self.validation = payload["validation"]
        return self


class DDPG(_DeterministicAgent):
    def __init__(self, state_dim, seed):
        # 1) 随机数
        self.rng = np.random.default_rng(seed)
        # 2) 网络：Actor(state -> 3) + Critic(state+action -> 1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.actor = nn.Sequential(mlp(state_dim, 3), nn.Tanh())
            self.critic = mlp(state_dim + 3, 1)
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.target_critic = deepcopy(self.critic).requires_grad_(False)

        # 3) 优化器与经验池
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=ACTOR_LR)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=CRITIC_LR)
        self.widths = (state_dim, 3, 1, state_dim, 1)
        self.replay = Replay(self.widths)
        self.explore_noise = EXPLORE_NOISE
        self.validation = {}

    def learn(self, obs, action, reward, next_obs, done, gamma):
        # 1) 存经验
        if not remember(self.replay, obs, action, reward, next_obs, done):
            return

        # 2) 取一批
        batch = self.replay.sample(self.rng, BATCH)
        s, a, r, ns, terminal = torch.from_numpy(batch).split(self.widths, dim=1)

        # 3) Critic：目标 y = r + γ(1-done) Q'(s', μ'(s'))
        with torch.no_grad():
            q_next = self.target_critic(torch.cat((ns, self.target_actor(ns)), dim=1))
            target = r + gamma * (1 - terminal) * q_next
        q = self.critic(torch.cat((s, a), dim=1))
        self.critic_opt.zero_grad()
        nn.functional.mse_loss(q, target).backward()
        self.critic_opt.step()

        # 4) Actor：最大化 Q(s, μ(s))
        self.critic.requires_grad_(False)
        loss = -self.critic(torch.cat((s, self.actor(s)), dim=1)).mean()
        self.actor_opt.zero_grad()
        loss.backward()
        self.actor_opt.step()
        self.critic.requires_grad_(True)

        # 5) 目标网络软更新
        soft_update((self.actor, self.target_actor), (self.critic, self.target_critic))
