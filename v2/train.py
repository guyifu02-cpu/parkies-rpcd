"""按独立验证日的四类约束选择策略，保留不合格策略的明确标记。"""
from .evaluate import rollout

from .agents.ddpg import DDPG


VALIDATION = (1001, 1002, 1003)
RESERVED = {*VALIDATION, *range(2001, 2011)}


def validate(agent, env, episode):
    rows = [rollout(env, agent.act, day) for day in VALIDATION]
    feasible_days = sum(row["safe"] for row in rows)
    costs = [row["cost"] for row in rows]
    return dict(safe=feasible_days == len(VALIDATION), feasible_days=feasible_days,
                cost=sum(costs) / len(costs), episode=episode, seeds=list(VALIDATION))


def train(cfg, episodes, seed, out, agent_cls=DDPG):
    """每十回合及最后一回合评估，先比较达标日数，再比较日均净成本。

    agent_cls 只需实现与 DDPG 相同的 act/learn/save/load 接口，
    因此 TD3 与 SAC 可以直接进入同一套验证日选型流程。
    """
    from .env import CampusEnv

    if episodes < 1:
        raise ValueError("episodes must be positive")
    env = CampusEnv(cfg)
    best = None
    day = seed
    for episode in range(1, episodes + 1):
        while day in RESERVED:
            day += 1
        obs = env.reset(day)
        if episode == 1:
            agent = agent_cls(len(obs), seed)
        day += 1
        for _ in range(cfg.horizon):
            action = agent.act(obs, explore=True)
            next_obs, reward, done, _ = env.step(action)
            agent.learn(obs, action, reward, next_obs, done, gamma=.98 ** cfg.dt)
            obs = next_obs
            if done:
                break
        if episode % 10 == 0 or episode == episodes:
            scores = validate(agent, env, episode)
            rank = (-scores["feasible_days"], scores["cost"])
            if best is None or rank < best:
                best = rank
                agent.validation = scores
                agent.save(out)
    return agent.load(out)
