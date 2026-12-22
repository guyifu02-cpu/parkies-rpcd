"""v2/train.py
训练与验证选型（唯一训练入口）。
日期三段互斥：训练日 3001 起随回合递增、验证日 1001-1003、测试日 2001-2010。
选型规则：先比达标日数，再比日均净成本；无合格候选也会保存权重。
"""
from .agents.ddpg import DDPG, EXPLORE_NOISE, EXPLORE_NOISE_MIN
from .analysis.metrics import violation_fom
from .evaluate import rollout

VALIDATION = (1001, 1002, 1003)
TRAIN_DAY_START = 3001
VALID_INTERVAL = 10          # 验证间隔（回合）


def train_day(episode: int) -> int:
    # 第 episode 回合的训练日
    return TRAIN_DAY_START + episode - 1


def _rollout_fom(row):
    # 与 analysis.metrics.violation_fom 同一口径：rollout 只有小写汇总键
    return violation_fom(dict(
        ComfortViolation=row["comfort"],
        BES_FinalSOCDev=row["bes_gap"],
        EV_TerminalGap=row["ev_gap"],
        CarbonExcess=row["carbon_excess"],
    ))


def validate(agent, env, episode):
    # 1) 三个验证日逐日 rollout
    rows = [rollout(env, agent.act, day) for day in VALIDATION]
    feasible_days = sum(row["safe"] for row in rows)
    costs = [row["cost"] for row in rows]
    # 2) 记录达标日数、日均成本与归一化违反量
    return dict(safe=feasible_days == len(VALIDATION), feasible_days=feasible_days,
                cost=sum(costs) / len(costs),
                violation_fom=sum(_rollout_fom(row) for row in rows) / len(rows),
                episode=episode, seeds=list(VALIDATION))


def train_agent(cfg, episodes: int, seed: int, out=None, agent_cls=DDPG, case=None,
                env=None, history=None):
    """训练一个策略并按验证日选型。

    out      : 权重保存路径（None 表示不保存）
    case     : 算例开关（None 表示基准算例）
    env      : 复用已有环境（None 表示自建）
    history  : 可选列表，每次验证追加一条记录
    返回 (agent, history)；返回的 agent 已恢复为验证最优的 Actor。
    """
    from .env import CampusEnv

    if episodes < 1:
        raise ValueError("episodes must be positive")
    if env is None:
        env = CampusEnv(cfg, case)
    if history is None:
        history = []

    agent = None
    best = None
    best_state = None
    best_fom = float("nan")
    for episode in range(1, episodes + 1):
        # 1) 训练一天（训练日从 3001 起）
        obs = env.reset(train_day(episode))
        if agent is None:
            agent = agent_cls(len(obs), seed)

        # 2) 探索噪声从 0.35 线性衰减到 0.04
        if hasattr(agent, "set_explore_noise"):
            ratio = (episode - 1) / max(episodes - 1, 1)
            agent.set_explore_noise(EXPLORE_NOISE + (EXPLORE_NOISE_MIN - EXPLORE_NOISE) * ratio)

        for _ in range(cfg.horizon):
            action = agent.act(obs, explore=True)
            next_obs, reward, done, _ = env.step(action)
            agent.learn(obs, action, reward, next_obs, done, gamma=.98 ** cfg.dt)
            obs = next_obs
            if done:
                break

        # 3) 每 VALID_INTERVAL 回合与最后一回合：验证 + 选型
        if episode % VALID_INTERVAL == 0 or episode == episodes:
            scores = validate(agent, env, episode)
            fom = scores["violation_fom"]
            rank = (-scores["feasible_days"], scores["cost"])
            if best is None or rank < best:
                best = rank
                best_fom = fom
                agent.validation = scores
                best_state = {name: value.detach().clone()
                              for name, value in agent.actor.state_dict().items()}
                if out is not None:
                    agent.save(out)
            history.append(dict(episode=episode, NetCost=scores["cost"],
                                FeasibleDays=scores["feasible_days"], Safe=int(scores["safe"]),
                                ViolationFOM=fom, CheckpointViolationFOM=best_fom))

    # 4) 返回验证最优 Actor；中间权重只在 max 处落盘
    agent.actor.load_state_dict(best_state)
    return agent, history


def train(cfg, episodes, seed, out, agent_cls=DDPG):
    """CLI 入口用的训练（与实验层同一套口径）。"""
    agent, _ = train_agent(cfg, episodes, seed, out=out, agent_cls=agent_cls)
    return agent
