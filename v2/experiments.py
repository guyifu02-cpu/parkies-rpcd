"""第四章 V2 实验清单与执行器。

实验编号沿用旧版含义（见 docs/第四章实验.md），但场景、方法、种子与产出全部按 V2
接口重新定义，不搬旧代码。训练日、验证日、测试日三段互斥：
  训练日 3001 起递增（与旧版按种子递增的约定一致，且不与验证/测试日冲突）；
  验证日 1001-1003（与 v2.train.VALIDATION 同源）；
  测试日 2001-2010（与 v2.__main__ 的复评集合同源）。

产物只有两类：实验表（CSV，写入 v2/analysis/paths.py 定义的 DATA_ROOT）与图
（由 v2/analysis/figures.py 读取实验表后生成）。绘图层不读旧版 results/。

本轮只交付**清单与参数**：import 本模块不会执行任何实验，
run_experiments() 必须显式调用（成图入口用 --run-experiments 才会触发）。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from dataclasses import dataclass, field, replace

import numpy as np

from .agents.ddpg import DDPG
from .analysis import paths
from .analysis.metrics import DAY_COLUMNS, TRACE_COLUMNS, day_row, read_table, write_table
from .config import Config
from .data import Day, scenario
from .env import CampusEnv
from .evaluate import evaluate_methods, trajectory
from .train import VALIDATION

# ---------------- 日期集合（三段互斥） ----------------
VALIDATION_DAYS = tuple(VALIDATION)          # (1001, 1002, 1003)
TEST_DAYS = tuple(range(2001, 2011))         # 2001-2010
TRAIN_DAY_START = 3001                       # 训练日与验证/测试日不重叠

#: 实验规格版本。改动实验定义时同步改这里，避免旧表被当成新结果。
SPEC_VERSION = "v2-exp-2026-12-20"

#: 验证间隔（回合）
VALID_INTERVAL = 10


def train_day(episode: int) -> int:
    """第 episode 回合的训练日。"""
    return TRAIN_DAY_START + episode - 1


# ---------------- 对照方法（非学习基线） ----------------
def rule_price(obs):
    """电价跟随规则：低价充放电、高价放电，碳因子高时限制 EV 反送。

    obs 的第 5-8 项是 RPCD 块（可再生富余、电价、碳强度、离站压力），
    位置与 v2/env.py 的观测构造一致。
    """
    rpcd = np.asarray(obs, dtype=float)[5:9]
    action = np.zeros(3)
    if rpcd[1] < 0.35:
        action[1] = 0.7
    elif rpcd[1] > 0.75:
        action[1] = -0.7
    if rpcd[0] > 0.45 or rpcd[1] < 0.35:
        action[2] = 0.5
    elif rpcd[2] > 0.65 and rpcd[3] < 0.5:
        action[2] = -0.2
    return action


def rule_neutral(obs):
    """中性运行：三个设备都取中性功率。"""
    return np.zeros(3)


#: 方法表。kind=learned 的方法由 v2.agents.ddpg.DDPG 训练得到。
METHODS = (
    ("RPCD-LyDDPG", "本文方法", "learned"),
    ("Rule-Price", "电价跟随规则", "rule"),
    ("Rule-Neutral", "中性运行规则", "rule"),
)


@dataclass(frozen=True)
class Experiment:
    """一个实验的完整定义：场景、方法、种子、回合与产出。"""

    key: str
    name_zh: str
    name_en: str
    scenario: str
    methods: tuple
    seeds: tuple
    episodes: int
    tables: tuple
    figures: tuple
    params: dict = field(default_factory=dict)
    test_days: tuple = TEST_DAYS
    note: str = ""

    def fingerprint(self) -> str:
        payload = json.dumps(dict(key=self.key, version=SPEC_VERSION,
                                  methods=list(self.methods), seeds=list(self.seeds),
                                  episodes=self.episodes, params=self.params,
                                  days=list(self.test_days)), sort_keys=True,
                                 ensure_ascii=False)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


# ---------------- 实验清单 ----------------
EXPERIMENTS = (
    Experiment(
        key="E1", name_zh="方法性能对比", name_en="Method performance comparison",
        scenario="基准园区（默认参数），10 个测试日",
        methods=("RPCD-LyDDPG", "Rule-Price", "Rule-Neutral"),
        seeds=(42,), episodes=120,
        tables=("main_performance",), figures=("4-03",),
        params=dict(quota_ratio=1.0, test_days=10)),
    Experiment(
        key="E2", name_zh="训练收敛过程", name_en="Training convergence",
        scenario="基准园区，验证日每 10 回合评估一次",
        methods=("RPCD-LyDDPG",), seeds=(42, 43), episodes=120,
        tables=("convergence",), figures=("4-04",),
        params=dict(validate_interval=VALID_INTERVAL)),
    Experiment(
        key="E3", name_zh="泛化能力", name_en="Generalization across scenarios",
        scenario="6 个外生场景（负荷、光伏、电价、碳因子、气温）",
        methods=("RPCD-LyDDPG", "Rule-Price", "Rule-Neutral"),
        seeds=(42,), episodes=120,
        tables=("generalization",), figures=("4-05",),
        params=dict(scenarios=6, days_per_scenario=2)),
    Experiment(
        key="E4", name_zh="扰动鲁棒性", name_en="Robustness under perturbation",
        scenario="负荷放大与电价噪声同时增加的 4 档扰动",
        methods=("RPCD-LyDDPG", "Rule-Price", "Rule-Neutral"),
        seeds=(42,), episodes=120,
        tables=("robustness",), figures=("4-06",),
        params=dict(levels=(0.0, 0.1, 0.2, 0.3))),
    Experiment(
        key="E5", name_zh="压力边界", name_en="Carbon quota pressure boundary",
        scenario="碳配额比例 0.5-1.3，同一策略在同一批测试日上评估",
        methods=("RPCD-LyDDPG", "Rule-Price", "Rule-Neutral"),
        seeds=(42,), episodes=120,
        tables=("pressure",), figures=("4-07", "4-11"),
        params=dict(levels=(0.5, 0.7, 0.85, 1.0, 1.15, 1.3))),
    Experiment(
        key="E6", name_zh="机制消融", name_en="Mechanism ablation",
        scenario="Lyapunov 漂移项与动作修正项分别关闭后重新训练",
        methods=("RPCD-LyDDPG",), seeds=(42,), episodes=120,
        tables=("mechanism_ablation",), figures=("4-08",),
        params=dict(drift_weight=(1.0, 0.0), correction_weight=(1.0, 0.0))),
    Experiment(
        key="E6b", name_zh="广义储能资源消融", name_en="Resource ablation",
        scenario="HVAC 柔性、BES、EV 充电、V2G 依次不可用（动作屏蔽）",
        methods=("RPCD-LyDDPG",), seeds=(42,), episodes=120,
        tables=("resource_ablation",), figures=("4-09",),
        params=dict(masks=("hvac", "bes", "ev", "v2g"))),
    Experiment(
        key="A5", name_zh="RPCD 信号消融", name_en="RPCD signal ablation",
        scenario="可再生富余、电价、碳强度、离站压力逐个屏蔽",
        methods=("RPCD-LyDDPG",), seeds=(42,), episodes=120,
        tables=("signal_ablation",), figures=("4-10",),
        params=dict(signals=("renewable", "price", "carbon", "deadline"))),
    Experiment(
        key="A6b", name_zh="碳配额与碳队列", name_en="Carbon quota and carbon queue",
        scenario="配额比例扫描 + Lyapunov 漂移权重扫描（碳队列代理）",
        methods=("RPCD-LyDDPG", "Rule-Price", "Rule-Neutral"),
        seeds=(42,), episodes=120,
        tables=("carbon_policy",), figures=("4-11",),
        params=dict(queue_weights=(0.0, 1.0, 2.0))),
    Experiment(
        key="E8", name_zh="在线决策时间", name_en="Online decision time",
        scenario="3 个测试日上的单步决策耗时",
        methods=("RPCD-LyDDPG", "Rule-Price", "Rule-Neutral"),
        seeds=(42,), episodes=120,
        tables=("decision_time",), figures=("4-12",),
        params=dict(days=3)),
    Experiment(
        key="E7", name_zh="典型日轨迹", name_en="Typical day trajectory",
        scenario="测试日 2001 的逐时功率、碳预算与四类约束余量",
        methods=("RPCD-LyDDPG",), seeds=(42,), episodes=120,
        tables=("typical_day",), figures=("4-01", "4-02"),
        params=dict(day=2001)),
)

EXPERIMENTS_BY_KEY = {exp.key: exp for exp in EXPERIMENTS}


# ---------------- 场景构造 ----------------
GENERALIZATION_SCENARIOS = (
    ("Baseline", {}),
    ("Load +20%", dict(load_scale=1.2)),
    ("PV -40%", dict(pv_scale=0.6)),
    ("Price +30%", dict(price_scale=1.3)),
    ("Carbon +20%", dict(mu_scale=1.2)),
    ("Hotter +3 C", dict(temp_offset=3.0)),
)


def make_day(seed: int, dt: float, *, load_scale: float = 1.0, pv_scale: float = 1.0,
             price_scale: float = 1.0, mu_scale: float = 1.0, temp_offset: float = 0.0,
             price_noise: float = 0.0) -> Day:
    """按种子生成场景，并施加负荷/光伏/电价/碳因子/气温扰动。"""
    base = scenario(seed, dt)
    price = base.price * price_scale
    if price_noise:
        steps = max(int(round(1. / dt)), 1)
        rng = np.random.default_rng(seed + 7919)
        hourly = rng.normal(0., price_noise, len(base.price) // steps)
        price = price + np.repeat(hourly, steps)[:len(price)]
    day = Day(load=base.load * load_scale, pv=base.pv * pv_scale, wind=base.wind,
              outdoor=base.outdoor + temp_offset, price=price, mu=base.mu * mu_scale)
    day.validate(int(round(24. / dt)))
    return day


class DayEnv(CampusEnv):
    """固定当天的环境。用于场景泛化与扰动实验。"""

    def __init__(self, cfg, day):
        super().__init__(cfg)
        self.fixed_day = day

    def reset(self, seed=42, *, day=None):
        return super().reset(seed, day=self.fixed_day)


@contextlib.contextmanager
def masked_signals(*indices: int):
    """运行期屏蔽 RPCD 信号。

    v2/control/rpcd.py 还没有暴露配置开关，这里临时替换 v2.env 的信号函数。
    上下文退出后原样恢复，不改动他人模块。
    """
    import v2.env as env_module

    original = env_module.signals

    def patched(net_load, price, mu, deadline):
        values = np.asarray(original(net_load, price, mu, deadline), dtype=float).copy()
        for index in indices:
            values[index] = 0.
        return values

    env_module.signals = patched
    try:
        yield
    finally:
        env_module.signals = original


def masked_policy(policy, device: str = ""):
    """动作屏蔽：把某类资源的动作固定为中性，近似"资源不可用"。"""

    def act(obs):
        action = np.asarray(policy(obs), dtype=float).copy()
        if device == "hvac":
            action[0] = 0.
        elif device == "bes":
            action[1] = 0.
        elif device == "ev":
            action[2] = 0.
        elif device == "v2g":
            action[2] = max(action[2], 0.)
        return action

    return act


# ---------------- 训练 ----------------
_POLICY_CACHE = {}


def _cfg_fingerprint(cfg, seed: int, episodes: int) -> str:
    payload = json.dumps(dict(cfg=sorted(cfg.__dict__.items()), seed=seed,
                                  episodes=episodes, version=SPEC_VERSION),
                         sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def train_policy(cfg, episodes: int, seed: int, out=None):
    """按 v2.train 的口径训练，额外记录逐回合验证曲线。

    选型用 v2.train.validate（同一套验证日与排序规则），曲线用逐日轨迹汇总。
    """
    from .train import validate

    env = CampusEnv(cfg)
    agent = DDPG(len(env.reset(train_day(1))), seed)
    history = []
    best = None
    for episode in range(1, episodes + 1):
        obs = env.reset(train_day(episode))
        for _ in range(cfg.horizon):
            action = agent.act(obs, explore=True)
            next_obs, reward, done, _ = env.step(action)
            agent.learn(obs, action, reward, next_obs, done, gamma=.98 ** cfg.dt)
            obs = next_obs
            if done:
                break
        if episode % VALID_INTERVAL == 0 or episode == episodes:
            rows = []
            for day in VALIDATION_DAYS:
                traj = trajectory(env, agent.act, day)
                rows.append(day_row(traj, cfg, day=day, seed=seed))
            scores = validate(agent, env, episode)
            history.append(dict(method="RPCD-LyDDPG", seed=seed, episode=episode,
                                NetCost=scores["cost"], FeasibleDays=scores["feasible_days"],
                                Safe=scores["safe"],
                                ViolationFOM=float(np.mean([r["ViolationFOM"] for r in rows])),
                                CheckpointViolationFOM=float(np.mean([r["ViolationFOM"]
                                                                    for r in rows]))))
            rank = (-scores["feasible_days"], scores["cost"])
            if best is None or rank < best:
                best = rank
                agent.validation = scores
                if out is not None:
                    agent.save(out)
    if out is not None and best is None:
        agent.save(out)
    return agent, history


def policy_for(cfg, seed: int, episodes: int, *, want_history: bool = False):
    """取训练好的策略。权重与曲线都缓存到磁盘，避免重复训练。"""
    key = (seed, episodes, _cfg_fingerprint(cfg, seed, episodes))
    if key in _POLICY_CACHE:
        agent, history = _POLICY_CACHE[key]
        return (agent, history) if want_history else agent
    fingerprint = _cfg_fingerprint(cfg, seed, episodes)
    checkpoint = paths.CHECKPOINT_ROOT / f"policy_{fingerprint}.pt"
    history_path = paths.CHECKPOINT_ROOT / f"policy_{fingerprint}.json"
    history = []
    if checkpoint.exists() and (not want_history or history_path.exists()):
        agent = DDPG(len(CampusEnv(cfg).reset(train_day(1))), seed).load(checkpoint)
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
    else:
        agent, history = train_policy(cfg, episodes, seed, checkpoint)
        history_path.write_text(json.dumps(history, ensure_ascii=False), encoding="utf-8")
    _POLICY_CACHE[key] = (agent, history)
    return (agent, history) if want_history else agent


# ---------------- 各实验的执行器 ----------------
def _methods(agent, *, variants=None):
    """默认方法集合。variants 用于把消融变体也放进同一批评估。"""
    methods = {"RPCD-LyDDPG": agent.act, "Rule-Price": rule_price, "Rule-Neutral": rule_neutral}
    if variants:
        methods.update(variants)
    return methods


def _rows(env, methods, days, cfg, **extra):
    rows = []
    for item in evaluate_methods(env, methods, days):
        row = day_row(item, cfg, method=item["method"], day=item["day"], **extra)
        rows.append(row)
    return rows


def _run_E1(exp):
    cfg = Config()
    agent = policy_for(cfg, exp.seeds[0], exp.episodes)
    env = CampusEnv(cfg)
    rows = _rows(env, _methods(agent), list(TEST_DAYS), cfg, seed=exp.seeds[0],
                 scenario="baseline", level="")
    write_table("main_performance", rows, DAY_COLUMNS)


def _run_E2(exp):
    cfg = Config()
    rows = []
    for seed in exp.seeds:
        _, history = policy_for(cfg, seed, exp.episodes, want_history=True)
        rows.extend(history)
    write_table("convergence", rows, ("method", "seed", "episode", "NetCost", "FeasibleDays",
                                      "Safe", "ViolationFOM", "CheckpointViolationFOM"))


def _run_E3(exp):
    cfg = Config()
    agent = policy_for(cfg, exp.seeds[0], exp.episodes)
    rows = []
    for name, kwargs in GENERALIZATION_SCENARIOS:
        for day in list(TEST_DAYS)[:exp.params.get("days_per_scenario", 2)]:
            env = DayEnv(cfg, make_day(day, cfg.dt, **kwargs))
            rows.extend(_rows(env, _methods(agent), [day], cfg, seed=exp.seeds[0],
                              scenario=name, level=""))
    write_table("generalization", rows, DAY_COLUMNS)


def _run_E4(exp):
    cfg = Config()
    agent = policy_for(cfg, exp.seeds[0], exp.episodes)
    rows = []
    for level in exp.params["levels"]:
        for day in list(TEST_DAYS)[:3]:
            env = DayEnv(cfg, make_day(day, cfg.dt, load_scale=1. + level,
                                       price_noise=0.15 * level))
            rows.extend(_rows(env, _methods(agent), [day], cfg, seed=exp.seeds[0],
                              scenario="perturbation", level=level))
    write_table("robustness", rows, DAY_COLUMNS)


def _quota_rows(cfg, agent, levels, seed):
    rows = []
    for ratio in levels:
        level_cfg = replace(cfg, quota=cfg.quota * ratio)
        env = CampusEnv(level_cfg)
        rows.extend(_rows(env, _methods(agent), list(TEST_DAYS), level_cfg, seed=seed,
                          scenario="quota", level=ratio))
    return rows


def _run_E5(exp):
    cfg = Config()
    agent = policy_for(cfg, exp.seeds[0], exp.episodes)
    rows = _quota_rows(cfg, agent, exp.params["levels"], exp.seeds[0])
    write_table("pressure", rows, DAY_COLUMNS)


def _run_E6(exp):
    variants = (("Full", 1.0, 1.0), ("No Lyapunov drift", 0.0, 1.0),
                ("No action correction", 1.0, 0.0))
    rows = []
    for label, drift, correction in variants:
        cfg = replace(Config(), drift_weight=drift, correction_weight=correction)
        agent = policy_for(cfg, exp.seeds[0], exp.episodes)
        env = CampusEnv(cfg)
        rows.extend(_rows(env, _methods(agent), list(TEST_DAYS), cfg, seed=exp.seeds[0],
                          scenario=label, level=""))
    write_table("mechanism_ablation", rows, DAY_COLUMNS)


def _run_E6b(exp):
    cfg = Config()
    agent = policy_for(cfg, exp.seeds[0], exp.episodes)
    variants = (("Full", ""), ("No HVAC flexibility", "hvac"), ("No BES", "bes"),
                ("No EV charging", "ev"), ("No V2G discharge", "v2g"))
    rows = []
    for label, device in variants:
        env = CampusEnv(cfg)
        methods = {"RPCD-LyDDPG": masked_policy(agent.act, device)}
        rows.extend(_rows(env, methods, list(TEST_DAYS), cfg, seed=exp.seeds[0],
                          scenario=label, level=""))
    write_table("resource_ablation", rows, DAY_COLUMNS)


def _run_A5(exp):
    cfg = Config()
    agent = policy_for(cfg, exp.seeds[0], exp.episodes)
    variants = (("Full", ()), ("No renewable signal", (0,)), ("No price signal", (1,)),
                ("No carbon signal", (2,)), ("No deadline signal", (3,)))
    rows = []
    for label, masked in variants:
        with masked_signals(*masked):
            env = CampusEnv(cfg)
            rows.extend(_rows(env, _methods(agent), list(TEST_DAYS), cfg, seed=exp.seeds[0],
                              scenario=label, level=""))
    write_table("signal_ablation", rows, DAY_COLUMNS)


def _run_A6b(exp):
    cfg = Config()
    rows = []
    for weight in exp.params["queue_weights"]:
        level_cfg = replace(cfg, drift_weight=weight)
        agent = policy_for(level_cfg, exp.seeds[0], exp.episodes)
        env = CampusEnv(level_cfg)
        rows.extend(_rows(env, _methods(agent), list(TEST_DAYS), level_cfg, seed=exp.seeds[0],
                          scenario="queue", level=weight))
    quota_rows = [row for row in read_table("pressure") if row.get("scenario") == "quota"]
    write_table("carbon_policy", quota_rows + rows, DAY_COLUMNS)


def _run_E8(exp):
    cfg = Config()
    agent = policy_for(cfg, exp.seeds[0], exp.episodes)
    env = CampusEnv(cfg)
    rows = []
    for name, policy in _methods(agent).items():
        for day in list(TEST_DAYS)[:exp.params.get("days", 3)]:
            traj = trajectory(env, policy, day)
            for step in traj["steps"][1:]:
                rows.append(dict(method=name, day=day, t=step["t"],
                                 decision_ms=step["decision_ms"]))
    write_table("decision_time", rows, ("method", "day", "t", "decision_ms"))


def _run_E7(exp):
    cfg = Config()
    agent = policy_for(cfg, exp.seeds[0], exp.episodes)
    env = CampusEnv(cfg)
    day = exp.params.get("day", 2001)
    traj = trajectory(env, agent.act, day)
    # env.remaining 是中性轨迹下的逐时剩余预算分配（与实际支出口径一致）
    plan = np.asarray(env.remaining, dtype=float)
    quota = float(cfg.quota)
    rows = []
    for index, step in enumerate(traj["steps"]):
        rows.append(dict(
            t=step["t"], hour=step["hour"], pv=step["pv"], wt=step["wt"],
            grid_buy=step["grid"], base_load=step["base_load"],
            hvac_total=step["power"][0], bes_ch=step["power"][1], ev_ch=step["power"][2],
            ren_curtail=step["curtail"], cum_emission=step["cum_emission"],
            cum_carbon_quota=quota * (index + 1) / len(traj["steps"]),
            carbon_left=quota - step["cum_emission"],
            budget_left=float(plan[index]),
            comfort_margin=step.get("comfort_margin", float("nan")),
            bes_margin=step.get("bes_margin", float("nan")),
            ev_margin=step.get("ev_margin", float("nan")),
            grid_margin=cfg.grid_limit - step["grid"],
            carbon_margin=quota - step["cum_emission"],
            net_cost=step["cost"]))
    write_table("typical_day", rows, TRACE_COLUMNS + ("carbon_left", "budget_left",
                                                 "comfort_margin", "bes_margin",
                                                 "ev_margin", "grid_margin",
                                                 "carbon_margin", "net_cost"))


RUNNERS = {"E1": _run_E1, "E2": _run_E2, "E3": _run_E3, "E4": _run_E4, "E5": _run_E5,
           "E6": _run_E6, "E6b": _run_E6b, "A5": _run_A5, "A6b": _run_A6b, "E8": _run_E8,
           "E7": _run_E7}


# ---------------- 调度 ----------------
def _manifest_path():
    return paths.ANALYSIS_ROOT / "manifest.json"


def _load_manifest():
    path = _manifest_path()
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_manifest(manifest):
    path = _manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _ready(exp, manifest):
    if not all(paths.data_path(name).exists() for name in exp.tables):
        return False
    return manifest.get(exp.key, {}).get("fingerprint") == exp.fingerprint()


def run_experiments(keys=None, *, refresh: bool = False, verbose: bool = True) -> list:
    """执行实验清单，写出实验表。已存在且指纹一致的表会跳过。

    返回本次真正执行的实验 key 列表。
    """
    paths.ensure_dirs()
    manifest = _load_manifest()
    done = []
    for exp in EXPERIMENTS:
        if keys and exp.key not in keys:
            continue
        if not refresh and _ready(exp, manifest):
            if verbose:
                print(f"[skip] {exp.key} {exp.name_zh}（已有最新结果）")
            continue
        if verbose:
            print(f"[run ] {exp.key} {exp.name_zh} ...")
        RUNNERS[exp.key](exp)
        manifest[exp.key] = dict(fingerprint=exp.fingerprint(), tables=list(exp.tables))
        done.append(exp.key)
    _save_manifest(manifest)
    return done


def list_experiments() -> None:
    """打印实验清单。"""
    print("编号  名称                    方法                  种子    回合  产出表                 图号")
    print("-" * 118)
    for exp in EXPERIMENTS:
        print(f"{exp.key:5s} {exp.name_zh:20s} {', '.join(exp.methods):20s} "
              f"{str(exp.seeds):9s} {exp.episodes:4d} {', '.join(exp.tables):22s} "
              f"{', '.join(exp.figures)}")
