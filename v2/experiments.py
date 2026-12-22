"""v2/experiments.py
第四章实验登记表与执行器：清单 → 场景 → 策略 → 逐日评估 → 实验表 CSV → 出图。

用法：
    python -m v2 figures --run-experiments   先跑实验再出图
    run_experiments(["E1", "A6b"])            只跑指定实验（自动补跑依赖）
    run_experiments(["E1"], episodes=2)       冒烟：临时改回合数
    list_experiments()                        打印登记表

日期三段互斥：训练日 3001 起随回合递增；验证日 1001-1003；测试日 2001-2010。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import time
from dataclasses import dataclass, field, fields, replace

import numpy as np

from .agents.ddpg import DDPG
from .agents.sac import SAC
from .agents.td3 import TD3
from .analysis import paths
from .analysis.metrics import (DAY_COLUMNS, TRACE_COLUMNS, TYPICAL_COLUMNS, day_row,
                               group_mean, read_table, write_table)
from .baselines import MPC, Rule
from .config import Case, Config
from .data import Day, scenario
from .env import CampusEnv, OBS_SIZE
from .evaluate import trajectory
from .train import VALIDATION, train_agent


# %% 1. 日期集合与实验协议常量
VALIDATION_DAYS = tuple(VALIDATION)          # 验证日 1001-1003
TEST_DAYS = tuple(range(2001, 2011))         # 测试日 2001-2010
SPEC_VERSION = "v2-exp-2026-12-21-r2"        # 实验规格版本（改实验定义时同步改）
EPISODES = 300                               # 论文 4.4.1 的训练回合数
SEEDS_MAIN = (42, 123, 256, 777, 2024)       # 论文 4.4.1 的 5 个报告种子
SEEDS_REP = (2024,)                          # 其余实验的代表种子
BEHAVIOR_SEEDS = tuple(range(1, 21))         # 论文 4.4.9 的 20 组行为种子

# 收敛曲线、决策时间、典型日轨迹的列口径
CONVERGENCE_COLUMNS = ("method", "seed", "episode", "NetCost", "FeasibleDays",
                       "Safe", "ViolationFOM", "CheckpointViolationFOM")
DECISION_COLUMNS = ("method", "day", "t", "decision_ms")


# %% 2. 方法表（6 种，已删除 PureLyap）
METHODS = (
    ("RPCD-LyDDPG", "本文方法", "learned"),
    ("DDPG", "普通DDPG", "learned"),
    ("TD3", "普通TD3", "learned"),
    ("SAC", "普通SAC", "learned"),
    ("Rule", "规则调度", "policy"),
    ("MPC", "简化MPC", "policy"),
)
METHOD_NAMES = tuple(name for name, _, _ in METHODS)
LEARNED_NAMES = tuple(name for name, _, kind in METHODS if kind == "learned")

# 策略型基线 → 基线类（与 baselines.py 的类名一致）
_POLICY_CLS = {"Rule": Rule, "MPC": MPC}
# 学习算法 → 智能体类；本文方法用 DDPG 智能体 + 环境侧协调与安全层
_LEARNED_CLS = {"RPCD-LyDDPG": DDPG, "DDPG": DDPG, "TD3": TD3, "SAC": SAC}
# 基线环境：关协调与安全层（因此会出现碳超额与越限，复现论文表 4-7 现象）
_BASE_CASE = Case(use_coordination=False, use_safety=False)
# 本文方法环境：开协调与安全层
_PROPOSED_CASE = Case(use_coordination=True, use_safety=True)


@dataclass(frozen=True)
class MethodSpec:
    # 一个对照方法的完整定义：算法类型、智能体类、基线名、环境算例
    name: str
    kind: str                 # learned / policy
    agent: object = None      # 学习型方法的智能体类
    policy: str = ""          # 策略型方法的基线名
    case: Case = None         # 方法自带的环境算例开关


def _method_specs():
    # 方法表 → 可执行的方法定义
    specs = {}
    for name, _, kind in METHODS:
        if kind == "learned":
            case = _PROPOSED_CASE if name == "RPCD-LyDDPG" else _BASE_CASE
            specs[name] = MethodSpec(name, kind, agent=_LEARNED_CLS[name], case=case)
        else:
            specs[name] = MethodSpec(name, kind, policy=name, case=_BASE_CASE)
    return specs


METHOD_SPECS = _method_specs()


# %% 3. 场景表（外生日扰动 + 算例开关 + 全局参数）
@dataclass(frozen=True)
class Scenario:
    # 一个扫描点：场景名、档位、外生日扰动、算例开关、全局参数、屏蔽项
    name: str
    level: object = ""
    day: dict = field(default_factory=dict)      # make_day 的外生日扰动
    case: dict = field(default_factory=dict)     # Case 覆盖（设备/队列/行为）
    cfg: dict = field(default_factory=dict)      # Config 覆盖（配额、漂移权重等）
    mask: str = ""                               # 资源消融屏蔽的设备
    indices: tuple = ()                          # RPCD 信号消融屏蔽的下标


_CASE_FIELDS = {f.name for f in fields(Case)}


def _case(**overrides):
    # 生成算例覆盖字典；未知字段直接报错，避免实验参数被悄悄忽略
    unknown = sorted(set(overrides) - _CASE_FIELDS)
    if unknown:
        raise ValueError(f"Case 不支持字段：{', '.join(unknown)}")
    return dict(overrides)


def _merge_case(base: Case, overrides: dict) -> Case:
    # 方法算例 + 场景覆盖 = 实际算例
    return replace(base, **overrides) if overrides else base


def _scaled_counts(scale: float) -> tuple:
    # 车队数量按渗透率缩放
    return tuple(max(1, int(round(count * scale))) for count in Case().ev_counts)


def _queue_weights(family: str, weight: float) -> tuple:
    # 四队列逐项权重：HVAC / BES / EV / 碳
    order = ("hvac", "bes", "ev", "carbon")
    weights = [1., 1., 1., 1.]
    weights[order.index(family)] = weight
    return tuple(weights)


# 3.1 泛化场景（论文 4.4.4 的 12 个外生场景）
_GENERALIZATION = (
    Scenario("G0_NormalDay", 0.0),
    Scenario("G1_SunnyHighRES", 0.3, dict(pv_scale=1.3, wind_scale=1.2)),
    Scenario("G2_CloudyLowPV", 0.4, dict(pv_scale=0.6)),
    Scenario("G3_WindyDay", 0.8, dict(pv_scale=0.9, wind_scale=1.8)),
    Scenario("G4_HotHVACDay", 4.0, dict(temp_offset=4.0)),
    Scenario("G6_EVLowPenetration", 0.6, case=_case(ev_counts=_scaled_counts(0.6))),
    Scenario("G7_EVHighPenetration", 1.5, case=_case(ev_counts=_scaled_counts(1.5))),
    Scenario("G8_EVHighTargetSOC", 0.1, case=_case(ev_target_delta=(0.1, 0.1, 0.1, 0.1))),
    Scenario("G9_EVPrivateDominant", 140, case=_case(ev_counts=(140, 20, 20, 20))),
    Scenario("G10_EVTaxiLike", 80, case=_case(ev_counts=(70, 80, 25, 25))),
    Scenario("G11_EVPublicService", 80, case=_case(ev_counts=(50, 50, 80, 40))),
    Scenario("G12_EVLowV2G", 0.3, case=_case(ev_v2g_scale=0.3)),
)
# 3.2 扰动场景（论文 4.4.4 的 23 个扰动场景）
_PERTURBATION = (
    Scenario("P00_Nominal", 0.00),
    Scenario("P01_RESForecast-10", 0.10, dict(pv_scale=0.9)),
    Scenario("P02_RESForecast-20", 0.20, dict(pv_scale=0.8)),
    Scenario("P03_RESForecast-30", 0.30, dict(pv_scale=0.7)),
    Scenario("P04_LoadForecast+10", 0.10, dict(load_scale=1.10)),
    Scenario("P05_LoadForecast+20", 0.20, dict(load_scale=1.20)),
    Scenario("P06_LoadForecast+30", 0.30, dict(load_scale=1.30)),
    Scenario("P07_PriceUp-20", 0.20, dict(price_scale=1.20)),
    Scenario("P08_PriceDown-20", 0.20, dict(price_scale=0.80)),
    Scenario("P09_PriceNoise-20", 0.20, dict(price_noise=0.20)),
    Scenario("P10_Temp+2C", 0.10, dict(temp_offset=2.0)),
    Scenario("P11_SourceDown-10", 0.10, dict(pv_scale=0.9, wind_scale=0.9)),
    Scenario("P12_SourceDown-20", 0.20, dict(pv_scale=0.8, wind_scale=0.8)),
    Scenario("P13_SourceDown-30", 0.30, dict(pv_scale=0.7, wind_scale=0.7)),
    Scenario("P14_ThermalLoad+5", 0.05, dict(load_scale=1.05, temp_offset=1.0)),
    Scenario("P15_ThermalLoad+10", 0.10, dict(load_scale=1.10, temp_offset=2.0)),
    Scenario("P16_ThermalLoad+20", 0.20, dict(load_scale=1.20, temp_offset=3.0)),
    Scenario("P17_CarbonFactor+5", 0.05, dict(mu_scale=1.05)),
    Scenario("P18_CarbonFactor+10", 0.10, dict(mu_scale=1.10)),
    Scenario("P19_CarbonFactor+15", 0.15, dict(mu_scale=1.15)),
    Scenario("P20_EVMobility-10", 0.10, dict(),
             case=_case(ev_target_delta=(0.006,) * 4, ev_counts=_scaled_counts(1.10))),
    Scenario("P21_EVMobility-20", 0.20, dict(),
             case=_case(ev_target_delta=(0.012,) * 4, ev_counts=_scaled_counts(1.20))),
    Scenario("P22_EVMobility-30", 0.30, dict(),
             case=_case(ev_target_delta=(0.018,) * 4, ev_counts=_scaled_counts(1.30))),
)

# 3.3 压力边界（论文 4.4.4 的四类约束边界）
_PRESSURE = (
    tuple(Scenario("carbon_quota", ratio, cfg=dict(quota=Config().quota * ratio))
          for ratio in (0.50, 0.70, 0.85, 1.00, 1.15, 1.30))
    + tuple(Scenario("ev_target", delta, case=_case(ev_target_delta=(delta,) * 4))
            for delta in (0.00, 0.05, 0.10, 0.20, 0.30))
    + tuple(Scenario("bes_reference", scale,
                     case=_case(bes_capacity=1000. * scale, bes_rating=300. * scale))
            for scale in (0.50, 0.75, 1.00, 1.25, 1.50))
    + tuple(Scenario("comfort_band", scale, case=_case(hvac_band_scale=scale))
            for scale in (1.00, 0.90, 0.80, 0.70, 0.60))
)

# 3.4 机制消融 M0-M3（论文 4.4.5）
_MECHANISM = (
    Scenario("M0_ActorOnly", 0, cfg=dict(drift_weight=0.0),
             case=_case(use_coordination=False, use_safety=False)),
    Scenario("M1_AddQueues", 1, cfg=dict(drift_weight=1.0),
             case=_case(use_coordination=False, use_safety=False)),
    Scenario("M2_AddCoordinator", 2, cfg=dict(drift_weight=1.0),
             case=_case(use_coordination=True, use_safety=False)),
    Scenario("M3_FullQueueCoordSafety", 3, cfg=dict(drift_weight=1.0),
             case=_case(use_coordination=True, use_safety=True)),
)

# 3.5 资源消融 R0-R6（论文 4.4.5）
_RESOURCE = (
    Scenario("R0_NoFlexibleGES", 0, mask="all"),
    Scenario("R1_HVACOnly", 1, mask="bes,ev"),
    Scenario("R2_BESOnly", 2, mask="hvac,ev"),
    Scenario("R3_EVOnly", 3, mask="hvac,bes"),
    Scenario("R4_HVAC_BES", 4, mask="ev"),
    Scenario("R5_BES_EV", 5, mask="hvac"),
    Scenario("R6_FullGES", 6, mask=""),
)

# 3.6 RPCD 信号消融（论文 4.4.5）
_SIGNAL = (
    Scenario("S0_Full_RPCD", 0, indices=()),
    Scenario("S1_no_R_renewable", 1, indices=(0,)),
    Scenario("S2_no_P_price", 2, indices=(1,)),
    Scenario("S3_no_C_carbon", 3, indices=(2,)),
    Scenario("S4_no_D_deadline", 4, indices=(3,)),
)

# 3.7 设计空间（论文 4.4.6，16 个风光/EV/BES 配置点）
_DESIGN_ROWS = (
    ("D00_Baseline", 1.0, 1.0, 1.0, 1.0),
    ("D01_LowPV", .7, 1.0, 1.0, 1.0),
    ("D02_LowWT", 1.0, .7, 1.0, 1.0),
    ("D03_LowRES", .7, .7, 1.0, 1.0),
    ("D04_HighRES", 1.3, 1.3, 1.0, 1.0),
    ("D05_SmallBES", 1.0, 1.0, .5, 1.0),
    ("D06_LargeBES", 1.0, 1.0, 1.5, 1.0),
    ("D07_HighEV", 1.0, 1.0, 1.0, 1.2),
    ("D08_LowRES_SmallBES", .7, .7, .5, 1.0),
    ("D09_HighRES_LargeBES", 1.3, 1.3, 1.5, 1.0),
    ("D10_PVLow_WTHigh", .7, 1.3, 1.0, 1.0),
    ("D11_PVHigh_WTLow", 1.3, .7, 1.0, 1.0),
    ("D12_LowRES_LargeBES", .7, .7, 1.5, 1.0),
    ("D13_HighRES_SmallBES", 1.3, 1.3, .5, 1.0),
    ("D14_SmallBES_HighEV", 1.0, 1.0, .5, 1.2),
    ("D15_LargeBES_HighEV", 1.0, 1.0, 1.5, 1.2),
)
_DESIGN = tuple(
    Scenario(name, index, dict(pv_scale=pv, wind_scale=wind),
             case=_case(bes_capacity=1000. * bes, bes_rating=300. * bes,
                        ev_counts=_scaled_counts(ev)))
    for index, (name, pv, wind, bes, ev) in enumerate(_DESIGN_ROWS)
)

# 3.8 四队列逐项权重（论文 4.4.6，每族 0.6-1.4）
_QUEUE_WEIGHTS = tuple(
    Scenario(f"queue_{family}", weight, case=_case(queue_weights=_queue_weights(family, weight)))
    for family in ("hvac", "bes", "ev", "carbon")
    for weight in (0.6, 0.8, 1.0, 1.2, 1.4)
)

# 3.9 HVAC 舒适带 C0-C3（论文 4.4.7）
_HVAC_BANDS = (
    Scenario("C0_Default", 1.0, case=_case(hvac_band_scale=1.0, hvac_band_shift=0.0)),
    Scenario("C1_Relax", 1.2, case=_case(hvac_band_scale=1.2)),
    Scenario("C2_Wide", 1.4, case=_case(hvac_band_scale=1.4)),
    Scenario("C3_Wider", 1.6, case=_case(hvac_band_scale=1.6)),
)

# 3.10 BES 容量与往返效率（论文 4.4.7）
_BES = tuple(
    Scenario("capacity", scale, case=_case(bes_capacity=1000. * scale, bes_rating=300. * scale))
    for scale in (0.5, 0.75, 1.0, 1.25, 1.5)
) + tuple(
    # 扫描的是往返效率；BES 模型里的 eta 是单向效率，故取平方根
    Scenario("efficiency", eta, case=_case(bes_eta=eta ** 0.5))
    for eta in (0.88, 0.92, 0.95, 0.98)
)

# 3.11 EV 车队构成与渗透率（论文 4.4.7）
_EV_MIX = (
    Scenario("T0_Balanced", 0, case=_case(ev_counts=(50, 50, 50, 50))),
    Scenario("T1_PrivateDominant", 1, case=_case(ev_counts=(140, 20, 20, 20))),
    Scenario("T2_TaxiDominant", 2, case=_case(ev_counts=(70, 80, 25, 25))),
    Scenario("T3_BusDominant", 3, case=_case(ev_counts=(55, 25, 80, 40))),
    Scenario("T4_LogisticDominant", 4, case=_case(ev_counts=(70, 25, 25, 80))),
)
_EV_PENETRATION = tuple(
    Scenario(f"P{scale:.2f}", scale, case=_case(ev_counts=_scaled_counts(scale)))
    for scale in (0.5, 0.75, 1.0, 1.25)
)

# 3.12 用户行为不确定性（论文 4.4.9：确定性 + EV/HVAC/联合随机各 20 组）
def _hvac_shift(seed: int) -> float:
    # HVAC 偏好随机的代理：按种子确定 ±0.6 ℃ 的舒适带平移
    rng = np.random.default_rng(seed + 104729)
    return float(round(rng.uniform(-.6, .6), 3))


def _behavior_case(group: str, seed: int) -> dict:
    # 行为算例：EV 随机由 behavior_seed/behavior_scale 承担；
    # HVAC 偏好随机用按种子平移舒适带代理；联合组两者同时启用
    if group == "EV":
        return _case(behavior_seed=seed, behavior_scale=0.35)
    if group == "HVAC":
        return _case(hvac_band_shift=_hvac_shift(seed))
    return _case(behavior_seed=seed, behavior_scale=0.35, hvac_band_shift=_hvac_shift(seed))


_BEHAVIOR = (
    Scenario("deterministic", 0, case=_case(behavior_seed=None, behavior_scale=0.0)),
) + tuple(
    Scenario(group, seed, case=_behavior_case(group, seed))
    for group in ("EV", "HVAC", "joint")
    for seed in BEHAVIOR_SEEDS
)

# 场景登记表：实验用 scenarios 字段引用这里的键
SCENARIOS = {
    "generalization": _GENERALIZATION,
    "perturbation": _PERTURBATION,
    "pressure": _PRESSURE,
    "mechanism": _MECHANISM,
    "resource": _RESOURCE,
    "signal": _SIGNAL,
    "design_space": _DESIGN,
    "queue_weights": _QUEUE_WEIGHTS,
    "hvac_bands": _HVAC_BANDS,
    "bes_sensitivity": _BES,
    "ev_mix": _EV_MIX,
    "ev_penetration": _EV_PENETRATION,
    "behavior": _BEHAVIOR,
}


# %% 4. 实验登记表
@dataclass(frozen=True)
class Experiment:
    # 一条实验登记：key、中文名、方法、种子、表、图；其余按需覆盖
    key: str
    name: str
    methods: tuple
    seeds: tuple
    table: str
    figures: tuple
    episodes: int = EPISODES
    params: dict = field(default_factory=dict)
    scenarios: tuple = ()
    depends: tuple = ()

    @property
    def tables(self) -> tuple:
        # 兼容「实验 → 表」按元组遍历的现有公式
        return (self.table,)

    def fingerprint(self) -> str:
        payload = json.dumps(dict(key=self.key, version=SPEC_VERSION,
                                  methods=list(self.methods), seeds=list(self.seeds),
                                  episodes=self.episodes, params=self.params,
                                  scenarios=list(self.scenarios), depends=list(self.depends),
                                  days=list(TEST_DAYS)), sort_keys=True,
                                 ensure_ascii=False)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


# 实验清单（顺序即 run_experiments 的执行顺序，依赖项必须排在前面）
_RPCD = ("RPCD-LyDDPG",)
EXPERIMENTS = (
    Experiment("E1", "方法性能对比", METHOD_NAMES, SEEDS_MAIN[:1],
               "main_performance", ("4-03",)),
    Experiment("E2", "训练收敛过程", LEARNED_NAMES, SEEDS_MAIN[:1],
               "convergence", ("4-04",)),
    Experiment("E3", "泛化能力", METHOD_NAMES, SEEDS_REP,
               "generalization", ("4-05",), params=dict(days_per_scenario=2),
               scenarios=("generalization",)),
    Experiment("E4", "扰动鲁棒性", METHOD_NAMES, SEEDS_REP,
               "robustness", ("4-06",), params=dict(days_per_scenario=3),
               scenarios=("perturbation",)),
    Experiment("E5", "压力边界", _RPCD, SEEDS_REP,
               "pressure", ("4-07",), scenarios=("pressure",)),
    Experiment("E6", "机制消融", _RPCD, SEEDS_REP,
               "mechanism_ablation", ("4-08",), scenarios=("mechanism",)),
    Experiment("E6b", "广义储能资源消融", _RPCD, SEEDS_REP,
               "resource_ablation", ("4-09",), scenarios=("resource",)),
    Experiment("A5", "RPCD 信号消融", _RPCD, SEEDS_REP,
               "signal_ablation", ("4-10",), scenarios=("signal",)),
    Experiment("A6b", "碳配额与碳队列", _RPCD, SEEDS_REP,
               "carbon_policy", ("4-11",), depends=("E5",),
               params=dict(queue_levels=(0.5, 1.0, 1.5), quota_table="pressure")),
    Experiment("E8", "在线决策时间", METHOD_NAMES, SEEDS_REP,
               "decision_time", ("4-12",), params=dict(days=3)),
    Experiment("E7", "典型日轨迹", _RPCD, SEEDS_REP,
               "typical_day", ("4-01", "4-02"), params=dict(day=2001)),
    Experiment("A4b", "设计空间", _RPCD, SEEDS_REP,
               "design_space", ("4-13",), depends=("E1",), scenarios=("design_space",)),
    Experiment("E9", "四队列权重敏感性", _RPCD, SEEDS_REP,
               "queue_weights", ("4-14",), depends=("E1",), scenarios=("queue_weights",)),
    Experiment("A1", "HVAC 舒适带", _RPCD, SEEDS_REP,
               "hvac_variants", ("4-15",), depends=("E1",), scenarios=("hvac_bands",)),
    Experiment("A2", "BES 容量与效率", _RPCD, SEEDS_REP,
               "bes_sensitivity", ("4-16",), depends=("E1",), scenarios=("bes_sensitivity",)),
    Experiment("A3", "EV 车队构成", _RPCD, SEEDS_REP,
               "ev_mix", ("4-17",), depends=("E1",), scenarios=("ev_mix",)),
    Experiment("A3b", "EV 渗透率", _RPCD, SEEDS_REP,
               "ev_penetration", ("4-18",), depends=("E1",), scenarios=("ev_penetration",)),
    Experiment("E10", "用户行为不确定性", _RPCD, SEEDS_REP,
               "uncertainty", ("4-19",), depends=("E1",), scenarios=("behavior",)),
)

EXPERIMENTS_BY_KEY = {exp.key: exp for exp in EXPERIMENTS}


# %% 5. 场景构造（外生日、环境、屏蔽）
def make_day(seed: int, dt: float, *, load_scale: float = 1.0, pv_scale: float = 1.0,
             wind_scale: float = 1.0, price_scale: float = 1.0, mu_scale: float = 1.0,
             temp_offset: float = 0.0, price_noise: float = 0.0) -> Day:
    # 按种子生成基准日，再叠加负荷/风光/电价/碳因子/气温扰动
    base = scenario(seed, dt)
    price = base.price * price_scale
    if price_noise:
        steps = max(int(round(1. / dt)), 1)
        rng = np.random.default_rng(seed + 7919)
        hourly = rng.normal(0., price_noise, len(base.price) // steps)
        price = price + np.repeat(hourly, steps)[:len(price)]
        price = np.maximum(price, 0.01)       # 价格噪声不允许产生负电价
    day = Day(load=base.load * load_scale, pv=base.pv * pv_scale,
              wind=base.wind * wind_scale, outdoor=base.outdoor + temp_offset,
              price=price, mu=base.mu * mu_scale)
    day.validate(int(round(24. / dt)))
    return day


class DayEnv(CampusEnv):
    # 固定当天的环境（用于场景泛化与扰动实验）
    def __init__(self, cfg, day, case=None):
        super().__init__(cfg, case)
        self.fixed_day = day

    def reset(self, seed=42, *, day=None):
        return super().reset(seed, day=self.fixed_day)


@contextlib.contextmanager
def masked_signals(*indices: int):
    # 运行期屏蔽 RPCD 信号：临时替换 v2.env.signals，退出后恢复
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
    # 动作屏蔽：把某类资源的动作固定为中性；device 可为 hvac/bes/ev/all 或逗号组合
    devices = {item.strip() for item in device.split(",") if item.strip()}

    def act(obs):
        action = np.asarray(policy(obs), dtype=float).copy()
        if "all" in devices or "hvac" in devices:
            action[0] = 0.
        if "all" in devices or "bes" in devices:
            action[1] = 0.
        if "all" in devices or "ev" in devices:
            action[2] = 0.
        return action

    return act


# %% 6. 训练与策略缓存
_POLICY_CACHE = {}


def _fingerprint(cfg, case, seed, episodes, agent_cls) -> str:
    # 权重指纹：算例 + 算法类型 + 种子 + 回合数，缺一不可
    payload = json.dumps(dict(cfg=sorted(cfg.__dict__.items()),
                              case=sorted(case.__dict__.items()) if case is not None else {},
                              agent=agent_cls.__name__, seed=seed, episodes=episodes,
                              version=SPEC_VERSION),
                         sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def train_policy(cfg, episodes, seed, out=None, agent_cls=DDPG, case=None, label=""):
    # 训练只走 v2.train.train_agent 这套入口；这里只补实验曲线的 method/seed 列
    raw_history = []
    agent, raw_history = train_agent(cfg, episodes, seed, out=out, agent_cls=agent_cls,
                                     case=case, history=raw_history)
    method = label or agent_cls.__name__
    history = [dict(method=method, seed=seed, **item) for item in raw_history]
    return agent, history


def policy_for(cfg, seed, episodes, *, agent_cls=DDPG, case=None, label="",
               want_history=False):
    # 取训练好的策略：内存/磁盘缓存，避免重复训练；不同算法的权重互不覆盖
    fingerprint = _fingerprint(cfg, case, seed, episodes, agent_cls)
    key = (agent_cls.__name__, seed, episodes, fingerprint)
    cached = _POLICY_CACHE.get(key)
    if cached is not None and (not want_history or cached[1]):
        return cached if want_history else cached[0]

    stem = f"policy_{agent_cls.__name__.lower()}_{fingerprint}"
    checkpoint = paths.CHECKPOINT_ROOT / f"{stem}.pt"
    history_path = paths.CHECKPOINT_ROOT / f"{stem}.json"
    history = []
    if checkpoint.exists() and (not want_history or history_path.exists()):
        agent = agent_cls(OBS_SIZE, seed).load(checkpoint)
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
    else:
        agent, history = train_policy(cfg, episodes, seed, checkpoint,
                                      agent_cls=agent_cls, case=case, label=label)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps(history, ensure_ascii=False), encoding="utf-8")
    _POLICY_CACHE[key] = (agent, history)
    return (agent, history) if want_history else agent


def _entries(cfg, names, seed, episodes, overrides=None):
    # 方法名 → (策略, 算例)；学习型方法按方法各自训练并缓存
    out = {}
    for name in names:
        spec = METHOD_SPECS[name]
        case = _merge_case(spec.case, overrides or {})
        if spec.kind == "policy":
            out[name] = (_POLICY_CLS[spec.policy]().act, case)
        else:
            agent = policy_for(cfg, seed, episodes, agent_cls=spec.agent, case=case, label=name)
            out[name] = (agent.act, case)
    return out


def build_methods(cfg, names, seed, episodes, *, overrides=None):
    # 统一入口：方法名 → 策略函数（学习型方法在此各自训练并缓存）
    return {name: policy for name, (policy, _) in
            _entries(cfg, names, seed, episodes, overrides).items()}


# %% 7. 实验执行器
def _rows(cfg, entries, days, *, seed=None, scenario="", level=""):
    # 统一评估：逐方法建环境（算例开关随方法变化）后逐日评估
    rows = []
    for name, (policy, case) in entries.items():
        env = CampusEnv(cfg, case)
        for day in days:
            traj = trajectory(env, policy, day)
            rows.append(day_row(traj, cfg, method=name, day=day, seed=seed,
                                scenario=scenario, level=level))
    return rows


def _scenario_rows(cfg, names, policies, days, scenarios, *, seed=None):
    # 场景扫描：逐场景构造算例并评估（策略在基准算例上训练，零样本迁移）
    rows = []
    for item in scenarios:
        scfg = replace(cfg, **item.cfg) if item.cfg else cfg
        for name in names:
            case = _merge_case(METHOD_SPECS[name].case, item.case)
            if item.day:                        # 外生日扰动：每天一个固定日环境
                for day in days:
                    env = DayEnv(scfg, make_day(day, scfg.dt, **item.day), case=case)
                    traj = trajectory(env, policies[name], day)
                    rows.append(day_row(traj, scfg, method=name, day=day, seed=seed,
                                        scenario=item.name, level=item.level))
                continue
            env = CampusEnv(scfg, case)         # 算例类场景：环境可复用，逐日重置
            for day in days:
                traj = trajectory(env, policies[name], day)
                rows.append(day_row(traj, scfg, method=name, day=day, seed=seed,
                                    scenario=item.name, level=item.level))
    return rows


def _read_rows(name, **filters):
    # 读取依赖实验的表并按字段过滤
    if not paths.data_path(name).exists():
        raise FileNotFoundError(f"缺少依赖表 {name}：请先运行依赖实验")
    rows = read_table(name)
    return [row for row in rows
            if all(str(row.get(key, "")) == str(value) for key, value in filters.items())]


def _run_E1(exp):
    # 方法性能对比：登记表方法 × 测试日 × 种子
    cfg = Config()
    rows = []
    for seed in exp.seeds:
        entries = _entries(cfg, exp.methods, seed, exp.episodes)
        rows.extend(_rows(cfg, entries, TEST_DAYS, seed=seed, scenario="baseline"))
    write_table(exp.table, rows, DAY_COLUMNS)
    return rows


def _run_E2(exp):
    # 训练收敛：每个学习型方法的逐回合验证曲线
    cfg = Config()
    rows = []
    for seed in exp.seeds:
        for name in exp.methods:
            spec = METHOD_SPECS[name]
            _, history = policy_for(cfg, seed, exp.episodes, agent_cls=spec.agent,
                                    case=spec.case, label=name, want_history=True)
            rows.extend(history)
    write_table(exp.table, rows, CONVERGENCE_COLUMNS)
    return rows


def _run_E6(exp):
    # 机制消融：M0-M3 每级单独训练后评估
    cfg = Config()
    rows = []
    for seed in exp.seeds:
        for item in SCENARIOS["mechanism"]:
            vcfg = replace(cfg, **item.cfg) if item.cfg else cfg
            entries = _entries(vcfg, exp.methods, seed, exp.episodes, overrides=item.case)
            rows.extend(_rows(vcfg, entries, TEST_DAYS, seed=seed,
                              scenario=item.name, level=item.level))
    write_table(exp.table, rows, DAY_COLUMNS)
    return rows


def _run_E6b(exp):
    # 资源消融：R0-R6，动作屏蔽后评估（权重在基准算例上训练）
    cfg = Config()
    rows = []
    for seed in exp.seeds:
        entries = _entries(cfg, exp.methods, seed, exp.episodes)
        for item in SCENARIOS["resource"]:
            masked = {name: (masked_policy(policy, item.mask), case)
                      for name, (policy, case) in entries.items()}
            rows.extend(_rows(cfg, masked, TEST_DAYS, seed=seed,
                              scenario=item.name, level=item.level))
    write_table(exp.table, rows, DAY_COLUMNS)
    return rows


def _run_A5(exp):
    # RPCD 信号消融：运行期屏蔽四信号后评估
    cfg = Config()
    rows = []
    for seed in exp.seeds:
        entries = _entries(cfg, exp.methods, seed, exp.episodes)
        for item in SCENARIOS["signal"]:
            with masked_signals(*item.indices):
                rows.extend(_rows(cfg, entries, TEST_DAYS, seed=seed,
                                  scenario=item.name, level=item.level))
    write_table(exp.table, rows, DAY_COLUMNS)
    return rows


def _run_A6b(exp):
    # 碳配额与碳队列权重两条扫描：配额行复用 E5，队列权重逐档重新训练
    cfg = Config()
    quota_rows = []
    for row in _read_rows(exp.params["quota_table"], scenario="carbon_quota"):
        item = dict(row)
        item["scenario"] = "quota"
        quota_rows.append(item)

    rows = []
    for seed in exp.seeds:
        for weight in exp.params["queue_levels"]:
            overrides = _case(queue_weights=_queue_weights("carbon", weight))
            entries = _entries(cfg, exp.methods, seed, exp.episodes, overrides=overrides)
            rows.extend(_rows(cfg, entries, TEST_DAYS, seed=seed,
                              scenario="queue", level=weight))

    rows = quota_rows + rows
    write_table(exp.table, rows, DAY_COLUMNS)
    return rows


def _run_E8(exp):
    # 在线决策时间：逐方法逐日记录单步耗时（跳过第 0 步的首次推理）
    cfg = Config()
    days = list(TEST_DAYS)[:exp.params.get("days", 3)]
    rows = []
    for seed in exp.seeds:
        entries = _entries(cfg, exp.methods, seed, exp.episodes)
        for name, (policy, case) in entries.items():
            env = CampusEnv(cfg, case)
            for day in days:
                traj = trajectory(env, policy, day)
                for step in traj["steps"][1:]:
                    rows.append(dict(method=name, day=day, t=step["t"],
                                     decision_ms=step["decision_ms"]))
    write_table(exp.table, rows, DECISION_COLUMNS)
    return rows


def _run_E7(exp):
    # 典型日轨迹：逐时功率、碳预算与四类约束余量
    cfg = Config()
    seed = exp.seeds[0]
    name = exp.methods[0]
    policy, case = _entries(cfg, exp.methods, seed, exp.episodes)[name]
    env = CampusEnv(cfg, case)
    traj = trajectory(env, policy, exp.params.get("day", 2001))
    quota = float(cfg.quota)
    steps = traj["steps"]
    rows = []
    for index, step in enumerate(steps):
        # 碳配额按时间均匀分摊：累计配额减去累计排放即预算余额
        cum_quota = quota * (index + 1) / len(steps)
        carbon_left = quota - step["cum_emission"]
        rows.append(dict(
            t=step["t"], hour=step["hour"], pv=step["pv"], wt=step["wt"],
            grid_buy=step["grid"], bes_dis=max(-step["power"][1], 0.),
            ev_dis=max(-step["power"][2], 0.), base_load=step["base_load"],
            hvac_total=step["power"][0], bes_ch=step["power"][1], ev_ch=step["power"][2],
            ren_curtail=step["curtail"], cum_emission=step["cum_emission"],
            cum_carbon_quota=cum_quota,
            carbon_left=carbon_left, budget_left=cum_quota - step["cum_emission"],
            comfort_margin=step.get("comfort_margin", float("nan")),
            bes_margin=step.get("bes_margin", float("nan")),
            ev_margin=step.get("ev_margin", float("nan")),
            grid_margin=cfg.grid_limit - step["grid"],
            carbon_margin=carbon_left,
            net_cost=step["cost"]))
    write_table(exp.table, rows, TRACE_COLUMNS + TYPICAL_COLUMNS)
    return rows


def _run_scenario_experiment(exp):
    # 场景族实验：E3/E4/E5 与 A4b/A1/A2/A3/A3b/E9/E10 共用同一执行器。
    # 零样本迁移 E1 权重（同指纹直接读缓存/权重）；days_per_scenario 控制天数。
    cfg = Config()
    days = list(TEST_DAYS)[:exp.params.get("days_per_scenario", len(TEST_DAYS))]
    rows = []
    for seed in exp.seeds:
        policies = build_methods(cfg, exp.methods, seed, exp.episodes)
        rows.extend(_scenario_rows(cfg, exp.methods, policies, days,
                                   SCENARIOS[exp.scenarios[0]], seed=seed))
    write_table(exp.table, rows, DAY_COLUMNS)
    return rows


RUNNERS = {"E1": _run_E1, "E2": _run_E2, "E6": _run_E6, "E6b": _run_E6b,
           "A5": _run_A5, "A6b": _run_A6b, "E8": _run_E8, "E7": _run_E7}
RUNNERS.update({key: _run_scenario_experiment for key in (
    "E3", "E4", "E5", "A4b", "E9", "A1", "A2", "A3", "A3b", "E10")})


# %% 8. 运行调度：manifest 记录指纹，已跑且未改规格的实验直接跳过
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


def _ready(exp, manifest, effective=None):
    if not all(paths.data_path(name).exists() for name in exp.tables):
        return False
    if manifest.get(exp.key, {}).get("fingerprint") != exp.fingerprint():
        return False
    # 依赖表也要对得上当前规格：E5 换了种子/参数后，A6b 不能继续用旧配额行
    for key in exp.depends:
        dep = (effective or {}).get(key)
        if dep is not None and manifest.get(key, {}).get("fingerprint") != dep.fingerprint():
            return False
    return True


def _schedule(keys):
    # 展开依赖：先跑依赖实验，再跑自己
    order = []
    seen = set()

    def visit(exp):
        for key in exp.depends:
            visit(EXPERIMENTS_BY_KEY[key])
        if exp.key not in seen:
            seen.add(exp.key)
            order.append(exp)

    for exp in EXPERIMENTS:
        if not keys or exp.key in keys:
            visit(exp)
    return order


def _summary(rows):
    # 结果摘要：各方法的平均净成本与可行率
    if not rows or not {"NetCost", "OverallFeasible"} <= set(rows[0]):
        return ""
    grouped = group_mean(rows, ("method",), ("NetCost", "OverallFeasible"))
    return " | ".join(f"{item['method']} {item['NetCost']:.0f}/{item['OverallFeasible']:.2f}"
                      for item in grouped)


def _clear_policy_cache():
    # refresh=True 时连权重/历史一起清掉，保证真的重新训练，而不是只重写表
    _POLICY_CACHE.clear()
    for path in paths.CHECKPOINT_ROOT.glob("policy_*"):
        if path.is_file() and path.suffix in (".pt", ".json"):
            path.unlink()


def run_experiments(keys=None, *, refresh=False, verbose=True, episodes=None,
                    seeds=None, methods=None) -> list:
    """执行实验清单，写出实验表；已存在且指纹一致的跳过，返回本次执行的 key。

    episodes / seeds / methods 只覆盖本次运行，用来做短跑子集实验。
    refresh=True 会清掉策略权重/历史后重训，并强制重跑所选实验（含依赖）。
    """
    paths.ensure_dirs()
    manifest = _load_manifest()
    if refresh:
        _clear_policy_cache()

    schedule = _schedule(keys)
    effective = {}
    for item in schedule:
        exp = item
        if episodes:
            exp = replace(exp, episodes=int(episodes))
        if seeds:
            exp = replace(exp, seeds=tuple(int(seed) for seed in seeds))
        if methods:
            unknown = set(methods) - set(exp.methods)
            if unknown:
                raise ValueError(f"{exp.key} 不支持方法：{', '.join(sorted(unknown))}")
            exp = replace(exp, methods=tuple(methods))
        effective[exp.key] = exp

    done = []
    for item in schedule:
        exp = effective[item.key]
        if not refresh and _ready(exp, manifest, effective):
            if verbose:
                print(f"[skip] {exp.key} {exp.name}（已有最新结果）")
            continue
        if verbose:
            print(f"[run ] {exp.key} {exp.name} ...")
        started = time.perf_counter()
        rows = RUNNERS[exp.key](exp)
        elapsed = time.perf_counter() - started
        manifest[exp.key] = dict(fingerprint=exp.fingerprint(), tables=list(exp.tables),
                                 elapsed=round(elapsed, 1),
                                 finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        _save_manifest(manifest)          # 增量写：中途失败前面结果不丢
        if verbose:
            summary = _summary(rows)
            print(f"[done] {exp.key} {exp.name}  {elapsed:.1f}s  "
                  f"表: {', '.join(exp.tables)}" + (f"  {summary}" if summary else ""))
        done.append(exp.key)
    return done


def list_experiments() -> None:
    # 打印实验清单
    print("编号   名称                   方法数  种子        回合  产出表                  图号        依赖")
    print("-" * 118)
    for exp in EXPERIMENTS:
        print(f"{exp.key:6s} {exp.name:20s} {len(exp.methods):4d}  "
              f"{str(exp.seeds):12s} {exp.episodes:4d}  {', '.join(exp.tables):24s} "
              f"{', '.join(exp.figures):12s} {', '.join(exp.depends)}")
