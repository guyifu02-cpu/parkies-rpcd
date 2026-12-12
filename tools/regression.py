# -*- coding: utf-8 -*-
"""重构回归工具：捕获 / 比对确定性基线。

用法
----
    python tools/regression.py capture                 # 写入 tests/golden/dispatch_v2.json
    python tools/regression.py verify                  # 重跑并与基线比对
    python tools/regression.py verify --only env_dims  # 只比对部分探针

设计约定
--------
* 全部探针固定种子、不依赖时间。训练探针跑 8 回合，覆盖预热及实际更新，
  目的是验证「训练 → 评估 → 检查点 → 指标」整条链路，而不是学习效果。
* 只写 `.regression_scratch/`，不触碰 demo_* 与外部结果树。
* verify 遇到差异或缺失探针会返回非零。--historical 可对照旧版数据。
"""
from __future__ import annotations

# 钉死并行度：BLAS/torch 线程数会改变浮点累加顺序，导致探针数值抖动。
import os as _os
import torch as _torch

_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_torch.set_num_threads(1)
_torch.use_deterministic_algorithms(True, warn_only=True)


import argparse
import inspect
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

SCRATCH = ROOT / ".regression_scratch"
GOLDEN = ROOT / "tests" / "golden" / "dispatch_v2.json"

# 时间与路径类字段每次运行都会变，不参与比对
# （在线决策耗时是 perf_counter 实测值，天然有抖动）
_EXCLUDE_KEYS = {"time", "DecisionTime_ms", "decision_time_ms", "TrainingTime_s"}


def _keep(key: str) -> bool:
    return key not in _EXCLUDE_KEYS and not key.endswith("Path")


def _len_or_zero(x) -> int:
    """numpy 数组不能直接用 or 判空，这里显式处理。"""
    return 0 if x is None else int(len(x))


def _clean(metrics: dict) -> dict:
    """只保留可比对的标量字段。"""
    out: dict = {}
    for k, v in sorted(metrics.items()):
        if not _keep(k):
            continue
        if isinstance(v, (bool, np.bool_)):
            out[k] = bool(v)
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            f = float(v)
            out[k] = None if (math.isnan(f) or math.isinf(f)) else round(f, 6)
        elif k == "checkpoint" and v:
            # 路径依赖检出位置，仍然校验算法、种子和文件名。
            out[k] = Path(v).name
        elif isinstance(v, str):
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# 探针
# ---------------------------------------------------------------------------
def probe_env_dims() -> dict:
    """所提方法与基线的动作/状态维度。"""
    from parkies.framework.setup import make_env

    out = {}
    for ly in (True, False):
        cfg, env = make_env(2024, lyapunov_enabled=ly, ly_safety_layer=True, overrides={})
        obs = env.reset()
        out["lyapunov" if ly else "baseline"] = {
            "action_dim": int(cfg.action_dim),
            "state_dim": int(cfg.state_dim),
            "obs_len": int(len(obs)),
            "n_ev_types": int(len(cfg.ev_types)),
            "horizon": int(cfg.horizon),
            "aggregate_resource_action": bool(cfg.aggregate_resource_action),
            "baseline_basic_state": bool(cfg.baseline_basic_state),
            "gsaom_active": bool(env._gsaom_is_active()),
        }
    return out


def probe_policy_rollout() -> dict:
    """三种非学习基线策略的完整指标。"""
    from parkies.framework.evaluate import evaluate_baseline_policy

    out = {}
    for name in ("rule", "mpc", "purelyap"):
        m, _ = evaluate_baseline_policy(name, 2024, SCRATCH, cfg_overrides={}, include_trace=False)
        out[name] = _clean(m)
    return out


#: 分支覆盖矩阵：(名称, lyapunov_enabled, overrides)
#: 目标是让 phases / 协调器 / 安全层 / 资源层的各条可选分支都被走到，
#: 否则重构这些模块时只能验证默认路径。
BRANCH_MATRIX = (
    ("default", True, {}),
    ("baseline_profile", False, {}),
    ("ev_off", True, {"ev_enabled": False}),
    ("ev_stochastic", True, {"ev_stochastic": True}),
    ("no_esoc_state", True, {"hvac_esoc_in_state": False}),
    ("small_plant", True, {"n_buildings": 6, "n_clusters": 2}),
    ("high_renewable", True, {"scenario_name": "high_renewable"}),
    ("low_renewable", True, {"scenario_name": "low_renewable"}),
    ("high_carbon", True, {"scenario_name": "high_carbon"}),
    ("carbon_path_strict", True, {"gsaom_carbon_path_strict": True}),
    ("v2g_opportunity_floor", True, {"ev_v2g_opportunity_floor_enabled": True}),
    ("v2g_trade_reserve", True, {"ev_v2g_trade_reserve_enabled": True}),
    ("v2g_recovery_debt", True, {"ev_v2g_recovery_debt_enabled": True}),
    ("no_coord", True, {"marginal_ges_coord_enabled": False,
                        "unified_ges_coord_enabled": False}),
    ("no_bes_recover", True, {"bes_recoverability_lite": False}),
    ("comfort_pref_random", True, {"hvac_pref_sigma": 0.5}),
    ("stress_load_up", True, {"exp_load_up": True, "exp_stress_level": 0.2}),
    ("stress_hot_day", True, {"exp_hot_day": True, "exp_stress_level": 0.5}),
    ("stress_source_down", True, {"exp_source_down": True, "exp_stress_level": 0.3}),
    ("stress_carbon_up", True, {"exp_carbon_up": True, "exp_stress_level": 0.3}),
    ("stress_price_noise", True, {"exp_price_noise": True, "exp_stress_level": 0.2}),
    ("flat_price", True, {"exp_flat_price": True}),
    ("fixed_carbon_factor", True, {"exp_fixed_carbon_factor": True}),
    ("hvac_rigid", True, {"exp_hvac_flexible": False}),
    ("bes_rigid", True, {"exp_bes_flexible": False}),
    ("ev_rigid", True, {"exp_ev_flexible": False}),
    ("v2g_off", True, {"exp_v2g_enabled": False}),
)

#: 分支矩阵里逐项记录的关键指标（DecisionTime_ms 等耗时列不记）
_MATRIX_KEYS = (
    "NetCost", "CO2", "CarbonExcess", "ComfortViolation", "BES_FinalSOCDev",
    "EV_TerminalGap", "PeakGrid", "RenewableUtil", "CurtailmentRate",
    "QueueBacklog", "OverallFeasible", "EV_V2G_Discharge", "BES_Throughput",
)


def _digest(m: dict) -> str:
    """全量指标的稳定摘要：任何数值或字符串变化都会改变它。

    耗时与路径类字段（decision_time_ms 等）每次运行都不同，必须排除，
    否则摘要会无意义地每次都变。
    """
    import hashlib

    items = []
    for k in sorted(m):
        if not _keep(k):
            continue
        v = m[k]
        if isinstance(v, (bool, np.bool_)):
            items.append(f"{k}={int(v)}")
        elif isinstance(v, (int, float, np.integer, np.floating)):
            items.append(f"{k}={float(v):.6g}")
        elif k == "checkpoint" and v:
            # 路径依赖检出位置，仍然校验算法、种子和文件名。
            out[k] = Path(v).name
        elif isinstance(v, str):
            items.append(f"{k}={v}")
    return hashlib.sha1("|".join(items).encode("utf-8")).hexdigest()[:16]


def probe_branch_matrix() -> dict:
    """在多组配置下跑规则策略，覆盖各条可选分支。

    每组记录关键指标 + 全量指标摘要。摘要变化说明该配置下行为被改动，
    可据此定位到具体分支。
    """
    from parkies.framework.evaluate import compute_metrics, rollout_policy
    from parkies.framework.policies import rule_policy
    from parkies.framework.setup import make_env

    out = {}
    for name, ly, overrides in BRANCH_MATRIX:
        cfg, env = make_env(2024, lyapunov_enabled=ly, ly_safety_layer=True,
                            overrides=dict(overrides))
        traj = rollout_policy(env, rule_policy)
        m = compute_metrics(traj, cfg, env)
        entry = {
            "n_steps": len(traj),
            "reward_sum": round(sum(float(r.get("reward", 0.0)) for r in traj), 6),
            "digest": _digest(m),
        }
        for k in _MATRIX_KEYS:
            v = m.get(k)
            entry[k] = round(float(v), 6) if isinstance(v, (int, float, np.integer, np.floating)) else v
        out[name] = entry
    return out


def probe_train_tiny() -> dict:
    """四种学习算法的极短训练，覆盖训练/评估/检查点/指标全链路。

    回合数取 8：horizon=24 × 8 = 192 条转移 > batch_size=128，保证 agent.update()
    真的被调用（3 回合只有 72 条，update() 全程返回 None，探针会退化成只测管道）。
    """
    from parkies.framework.train import train_agent_final

    out = {}
    for method in ("lyddpg", "ddpg", "td3", "sac"):
        _, _, metrics, _, _ = train_agent_final(
            method, 2024, 8, SCRATCH / method,
            eval_every=8, cfg_overrides={}, save_best=True, label=method,
        )
        out[method] = _clean(metrics)
    return out


def probe_agent_iface() -> dict:
    """记录各算法当前的 act/update 签名与动作形状，用于观察接口统一过程。"""
    from parkies.agents.registry import available, build_agent
    from parkies.framework.setup import make_env

    out = {}
    for algo in available():
        cfg, env = make_env(2024, lyapunov_enabled=(algo == "lyddpg"),
                            ly_safety_layer=True, overrides={})
        s = env.reset()
        agent = build_agent(algo, cfg, len(s), device="cpu")
        a = np.asarray(agent.act(s, explore=False))
        out[algo] = {
            "act_signature": str(inspect.signature(agent.act)),
            "update_signature": str(inspect.signature(agent.update)),
            "action_shape": list(a.shape),
            "action_dtype": str(a.dtype),
            "has_soft_update": hasattr(agent, "soft_update"),
            "has_underscore_soft_update": hasattr(agent, "_soft_update"),
            "noise_scales_len": _len_or_zero(getattr(agent, "noise_scales", None)),
        }
    return out


def probe_cases() -> dict:
    """实验清单（清理死实验变体时这里会变）。"""
    import experiments

    return {"case_ids": sorted(experiments.CASES)}


PROBES = {
    "env_dims": probe_env_dims,
    "policy_rollout": probe_policy_rollout,
    "branch_matrix": probe_branch_matrix,
    "agent_iface": probe_agent_iface,
    "cases": probe_cases,
    "train_tiny": probe_train_tiny,
}


# ---------------------------------------------------------------------------
# 比对
# ---------------------------------------------------------------------------
def _diff(path: str, expected, actual, tol: float = 1e-6) -> list[str]:
    diffs: list[str] = []
    if isinstance(expected, dict) and isinstance(actual, dict):
        for k in sorted(set(expected) | set(actual)):
            if k not in expected:
                diffs.append(f"{path}.{k}: 新增 = {actual[k]!r}")
            elif k not in actual:
                diffs.append(f"{path}.{k}: 缺失（原值 {expected[k]!r}）")
            else:
                diffs.extend(_diff(f"{path}.{k}", expected[k], actual[k], tol))
    elif (isinstance(expected, (int, float)) and isinstance(actual, (int, float))
          and not isinstance(expected, bool) and not isinstance(actual, bool)):
        if abs(float(expected) - float(actual)) > tol:
            diffs.append(f"{path}: {expected} -> {actual}")
    elif expected != actual:
        diffs.append(f"{path}: {expected!r} -> {actual!r}")
    return diffs


def _run(names: list[str]) -> dict:
    result = {}
    for name in names:
        print(f"[regression] 运行探针 {name} ...", flush=True)
        result[name] = PROBES[name]()
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="重构回归基线工具")
    ap.add_argument("mode", choices=["capture", "verify"])
    ap.add_argument("--only", default="", help="逗号分隔的探针名；留空表示全部")
    ap.add_argument("--historical", action="store_true", help="仅用于对照重构前的 baseline.json")
    args = ap.parse_args()
    if args.historical and args.mode == "capture":
        ap.error("历史基线只读")
    target = GOLDEN.with_name("baseline.json") if args.historical else GOLDEN

    names = [n for n in args.only.split(",") if n] or list(PROBES)
    unknown = [n for n in names if n not in PROBES]
    if unknown:
        print(f"未知探针: {unknown}；可用: {list(PROBES)}")
        return 2

    current = _run(names)

    if args.mode == "capture":
        target.parent.mkdir(parents=True, exist_ok=True)
        existing = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
        existing.update(current)
        target.write_text(json.dumps(existing, ensure_ascii=False, indent=2, sort_keys=True),
                          encoding="utf-8")
        print(f"[regression] 已写入 {target.relative_to(ROOT)}（探针: {names}）")
        return 0

    if not target.exists():
        print(f"[regression] 缺少基线 {target.relative_to(ROOT)}，请先运行 capture")
        return 2
    golden = json.loads(target.read_text(encoding="utf-8"))

    total = 0
    for name in names:
        if name not in golden:
            print(f"[{name}] 基线中不存在")
            total += 1
            continue
        diffs = _diff(name, golden[name], current[name])
        if not diffs:
            print(f"[{name}] 一致")
        else:
            print(f"[{name}] {len(diffs)} 处差异:")
            for d in diffs[:60]:
                print(f"    {d}")
            if len(diffs) > 60:
                print(f"    ... 另有 {len(diffs) - 60} 处")
        total += len(diffs)
    print(f"[regression] 合计差异 {total} 处")
    return int(total != 0)


if __name__ == "__main__":
    raise SystemExit(main())
