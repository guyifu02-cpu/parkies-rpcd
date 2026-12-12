# -*- coding: utf-8 -*-
"""E 系列绘图的数据与共享工具模块（不再独立出图）。

历史上本文件是 V32 全量重绘的实现，自带 fig01-fig09 与 main 入口。
V34.1 终版（make_e_series_final_v34_1.py）覆盖了其中 fig01-fig06，
本文件现降级为三类角色：
  * 各实验表的读取与解析（e1..e9、parse_e9_config 等）；
  * E34 与 A 系列共用的绘图工具（配色、阈值口径、边界面板、标签映射）；
  * 仍在使用的三张图（make_fig06b/07/08/09，由 E34.main() 回调）。

出图入口统一是 plotting/code/figures.py。
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import sys
# 仓库根目录：可行判定阈值以 parkies.metrics.schema.FeasibilityThresholds 为唯一真源；
# pfig 包（plotting.code.pfig）也在其下
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from plotting.code.pfig import paths  # noqa: E402
from plotting.code.pfig import io as pfig_io  # noqa: E402

try:
    from parkies.metrics.schema import FeasibilityThresholds
except Exception:  # 绘图层脱离仓库独立运行时的兜底（数值与真源保持一致）
    class FeasibilityThresholds:
        comfort_violation = 1e-9
        bes_final_soc_dev = 80.0
        ev_terminal_gap = 1e-9
        carbon_excess = 0.0

ZIP_PATH = paths.DATA_ROOT
if not ZIP_PATH.exists():
    raise FileNotFoundError(
        f"找不到第四章数据目录: {ZIP_PATH}\n"
        f"请把 A01.zip...A06B.zip 和  放到该目录，"
        f"或设置环境变量 CHAPTER4_DATA_ROOT")
# BASE 独立运行时的出图目录（E34 装配时由共享输出上下文切到 E 出图目录）
OUT_ROOT = paths.BASE_OUT
PNG_DIR = OUT_ROOT / 'png'
PDF_DIR = OUT_ROOT / 'pdf'
SVG_DIR = OUT_ROOT / 'svg'
for d in [OUT_ROOT, PNG_DIR, PDF_DIR, SVG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

METHOD_ORDER = ['RPCD-LyDDPG', 'DDPG', 'TD3', 'SAC', 'PureLyap', 'Simple-MPC', 'Rule']
COLORS = {'RPCD-LyDDPG':'#1f77b4','DDPG':'#d62728','TD3':'#2ca02c','SAC':'#9467bd','PureLyap':'#ff7f0e','Simple-MPC':'#8c564b','Rule':'#7f7f7f'}
CONSTRAINT_COLORS = {'Comfort':'#4e79a7','BES':'#f28e2b','EV':'#e15759','Carbon':'#76b7b2'}

# E7/E8/E10 style colors
C = {
    'pv': '#EDC948', 'wt': '#59A14F', 'grid': '#4E79A7', 'bes': '#76B7B2', 'ev': '#E15759',
    'load': '#BAB0AC', 'hvac': '#9C755F', 'curtail': '#FF9DA7', 'queue_hvac':'#4E79A7',
    'queue_bes':'#76B7B2','queue_ev':'#E15759','queue_carbon':'#B07AA1','carbon':'#B07AA1'
}

# E6 palette
BLUE2 = '#A0CBE8'; ORANGE = '#F28E2B'; RED2 = '#D62728'; PURPLE = '#B07AA1'; DARK = '#303030'
MECH_COLORS = {
    'M0_ActorOnly': '#BAB0AC', 'M1_AddQueues': '#4E79A7', 'M2_AddMarginalCoordinator': '#59A14F', 'M3_Full_QueueCoordSafety': '#D62728'
}

def save_all(fig, stem, note=''):
    """图件四格式导出：唯一实现见 pfig.io（按共享输出上下文记账）。

    出图目录与清单来自 pfig.io 的共享输出上下文：BASE 单独运行时指向
    _raw_base，E34 装配时切到 E 出图目录。旧实现是在运行时改写
    base.OUT_ROOT / base.manifest / base.save_all，这里换成显式的共享单例。
    """
    pfig_io.save_to_context(fig, stem, note=note)

# 网格样式统一走 pfig.io（E34 自 V34.1 起在运行时也是这一口径）
style_grid = pfig_io.style_grid
style_axis = pfig_io.style_axis

def method_key(m):
    return METHOD_ORDER.index(m) if m in METHOD_ORDER else 999


def read_csv_from_zip(inner_path):
    """读一张 CSV：实现见 pfig.io.read_csv_from_root（目录 / zip 都支持）。"""
    return pfig_io.read_csv_from_root(ZIP_PATH, inner_path)

def read_many_csv_from_zip(prefix, suffix='.csv'):
    """批量读 CSV：实现见 pfig.io.read_many_csv_from_root。"""
    return pfig_io.read_many_csv_from_root(ZIP_PATH, prefix, suffix)

# 分组聚合：唯一实现见 pfig.io（E34 与 BASE 原实现逐字相同，收敛为一份）
aggregate_mean_std = pfig_io.aggregate_mean_std

def add_composite_violation_index(df):
    out = df.copy()
    comfort = pd.to_numeric(out.get('ComfortViolation', 0), errors='coerce').fillna(0)
    bes = pd.to_numeric(out.get('BES_FinalSOCDev', 0), errors='coerce').fillna(0)
    ev = pd.to_numeric(out.get('EV_TerminalGap', 0), errors='coerce').fillna(0)
    carbon = pd.to_numeric(out.get('CarbonExcess', 0), errors='coerce').fillna(0)
    # BES 超额量按指标层同一容差扣除（FeasibilityThresholds.bes_final_soc_dev）
    bes_tol = FeasibilityThresholds().bes_final_soc_dev
    out['CompositeViolationIndex'] = comfort / 50.0 + np.maximum(bes - bes_tol, 0.0) / 100.0 + ev / 1000.0 + np.maximum(carbon, 0.0) / 1000.0
    return out

def _constraint_fail_count(fail, ok_col, raw_col, tol, tol_col=None):
    """单类约束失效计数（与指标层 feasibility_flags 同一口径）。

    优先使用指标层已算好的逐约束成功标志（ComfortSuccess/BESSuccess/...）；
    缺失该列时才回退到“原始数值 > 可行阈值”，阈值由
    parkies.metrics.schema.FeasibilityThresholds 提供（BES 为 80 kWh 而非 0）。
    若数据里带场景级容差列（BESRecoveryTolerance），按指标层规则该值优先。
    """
    if ok_col in fail.columns:
        s = pd.to_numeric(fail[ok_col], errors='coerce').fillna(0.0)
        return int((s < 0.5).sum())
    v = pd.to_numeric(fail[raw_col], errors='coerce').fillna(0.0)
    if tol_col and tol_col in fail.columns:
        t = pd.to_numeric(fail[tol_col], errors='coerce').fillna(0.0)
        t = t.where(t > 0.0, tol)
        return int((v > t).sum())
    return int((v > tol).sum())


def short_e3(cfg):
    mapping={'G0_NormalDay':'G0','G1_SunnyHighRES':'G1','G2_CloudyLowPV':'G2','G3_WindyDay':'G3','G4_HotHVACDay':'G4','G6_EVLowPenetration':'G6','G7_EVHighPenetration':'G7','G8_EVHighTargetSOC':'G8','G9_EVPrivateDominant':'G9','G10_EVTaxiLogistics':'G10','G11_EVPublicService':'G11','G12_EVLowV2GWillingness':'G12'}
    return mapping.get(cfg,cfg)

def e4_category(cfg):
    if cfg == 'Nominal': return 'Nominal'
    if cfg.startswith('RESForecastNoise_'): return 'RES noise'
    if cfg.startswith('LoadForecastNoise_'): return 'Load noise'
    if cfg.startswith('Price'): return 'Price'
    if cfg.startswith('SourceDown_'): return 'Source down'
    if cfg.startswith('ThermalLoadUp_'): return 'Thermal load'
    if cfg.startswith('CarbonFactorUp_'): return 'Carbon factor'
    if cfg.startswith('EVMobilityStress_'): return 'EV mobility'
    return 'Other'

def choose_time(df):
    for c in ['hour', 't', 'time', 'step']:
        if c in df.columns:
            return pd.to_numeric(df[c], errors='coerce').ffill()
    return pd.Series(np.arange(len(df)))

def safe_col(df, candidates, default=0.0):
    for c in candidates:
        if c in df.columns:
            return pd.to_numeric(df[c], errors='coerce').fillna(default)
    return pd.Series(default, index=df.index, dtype=float)

# ---- Load tables ----
e1 = read_csv_from_zip('E01_E1_main_compare/tables/E1_by_seed.csv')
e2_raw = read_many_csv_from_zip('E02_E2_training_curves/raw/train_episode_logs/')
e2_constraint = read_csv_from_zip('E02_E2_training_curves/tables/E2_constraint_cost_log.csv')
keep_cols = [c for c in ['method','seed','episode','CumulativeConstraintCost_Total','ConstraintCost_Total'] if c in e2_constraint.columns]
e2_orig = e2_raw.merge(e2_constraint[keep_cols], on=['method','seed','episode'], how='left')
e3 = read_csv_from_zip('E03_E3_generalization/tables/E3_by_seed.csv')
e4 = read_csv_from_zip('E04_E4_robustness/tables/E4_by_seed.csv')
e5 = read_csv_from_zip('E05_E5_pressure_boundary/tables/E5_by_seed.csv')
e6r = read_csv_from_zip('E06_E6_resource_ablation/tables/E6_resource_by_seed.csv')
e6m = read_csv_from_zip('E06_E6_resource_ablation/tables/E6B_mechanism_by_seed.csv')
e7 = read_csv_from_zip('E07_E7_queue_action_trace/tables/E7_trace_timeseries_绘图版.csv')
e8 = read_csv_from_zip('E08_E8_runtime/tables/E8_by_seed.csv')
e9 = read_csv_from_zip('E09_E9_lyapunov_sensitivity/tables/E9_by_seed.csv')

# --- Fig05 ---
def e5_select_groups(e5):
    out=[]
    sub=e5[e5['config'].str.startswith('CarbonQuota_')].copy(); sub['group']='Carbon quota'; sub['level']=sub['config'].str.extract(r'CarbonQuota_(\d+)').astype(float); out.append(sub)
    sub=e5[e5['config'].str.startswith('EVTargetPlus_')].copy(); sub['group']='EV target'; sub['level']=sub['config'].str.extract(r'EVTargetPlus_(\d+)pct').astype(float); out.append(sub)
    sub=e5[e5['config'].str.startswith('BESRefUp_')].copy(); sub['group']='BES recovery'; sub['level']=sub['config'].str.extract(r'BESRefUp_(\d+)').astype(float); out.append(sub)
    sub=e5[e5['config'].str.startswith('ComfortBandNarrow_')].copy(); sub['group']='Comfort band'; sub['level']=sub['config'].str.extract(r'ComfortBandNarrow_([0-9.]+)C').astype(float); out.append(sub)
    return pd.concat(out, ignore_index=True)

def compute_e5_summary(e5):
    """E5 压力边界汇总。

    失效构成不再在绘图层用 ``>0`` / ``>80`` 重算阈值，而是走统一的 _constraint_fail_count：
    优先读指标层 BESSuccess 等成功标志，缺失时回退到
    FeasibilityThresholds 的容差。
    """
    th = FeasibilityThresholds()
    df=e5_select_groups(e5)
    order=['Carbon quota','EV target','BES recovery','Comfort band']
    rows=[]; fail_comp=[]
    for g in order:
        sub=df[df['group']==g].sort_values('level'); total=len(sub); feasible=int((sub['OverallFeasible']>0.5).sum()); fail=total-feasible; score=feasible/total if total else np.nan
        rows.append({'group':g,'feasible':feasible,'failed':fail,'total':total,'score':score})
        fsub=sub[sub['OverallFeasible']<0.5]
        fail_comp.append({'group':g,
                          'Comfort':_constraint_fail_count(fsub,'ComfortSuccess','ComfortViolation',th.comfort_violation),
                          'BES':_constraint_fail_count(fsub,'BESSuccess','BES_FinalSOCDev',th.bes_final_soc_dev,'BESRecoveryTolerance'),
                          'EV':_constraint_fail_count(fsub,'EVSuccess','EV_TerminalGap',th.ev_terminal_gap),
                          'Carbon':_constraint_fail_count(fsub,'CarbonSuccess','CarbonExcess',th.carbon_excess)})
    return pd.DataFrame(rows), pd.DataFrame(fail_comp), df

def boundary_panel(ax, df, group, xlab, ycol, title, ylab, threshold=0.0, xformatter=None, note=None):
    sub = df[df['group']==group].sort_values('level').copy(); x = sub['level'].values; y = sub[ycol].values; feasible_mask = sub['OverallFeasible'].values > 0.5
    ax.plot(x, y, color='#6b6b6b', linewidth=1.4, zorder=1)
    ax.scatter(x[feasible_mask], y[feasible_mask], color='#1a9850', s=42, zorder=3, label='Feasible')
    ax.scatter(x[~feasible_mask], y[~feasible_mask], color='#d73027', s=42, zorder=3, label='Infeasible')
    ax.axhline(threshold, color='black', linestyle='--', linewidth=0.8)
    ax.set_title(title, pad=4); ax.set_xlabel(xlab); ax.set_ylabel(ylab); style_grid(ax)
    if xformatter == 'int': ax.set_xticks(x); ax.set_xticklabels([str(int(v)) for v in x])
    elif xformatter == 'one_decimal': ax.set_xticks(x); ax.set_xticklabels([f'{v:.1f}' for v in x])
    if note: ax.text(0.03, 0.93, note, transform=ax.transAxes, ha='left', va='top', fontsize=8)
    if len(y) > 1:
        yspan = float(y.max() - y.min())
        ax.set_ylim(float(y.min()) - 0.15*yspan, float(y.max()) + 0.28*yspan)
    if len(x) > 1:
        xspan = float(x.max() - x.min())
        ax.set_xlim(float(x.min()) - 0.08*xspan, float(x.max()) + 0.08*xspan)

def human_mech_label_full(x):
    return {'M0_ActorOnly':'M1 仅Actor','M1_AddQueues':'M2 +队列','M2_AddMarginalCoordinator':'M3 +协调器','M3_Full_QueueCoordSafety':'M4 完整'}.get(x, x)

def make_fig06b():
    order = ['M0_ActorOnly','M1_AddQueues','M2_AddMarginalCoordinator','M3_Full_QueueCoordSafety']
    df = e6m.copy().set_index('config').loc[order].reset_index(); labels_full = [human_mech_label_full(x) for x in df['config']]
    fig, axes = plt.subplots(1,2, figsize=(14/2.54,6/2.54), constrained_layout=True)
    ax1=axes[0]; vals = df['PaperScore'].to_numpy(float); x = np.arange(len(vals))
    ax1.bar(x, vals, color=[MECH_COLORS[c] for c in df['config']], edgecolor='white', width=0.6)
    for i, v in enumerate(vals):
        ax1.text(i, v + vals.max()*0.01, f'{v:.0f}', ha='center', va='bottom', fontsize=7)
    ax1.set_xticks(x); ax1.set_xticklabels(['M0', 'M1', 'M2', 'M3'], rotation=0, ha='center'); ax1.set_ylabel('综合评分（越低越好）'); ax1.set_title('（a）协调模块消融对比'); style_axis(ax1, 'y'); ax1.set_ylim(0, vals.max()*1.18)
    ax2=axes[1]; metric_names = ['ComfortViolation','BES_FinalSOCDev','EV_TerminalGap','CarbonExcess']; pretty = ['舒适\n越限','BES 终端\nSOC 偏差','EV 终端\n缺口','碳\n超额']; mat = df[metric_names].to_numpy(float); norm = TwoSlopeNorm(vmin=np.nanmin(mat), vcenter=0.0, vmax=np.nanmax(mat)); cmap = LinearSegmentedColormap.from_list('repair', ['#7FB77E','#F6F7FB','#D99A9A']); im = ax2.imshow(mat, cmap=cmap, norm=norm, aspect='auto')
    ax2.set_xticks(np.arange(len(pretty))); ax2.set_xticklabels(pretty); ax2.set_yticks(np.arange(len(labels_full))); ax2.set_yticklabels(['M0', 'M1', 'M2', 'M3']); ax2.set_title('（b）约束残差修复矩阵')
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i,j]
            max_abs = max(abs(np.nanmin(mat)), abs(np.nanmax(mat)), 1e-9)
            ax2.text(j, i, f'{v:.2f}' if abs(v)<100 else f'{v:.0f}', ha='center', va='center', fontsize=7.2,
                     color='white' if abs(v) > 0.55*max_abs else DARK)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03); cbar.set_label('违约 / 超额值')
    save_all(fig, 'fig06b_ab_mechanism_ablation_redrawn', 'E6B mechanism ablation (a,b)')

# --- Fig07 ---
def make_fig07():
    df = e7.copy();
    if 'method' in df.columns and (df['method'].astype(str) == 'RPCD-LyDDPG').any(): df = df[df['method'].astype(str) == 'RPCD-LyDDPG'].copy()
    if 'scenario_name' in df.columns and df['scenario_name'].nunique() > 1: df = df[df['scenario_name'] == df['scenario_name'].iloc[0]].copy()
    df = df.sort_values(by=['t']); t = choose_time(df).to_numpy(dtype=float)
    pv = safe_col(df, ['pv', '光伏']).to_numpy(); wt = safe_col(df, ['wt', '风电']).to_numpy(); grid = safe_col(df, ['grid_buy', 'grid_power', 'grid', 'GridImport']).clip(lower=0).to_numpy(); bes_dis = safe_col(df, ['bes_dis', 'bes_discharge', 'BESdis']).to_numpy(); ev_dis = safe_col(df, ['ev_dis', 'ev_discharge_total', 'EVdis']).to_numpy(); base_load = safe_col(df, ['base_load', 'BaseLoad']).to_numpy(); hvac = safe_col(df, ['hvac_total', 'hvac_power', 'HVAC']).to_numpy(); bes_ch = safe_col(df, ['bes_ch', 'bes_charge', 'BESch']).to_numpy(); ev_ch = safe_col(df, ['ev_ch', 'ev_charge_total', 'EVch']).to_numpy(); curtail = safe_col(df, ['ren_curtail', 'curtailment', '弃电']).to_numpy()
    fig, axes = plt.subplots(1,2, figsize=(14/2.54, 6/2.54), constrained_layout=True, gridspec_kw={'wspace': 0.10})
    ax=axes[0]; bottom_pos = np.zeros(len(df))
    for y, lab, color, alpha in [(pv, '光伏', C['pv'], 0.95),(wt, '风电', C['wt'], 0.95),(grid, '电网购电', C['grid'], 0.92),(bes_dis, 'BES 放电', C['bes'], 0.95),(ev_dis, 'EV 反送电', C['ev'], 0.95)]:
        if np.nansum(np.abs(y)) > 1e-9:
            ax.bar(t, y, bottom=bottom_pos, width=0.72, label=lab, color=color, alpha=alpha, edgecolor='white', linewidth=0.28); bottom_pos += y
    bottom_neg = np.zeros(len(df))
    for y, lab, color, alpha in [(-base_load, '基础负荷', C['load'], 0.30),(-hvac, 'HVAC 负荷', C['hvac'], 0.92),(-bes_ch, 'BES 充电', C['bes'], 0.55),(-ev_ch, 'EV 充电', C['ev'], 0.55),(-curtail, '弃电', C['curtail'], 0.35)]:
        if np.nansum(np.abs(y)) > 1e-9:
            ax.bar(t, y, bottom=bottom_neg, width=0.72, label=lab, color=color, alpha=alpha, edgecolor='white', linewidth=0.28); bottom_neg += y
    ax.axhline(0, color='0.25', linewidth=0.8); ax.set_ylabel('功率平衡（千瓦）'); ax.set_xlabel('时刻'); ax.set_title('（a）源—荷—储功率平衡', pad=4); style_grid(ax, 'y')
    _pos = float(np.nanmax(bottom_pos)) if len(bottom_pos) else 0.0
    _neg = float(np.nanmin(bottom_neg)) if len(bottom_neg) else 0.0
    ax.set_ylim(_neg*1.12 if _neg < 0 else _neg, _pos*1.12 if _pos > 0 else _pos)
    ax=axes[1]; cum = safe_col(df, ['cum_emission', 'co2_cumulative', 'CO2Cum']); quota = safe_col(df, ['cum_carbon_quota', 'carbon_quota_cumulative', 'CarbonQuotaCum'])
    cum = cum / 1000.0; quota = quota / 1000.0   # kg -> 吨
    margin = quota - cum   # 剩余碳预算：正=有余量，负=超额
    ax.plot(t, quota, color='#1A9850', linewidth=1.6, linestyle='--', label='累计配额'); ax.plot(t, cum, color='#B00020', linewidth=0.8, label='累计二氧化碳')
    axr = ax.twinx(); bar_colors = np.where(margin.to_numpy(dtype=float) >= 0, '#1A9850', '#D73027'); axr.bar(t, margin, width=0.45, color=bar_colors, alpha=0.10, edgecolor='none'); axr.axhline(0, color='0.55', linewidth=0.7, linestyle=':'); axr.set_ylabel('剩余碳预算（吨）')
    ax.set_xlabel('时刻'); ax.set_ylabel('累计碳排放 / 碳配额（吨）'); ax.set_title('（b）碳预算轨迹与剩余裕度', pad=4); style_grid(ax, 'y'); ax.set_ylim(min(float(cum.min()), float(quota.min()))*0.98, max(float(cum.max()), float(quota.max()))*1.10)
    save_all(fig, 'fig07ad_typical_day_dispatch_and_carbon_redrawn', 'E7 (a,d)')

# --- Fig08 ---
def make_fig08():
    df = e8.copy()
    if 'method' not in df.columns: df['method'] = df.get('config', 'method')
    if 'DecisionTime_ms' not in df.columns:
        for c in ['runtime_ms', 'decision_time_ms', 'time_ms']:
            if c in df.columns: df['DecisionTime_ms'] = df[c]; break
    df['DecisionTime_ms'] = pd.to_numeric(df['DecisionTime_ms'], errors='coerce'); df = df.dropna(subset=['DecisionTime_ms']).copy()
    df = df.groupby('method', as_index=False).agg(DecisionTime_ms=('DecisionTime_ms','mean'))
    order = ['Rule', 'Simple-MPC', 'DDPG', 'TD3', 'RPCD-LyDDPG', 'SAC', 'PureLyap']
    rank = {m:i for i,m in enumerate(order)}; df['_rank'] = df['method'].map(rank).fillna(999); df = df.sort_values(['_rank']).drop(columns=['_rank'])
    color_map = {'RPCD-LyDDPG': '#D62728','DDPG': '#1F77B4','TD3': '#59A14F','SAC': '#9467BD','PureLyap': '#F28E2B','Simple-MPC': '#9C755F','Rule': '#BAB0AC'}
    fig, ax = plt.subplots(figsize=(10/2.54, 6/2.54), constrained_layout=True)
    x = np.arange(len(df)); vals = df['DecisionTime_ms'].to_numpy(dtype=float)
    ax.bar(x, vals, width=0.58, color=[color_map.get(str(m), '#4E79A7') for m in df['method']], edgecolor='white', linewidth=0.6)
    ax.set_yscale('log'); ax.set_xticks(x); _short = {'RPCD-LyDDPG': 'RPCD', 'Simple-MPC': 'MPC'}
    ax.set_xticklabels([_short.get(str(m), str(m)) for m in df['method']], fontsize=6)
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_ylabel('单步决策时间（毫秒）')
    ax.set_ylim(max(0.01, vals.min()*0.5), vals.max()*2.2)
    for xx, val in zip(x, vals):
        ax.text(xx, val*1.12, f'{val:.2f}', ha='center', va='bottom', fontsize=7.2)
    ax.set_title('')
    save_all(fig, 'fig08_online_runtime_efficiency_redrawn', 'E8 vertical log bar')

# --- Fig09 ---
def parse_e9_config(s):
    m = re.match(r'E9_(Q|V)_([A-Za-z]+)_(\d+)p(\d+)x', s)
    if not m:
        return None
    cat = m.group(1); target = m.group(2); mult = float(f"{m.group(3)}.{m.group(4)}")
    return cat, target, mult

def make_fig09():
    df = e9.copy(); rec=[]
    for _, r in df.iterrows():
        parsed = parse_e9_config(str(r['config']))
        if parsed is None: continue
        cat, target, mult = parsed
        rec.append({'cat':cat, 'target':target, 'mult':mult, 'PaperScore':r['PaperScore'], 'NetCost':r['NetCost'], 'CO2':r['CO2'], 'OverallFeasible':r['OverallFeasible'], 'QueueBacklog':r['QueueBacklog']})
    d = pd.DataFrame(rec)
    # Normalize PaperScore delta by baseline multiplier 1.0 within each target block.
    mats=[]; labels=[]
    order_targets = [('Q','comfort'),('Q','bes'),('Q','ev'),('Q','carbon'),('V','comfort'),('V','medium'),('V','slow')]
    mult_levels = sorted(d['mult'].unique())
    for cat,target in order_targets:
        sub = d[(d['cat']==cat)&(d['target']==target)].copy()
        if sub.empty: continue
        base = float(sub.loc[np.isclose(sub['mult'], 1.0), 'PaperScore'].iloc[0]) if (np.isclose(sub['mult'],1.0)).any() else sub['PaperScore'].median()
        vals=[]
        for mlt in mult_levels:
            row = sub[np.isclose(sub['mult'], mlt)]
            vals.append(float(row['PaperScore'].iloc[0] - base) if not row.empty else np.nan)
        mats.append(vals); labels.append(f'{cat}-{target}')
    mat = np.array(mats, dtype=float)
    v = np.nanmax(np.abs(mat))
    cmap = LinearSegmentedColormap.from_list('sens', ['#3B82F6','#F9FAFB','#EF4444'])
    fig, ax = plt.subplots(figsize=(9.6, 5.6), constrained_layout=True)
    im = ax.imshow(mat, cmap=cmap, aspect='auto', vmin=-v, vmax=v)
    ax.set_xticks(np.arange(len(mult_levels))); ax.set_xticklabels([f'{m:.2f}×' for m in mult_levels]); ax.set_yticks(np.arange(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel('Sensitivity multiplier'); ax.set_title('Lyapunov parameter robustness and performance sensitivity')
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i,j]):
                ax.text(j, i, f'{mat[i,j]:+.0f}', ha='center', va='center', fontsize=8.0, color='#303030')
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); cbar.set_label('Δ PaperScore vs. 1.0× baseline')
    save_all(fig, 'fig09_lyapunov_parameter_sensitivity_heatmap_redrawn', 'E9 heatmap')

