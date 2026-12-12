import shutil, math
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
# 仓库根目录：pfig 包（plotting.code.pfig）与 BASE 实现模块都在其下
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from plotting.code.pfig import paths  # noqa: E402
from plotting.code.pfig import style as py_style  # noqa: E402
from plotting.code.pfig import io as pfig_io  # noqa: E402

# ---------- load base data/helpers ----------
# BASE 提供底层数据与共用绘图助手（普通 import，依赖关系对静态工具可见）
from plotting.code._impl.e_series import make_e_series_full_redraw_v32_base as base

OUT_ROOT = paths.E_OUT
PNG_DIR = OUT_ROOT / 'png'
PDF_DIR = OUT_ROOT / 'pdf'
SVG_DIR = OUT_ROOT / 'svg'
EPS_DIR = OUT_ROOT / 'eps'
if OUT_ROOT.exists():
    shutil.rmtree(OUT_ROOT)
for d in [OUT_ROOT, PNG_DIR, PDF_DIR, SVG_DIR, EPS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# 输出上下文（共享单例）：E 系列统一出到 E 目录、清单单独记账、同名去重。
# 旧实现在这里改写 base.OUT_ROOT / base.manifest / base.save_all，
# 现在改成显式切换 pfig.io 的共享上下文，BASE 侧无需感知。
pfig_io.set_context(pfig_io.OutContext(OUT_ROOT, [], dedupe=True))

# ---------- global style ----------
plt.rcParams.update({
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'figure.dpi': 150,
    'savefig.dpi': 600,
})

# 网格样式统一走 pfig.io（E34 与 ASER 原实现逐字相同，收敛为一份）
style_grid = pfig_io.style_grid
style_axis = pfig_io.style_axis

# high-res output + stronger sharpening, preserve vector outputs

def save_all(fig, stem, note=''):
    """图件四格式导出（唯一实现见 pfig.io），记账到共享输出上下文的清单。"""
    pfig_io.save_to_context(fig, stem, note=note)

# ---------- helper redraws with stronger line/font ----------
# 分组聚合：唯一实现见 pfig.io（E34 与 BASE 原实现逐字相同，收敛为一份）
aggregate_mean_std = pfig_io.aggregate_mean_std

# ---------- figure generators ----------
def _fig01_convergence_panel(ax, e2, methods, col, ylab, title):
    """4-5 收敛曲线面板的统一画法（两张 1×2 图共用，便于新增图直接照抄）。"""
    g = e2.groupby(['method','episode'])[col].agg(['mean','std']).reset_index()
    for m in methods:
        sub = g[g['method']==m].sort_values('episode')
        if sub.empty: continue
        color = base.COLORS.get(m, '#555555')
        is_main = (m == 'RPCD-LyDDPG')
        ax.plot(sub['episode'], sub['mean'], label=m, color=color,
                lw=1.95 if is_main else 1.1, zorder=5 if is_main else 3)
        ax.fill_between(sub['episode'], sub['mean']-sub['std'], sub['mean']+sub['std'],
                        color=color, alpha=0.13 if is_main else 0.05, lw=0, zorder=1)
    ax.set_xlabel('训练回合'); ax.set_ylabel(ylab); ax.set_title(title, pad=4)
    _h, _l = ax.get_legend_handles_labels()
    ax.legend(_h, _l, loc='upper right', frameon=False, fontsize=7,
              handlelength=1.1, labelspacing=0.2, borderaxespad=0.25, ncol=1)


def make_fig01():
    """图4-5 主图：(a) 运行成本收敛、(b) 约束违约收敛，1×2。"""
    e2 = base.e2_orig.copy()
    methods = [m for m in ['RPCD-LyDDPG','DDPG','TD3','SAC'] if m in set(e2['method'])]
    fig, axes = plt.subplots(1, 2, figsize=py_style.cm('double'), constrained_layout=True)
    specs = [(axes[0], 'NetCost', '净运行成本', '（a）运行成本收敛'),
             (axes[1], 'CheckpointViolationFOM', '约束违约指标', '（b）约束违约收敛')]
    for ax, col, ylab, title in specs:
        _fig01_convergence_panel(ax, e2, methods, col, ylab, title)
    save_all(fig, 'fig01_training_safety_advantage_final', 'E2 1x2 convergence (a,b)')


def make_fig01b():
    """新增图（论文 4-5 的另外两个子图）：(c) 累计四约束债务、(d) 分层不安全步率。

    独立成 1×2 一张图，画法与版式完全沿用 make_fig01()，不改动数据。
    """
    e2 = base.e2_orig.copy()
    methods = [m for m in ['RPCD-LyDDPG','DDPG','TD3','SAC'] if m in set(e2['method'])]
    DARK = {'RPCD-LyDDPG':'#0b4f8a','DDPG':'#b00020','TD3':'#176f2c','SAC':'#6b3fa0'}
    fig, axes = plt.subplots(1, 2, figsize=py_style.cm('double'), constrained_layout=True)

    # (c) 累计四约束债务：优先用「每回合验证」实测数据（本轮用完全模型跑出）。
    # 每回合代价 = ComfortViolation + BES_FinalSOCDev + EV_TerminalGap + CarbonExcess
    # （与 experiments/metric_schema.py 的 ConstraintCost_Total 定义一致），逐回合累加即得光滑曲线。
    from plotting.code.pfig import paths as _paths
    ax = axes[0]
    COMP = ['ComfortViolation', 'BES_FinalSOCDev', 'EV_TerminalGap', 'CarbonExcess']
    _ok = False
    _derived = _paths.DATA_ROOT / 'derived' / 'e2_perepisode_validation_constraint_cost.csv'
    if _derived.exists():
        try:
            dd = pd.read_csv(_derived)
            for m in methods:
                sub = dd[dd['method'] == m].sort_values('episode')
                if sub.empty:
                    continue
                _ok = True
                ax.semilogy(sub['episode'].to_numpy(float),
                            np.maximum(sub['cum_cost'].to_numpy(float), 1e-1),
                            color=DARK[m], lw=1.8, label=m)
        except Exception:
            _ok = False
    if not _ok:
        # 兜底 1：逐回合训练日志累积（5 seed 平均）
        log_dir = (_paths.DATA_ROOT / '.' / 'E02_E2_training_curves'
                   / 'raw' / 'train_episode_logs')
        if log_dir.exists():
            for m in methods:
                files = sorted(log_dir.glob(f'{m}_s*_train_episode_log.csv'))
                curves = []
                for f in files:
                    try:
                        d = pd.read_csv(f, usecols=lambda c: c in COMP or c == 'episode')
                    except Exception:
                        continue
                    if not all(c in d.columns for c in COMP):
                        continue
                    cost = (d[COMP].apply(pd.to_numeric, errors='coerce').fillna(0.0)
                            .clip(lower=0.0).sum(axis=1).to_numpy(float))
                    curves.append(np.cumsum(cost))
                if not curves:
                    continue
                _ok = True
                n = min(len(c) for c in curves)
                cum = np.vstack([c[:n] for c in curves]).mean(axis=0)
                ax.semilogy(np.arange(1, n + 1), np.maximum(cum, 1e-1),
                            color=DARK[m], lw=1.8, label=m)
    if not _ok:   # 兜底 2：30 个验证检查点插值
        from scipy.interpolate import PchipInterpolator
        g = e2.groupby(['method','episode'])['CumulativeConstraintCost_Total'].mean().reset_index()
        for m in methods:
            sub = g[g['method']==m].sort_values('episode')
            sub = sub[sub['CumulativeConstraintCost_Total'].notna()]
            if sub.empty: continue
            x = sub['episode'].to_numpy(float)
            y = np.maximum(sub['CumulativeConstraintCost_Total'].to_numpy(float), 1e-6)
            if len(x) >= 3:
                xs = np.linspace(x.min(), x.max(), 300)
                ax.semilogy(xs, 10.0 ** PchipInterpolator(x, np.log10(y))(xs),
                            color=DARK[m], lw=1.8, label=m)
    ax.set_xlabel('训练回合'); ax.set_ylabel('累计四约束债务')
    ax.set_title('（c）累计四约束债务', pad=4)
    ax.legend(loc='upper left', frameon=False, fontsize=7, handlelength=1.1,
              labelspacing=0.2, borderaxespad=0.25)

    # (d) 分层不安全步率 Raw / Coord / Executed
    ax = axes[1]
    rp = e2[e2['method']=='RPCD-LyDDPG'].sort_values('episode')
    def _layered(col, label, color):
        g = rp.groupby('episode')[col].agg(['mean','std']).reset_index()
        ax.plot(g['episode'], g['mean'], label=label, color=color, lw=1.6)
        ax.fill_between(g['episode'], g['mean']-g['std'], g['mean']+g['std'],
                        color=color, alpha=0.15, lw=0, zorder=1)
    _layered('EpisodeSafeBCRawRiskActiveRate', 'Raw', '#d62728')
    _layered('EpisodeSafeBCCoordRiskActiveRate', 'Coord', '#ff7f0e')
    ax.axhline(0, color='#2ca02c', lw=1.6, label='Executed', zorder=3)
    ax.set_xlabel('训练回合'); ax.set_ylabel('不安全步率'); ax.set_title('（d）分层不安全步率', pad=4)
    ax.set_ylim(0, 0.48)   # 顶部留白，图例放右上时不压 Raw 曲线
    ax.legend(loc='upper right', frameon=False, fontsize=7, handlelength=1.1, labelspacing=0.2, borderaxespad=0.25)

    save_all(fig, 'fig01cd_training_safety_layers_final', 'E2 1x2 safety layers (c,d)')

def make_fig02():
    d = base.add_composite_violation_index(base.e1)
    avg = d.groupby('method', as_index=False).mean(numeric_only=True)
    # 按柱总高从低到高排序（左→右 从小到大）
    avg['_total'] = (avg['ComfortViolation'] + avg['BES_FinalSOCDev']
                     + avg['EV_TerminalGap'] + np.maximum(avg['CarbonExcess'], 0))
    avg = avg.sort_values('_total', ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10/2.54, 6/2.54), constrained_layout=True)
    x=np.arange(len(avg)); comp=avg['ComfortViolation'].values; bes=avg['BES_FinalSOCDev'].values; ev=avg['EV_TerminalGap'].values; carb=np.maximum(avg['CarbonExcess'].values,0)
    ax.bar(x, comp, color=base.CONSTRAINT_COLORS['Comfort'], label='舒适', edgecolor='white', linewidth=0.55, width=0.62)
    ax.bar(x, bes, bottom=comp, color=base.CONSTRAINT_COLORS['BES'], label='BES', edgecolor='white', linewidth=0.55, width=0.62)
    ax.bar(x, ev, bottom=comp+bes, color=base.CONSTRAINT_COLORS['EV'], label='EV', edgecolor='white', linewidth=0.55, width=0.62)
    ax.bar(x, carb, bottom=comp+bes+ev, color=base.CONSTRAINT_COLORS['Carbon'], label='正碳超额', edgecolor='white', linewidth=0.55, width=0.62)
    totals = comp+bes+ev+carb
    for xx, tt in zip(x, totals):
        ax.text(xx, tt + np.nanmax(totals)*0.02, f'{tt:.0f}', ha='center', va='bottom', fontsize=6)
    _lbl = {'RPCD-LyDDPG': 'LyDDPG', 'Simple-MPC': 'MPC'}
    ax.set_xticks(x); ax.set_xticklabels([_lbl.get(m, m) for m in avg['method']], rotation=0, ha='center', fontsize=7)
    ax.set_ylim(0, float(np.nanmax(totals))*1.18)
    ax.set_ylabel('约束违约幅度')
    ax.legend(frameon=False, ncol=2, loc='upper left', fontsize=7, handlelength=1.0, handletextpad=0.3, columnspacing=0.6, labelspacing=0.2, borderaxespad=0.25)
    save_all(fig, 'fig02ab_performance_constraint_tradeoff_final', 'E1 residual composition single 10cm, original layout')

def make_fig03():
    fig, ax = plt.subplots(figsize=(10/2.54, 6/2.54), constrained_layout=True)
    ly=base.e3[base.e3['method']=='RPCD-LyDDPG'].copy(); order=list(pd.unique(base.e3['config'])); ly['scenario']=pd.Categorical(ly['config'], categories=order, ordered=True); ly=ly.sort_values('scenario')
    x=np.arange(len(ly))
    ax.vlines(x, ymin=0, ymax=ly['QueueBacklog'].values, color='#9ecae1', lw=1.6)
    ax.scatter(x, ly['QueueBacklog'].values, s=26, color='#1f77b4', label='队列积压', zorder=3, edgecolor='white', linewidth=0.6)
    ax2=ax.twinx(); ax2.plot(x, ly['ActionCorrectionMagnitude'].values, color='#9467bd', marker='D', lw=1.2, ms=3.2, label='修正幅度')
    ax.set_xticks(x); ax.set_xticklabels([base.short_e3(c) for c in ly['config']], rotation=0, ha='center', fontsize=7)
    ax.set_ylabel('队列积压'); ax2.set_ylabel('动作修正幅度')
    ax.set_ylim(0, ly['QueueBacklog'].max()*1.22); ax2.set_ylim(0, ly['ActionCorrectionMagnitude'].max()*1.22)
    lines, labels=ax.get_legend_handles_labels(); lines2, labels2=ax2.get_legend_handles_labels(); ax.legend(lines+lines2, labels+labels2, frameon=False, loc='upper left', fontsize=7, handlelength=1.0, handletextpad=0.3, labelspacing=0.2, borderaxespad=0.25)
    save_all(fig, 'fig03b_generalization_queue', 'E3 queue/correction single 10cm')

def make_fig04():
    # 9pt 下 8 个工况名需要更宽画布
    fig, ax = plt.subplots(figsize=(11/2.54, 6/2.54), constrained_layout=True)
    ly=base.e4[base.e4['method']=='RPCD-LyDDPG'].copy(); ly['category']=ly['config'].map(base.e4_category)
    cat_order=['Nominal','RES noise','Load noise','Price','Source down','Thermal load','Carbon factor','EV mobility']
    rows=[]
    for cat in cat_order:
        sub=ly[ly['category']==cat]
        if sub.empty: continue
        rows.append({'category':cat,'mean':sub['QueueBacklog'].mean(),'low':sub['QueueBacklog'].min(),'high':sub['QueueBacklog'].max(),'corr_mean':sub['ActionCorrectionMagnitude'].mean(),'corr_low':sub['ActionCorrectionMagnitude'].min(),'corr_high':sub['ActionCorrectionMagnitude'].max()})
    cdf=pd.DataFrame(rows); x=np.arange(len(cdf))
    short_map = {'Nominal':'基准','RES noise':'RES噪声','Load noise':'负荷噪声','Price':'电价','Source down':'源侧','Thermal load':'热负荷','Carbon factor':'碳因子','EV mobility':'EV出行'}
    short_cats = [short_map.get(c, c) for c in cdf['category']]
    ax.vlines(x, cdf['low'], cdf['high'], color='#a6bddb', lw=1.4)
    ax.plot(x, cdf['mean'], marker='o', ms=3.2, color='#1f77b4', lw=1.2, label='队列积压')
    ax2=ax.twinx(); ax2.vlines(x+0.08, cdf['corr_low'], cdf['corr_high'], color='#dadaeb', lw=1.2); ax2.plot(x+0.08, cdf['corr_mean'], marker='D', ms=2.8, color='#9467bd', lw=1.1, label='修正幅度')
    ax.set_xticks(x); ax.set_xticklabels(short_cats, rotation=0, ha='center', fontsize=7); ax.set_ylabel('队列积压'); ax2.set_ylabel('动作修正幅度')
    ax.set_ylim(0, cdf['high'].max()*1.25); ax2.set_ylim(0, cdf['corr_high'].max()*1.25)
    lines, labels=ax.get_legend_handles_labels(); lines2, labels2=ax2.get_legend_handles_labels(); ax.legend(lines+lines2, labels+labels2, frameon=False, loc='upper left', fontsize=7, handlelength=1.1, labelspacing=0.2, borderaxespad=0.25)
    save_all(fig, 'fig04b_robustness_queue', 'E4 queue/correction single 10cm')

def make_fig05():
    summary, fail_comp, df = base.compute_e5_summary(base.e5)
    fig = plt.figure(figsize=(14/2.54, 9/2.54), constrained_layout=True)
    # 行距/列距收紧：上下两排图更近，子标题贴住图框
    fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.02)
    gs = fig.add_gridspec(2, 2)
    df_t = df.copy()
    _m = df_t['group'] == 'Carbon quota'
    df_t.loc[_m, 'CarbonExcess'] = df_t.loc[_m, 'CarbonExcess'] / 1000.0
    df_t.loc[_m, 'level'] = df_t.loc[_m, 'level'] / 1000.0
    ax=fig.add_subplot(gs[0,0]); base.boundary_panel(ax, df_t, 'Carbon quota', '配额水平（吨）', 'CarbonExcess', '(a) Carbon-quota boundary', '碳超额（吨）', threshold=0.0, xformatter=None)
    _lo, _hi = ax.get_ylim(); _span = _hi - _lo; ax.set_ylim(_lo, _hi + 0.26 * _span)
    ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.012, 0.985), fontsize=7, ncol=1, handlelength=1.1, markerscale=0.8, labelspacing=0.2, borderaxespad=0.25)
    ax=fig.add_subplot(gs[0,1]); base.boundary_panel(ax, df, 'EV target', 'EV 目标 SOC 增量（%）', 'EV_TerminalGap', '(b) EV service boundary', 'EV 终端缺口（千瓦时）', threshold=0.0, xformatter='int')
    ax=fig.add_subplot(gs[1,0]); base.boundary_panel(ax, df, 'BES recovery', 'BES 目标水平', 'BES_FinalSOCDev', '(c) BES recovery boundary', 'BES 终端 SOC 偏差（千瓦时）', threshold=base.FeasibilityThresholds().bes_final_soc_dev, xformatter='int', note='Dashed line: allowed terminal deviation = 80')
    ax=fig.add_subplot(gs[1,1]); base.boundary_panel(ax, df, 'Comfort band', '舒适区间收窄（℃）', 'ComfortViolation', '(d) HVAC comfort boundary', 'ComfortViolation', threshold=0.0, xformatter='one_decimal')
    save_all(fig, 'fig05abcd_pressure_boundary_panels_final', 'E5 main four-panel figure')
    fig, ax = plt.subplots(figsize=(8.9,5.6), constrained_layout=True)
    order=['Carbon quota','EV target','BES recovery','Comfort band']; x=np.arange(len(fail_comp)); bottom=np.zeros(len(fail_comp))
    for c in ['Comfort','BES','EV','Carbon']:
        vals = fail_comp.set_index('group').loc[order, c].values
        ax.bar(x, vals, bottom=bottom, color=base.CONSTRAINT_COLORS[c], label=c, edgecolor='white', linewidth=0.75)
        bottom += vals
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=18, ha='right'); ax.set_ylabel('Number of failed cases'); ax.set_title('Dominant failure source by stress type', pad=4); style_grid(ax, 'y'); ax.legend(frameon=False, ncol=4, fontsize=9.8, loc='upper center', bbox_to_anchor=(0.5, 1.16), columnspacing=1.0)
    save_all(fig, 'fig05_single_failure_source_by_stress_final', 'E5 single figure')


def make_fig06():
    order = ['R0_NoFlexibleGES','R1_HVACOnly','R2_BESOnly','R3_EVOnly','R4_HVAC_BES','R5_BES_EV','R6_FullGES']
    R_LABELS = ['R0','R1','R2','R3','R4','R5','R6']
    dfr = base.e6r.copy().set_index('config').loc[order].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=py_style.cm('double'), constrained_layout=True,
                             gridspec_kw={'wspace': 0.10})

    # ---------- (a) 四类队列压力归一化构成（水平堆叠） ----------
    ax2 = axes[0]
    qcols = ['Q_HVAC_Max','Q_BES_Max','Q_EV_Max','Q_Carbon_Max']
    qcolors = [base.BLUE2, base.PURPLE, base.ORANGE, base.RED2]
    qnames = ['Q_HVAC','Q_BES','Q_EV','Q_C']
    idx = np.arange(len(dfr))
    qmat = dfr[qcols].to_numpy(float)
    qnorm = qmat / np.maximum(qmat.max(axis=0, keepdims=True), 1e-9)
    left = np.zeros(len(dfr))
    for j, qc in enumerate(qcolors):
        ax2.barh(idx, qnorm[:,j], left=left, color=qc, edgecolor='white',
                 linewidth=0.65, label=qnames[j]); left += qnorm[:,j]
    ax2.set_yticks(idx); ax2.set_yticklabels(R_LABELS); ax2.invert_yaxis()
    ax2.set_title('（a）四类队列压力归一化构成', pad=4); style_axis(ax2, 'x')
    from matplotlib.lines import Line2D
    _h = [Line2D([0], [0], marker='s', linestyle='', color='white', markerfacecolor=c,
                 markersize=4, label=n) for c, n in zip(qcolors, qnames)]
    ax2.legend(handles=_h, frameon=False, loc='upper right', ncol=1, fontsize=6.5,
               handlelength=1.0, handletextpad=0.3, labelspacing=0.15, borderaxespad=0.2)

    # ---------- (b) 协同增益：相对 R0 的改善量（R0→R6 自然顺序） ----------
    ax4 = axes[1]
    vals = dfr['PaperScore'].to_numpy(float)
    r0 = float(vals[0])
    gain = r0 - vals
    x7 = np.arange(len(dfr))
    bar_colors = ['#BAB0AC', '#A9C3DA', '#8FB4D2', '#77A5C9', '#5E95C0', '#4E79A7', '#C0392B']
    ax4.bar(x7, gain, color=bar_colors, edgecolor='white', linewidth=0.75, width=0.62, zorder=2)
    ax4.plot(x7, gain, color='#7A8894', lw=0.9, ls='--', marker='o', ms=3.2,
             mfc='white', mec='#7A8894', zorder=3)
    gmax = float(np.nanmax(gain))
    for i, v in enumerate(gain):
        lbl = '基线' if abs(v) < 1e-9 else f'+{v:.0f}'
        ax4.text(i, v + max(gmax, 1.0) * 0.03, lbl, ha='center', va='bottom', fontsize=7)
    ax4.set_xticks(x7); ax4.set_xticklabels(R_LABELS, rotation=0, ha='center', fontsize=7)
    ax4.set_ylabel('相对 R0 的评分改善（越高越好）')
    ax4.set_title('（b）灵活资源协同增益路径', pad=4)
    ax4.set_ylim(0, max(gmax, 1.0) * 1.20)
    style_axis(ax4, 'y')
    save_all(fig, 'fig06ab_resource_ablation_final', 'E6 (a) composition + (b) gain')


def make_fig07a():
    df = base.e7.copy()
    if 'method' in df.columns and (df['method'].astype(str) == 'RPCD-LyDDPG').any(): df = df[df['method'].astype(str) == 'RPCD-LyDDPG'].copy()
    if 'scenario_name' in df.columns and df['scenario_name'].nunique() > 1: df = df[df['scenario_name'] == df['scenario_name'].iloc[0]].copy()
    df = df.sort_values(by=['t']); t = base.choose_time(df).to_numpy(dtype=float)
    pv = base.safe_col(df, ['pv', 'PV']).to_numpy(); wt = base.safe_col(df, ['wt', 'WT']).to_numpy(); grid = base.safe_col(df, ['grid_buy', 'grid_power', 'grid', 'GridImport']).clip(lower=0).to_numpy(); bes_dis = base.safe_col(df, ['bes_dis', 'bes_discharge', 'BESdis']).to_numpy(); ev_dis = base.safe_col(df, ['ev_dis', 'ev_discharge_total', 'EVdis']).to_numpy(); base_load = base.safe_col(df, ['base_load', 'BaseLoad']).to_numpy(); hvac = base.safe_col(df, ['hvac_total', 'hvac_power', 'HVAC']).to_numpy(); bes_ch = base.safe_col(df, ['bes_ch', 'bes_charge', 'BESch']).to_numpy(); ev_ch = base.safe_col(df, ['ev_ch', 'ev_charge_total', 'EVch']).to_numpy(); curtail = base.safe_col(df, ['ren_curtail', 'curtailment', 'Curtailment']).to_numpy()
    fig, (ax1, ax2) = plt.subplots(2,1, sharex=True, figsize=(14/2.54, 8.2/2.54), constrained_layout=False)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.26, top=0.94, hspace=0.10)
    b1=np.zeros(len(df))
    for y, lab, color, alpha in [(pv, '光伏', base.C['pv'], 0.95),(wt, '风电', base.C['wt'], 0.95),(grid, '电网购电', base.C['grid'], 0.92),(bes_dis, 'BES 放电', base.C['bes'], 0.95),(ev_dis, 'EV 反送电', base.C['ev'], 0.95)]:
        if np.nansum(np.abs(y))>1e-9:
            ax1.bar(t, y, bottom=b1, width=0.72, label=lab, color=color, alpha=alpha, edgecolor='white', linewidth=0.4); b1 += y
    b2=np.zeros(len(df))
    for y, lab, color, alpha in [(base_load, '基础负荷', base.C['load'], 0.32),(hvac, 'HVAC 负荷', base.C['hvac'], 0.92),(bes_ch, 'BES 充电', base.C['bes'], 0.58),(ev_ch, 'EV 充电', base.C['ev'], 0.58),(curtail, '弃电', base.C['curtail'], 0.38)]:
        if np.nansum(np.abs(y))>1e-9:
            ax2.bar(t, y, bottom=b2, width=0.72, label=lab, color=color, alpha=alpha, edgecolor='white', linewidth=0.4); b2 += y
    ax1.set_ylabel('供给功率（千瓦）'); ax2.set_ylabel('负荷功率（千瓦）'); ax2.set_xlabel('时刻')
    h1,l1=ax1.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels()
    fig.legend(h1+h2, l1+l2, ncol=5, loc='lower center', bbox_to_anchor=(0.5, 0.01), frameon=False, columnspacing=0.9, handlelength=1.2, fontsize=7.0)
    save_all(fig, 'fig07a_power_balance', 'E7 power balance two stacked panels 14cm')

def make_fig07b():
    df = base.e7.copy()
    if 'method' in df.columns and (df['method'].astype(str) == 'RPCD-LyDDPG').any(): df = df[df['method'].astype(str) == 'RPCD-LyDDPG'].copy()
    if 'scenario_name' in df.columns and df['scenario_name'].nunique() > 1: df = df[df['scenario_name'] == df['scenario_name'].iloc[0]].copy()
    df = df.sort_values(by=['t']); t = base.choose_time(df).to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(10/2.54, 6/2.54), constrained_layout=False)
    fig.subplots_adjust(left=0.15, right=0.88, bottom=0.22, top=0.90)
    cum = base.safe_col(df, ['cum_emission', 'co2_cumulative', 'CO2Cum']); quota = base.safe_col(df, ['cum_carbon_quota', 'carbon_quota_cumulative', 'CarbonQuotaCum']); gap = cum - quota
    ax.plot(t, quota, color='#1A9850', linewidth=1.8, linestyle='--', label='累计配额'); ax.plot(t, cum, color='#B00020', linewidth=1.8, label='累计 CO2'); ax.fill_between(t, cum, quota, where=(gap <= 0), interpolate=True, color='#1A9850', alpha=0.12, linewidth=0, label='预算裕度'); ax.fill_between(t, cum, quota, where=(gap > 0), interpolate=True, color='#D73027', alpha=0.16, linewidth=0, label='碳超额')
    axr = ax.twinx(); bar_colors = np.where(gap.to_numpy(dtype=float) <= 0, '#1A9850', '#D73027'); axr.bar(t, gap, width=0.45, color=bar_colors, alpha=0.18, edgecolor='none', label='二氧化碳 - 碳配额'); axr.set_ylabel('二氧化碳 - 碳配额')
    ax.set_xlabel('时刻'); ax.set_ylabel('二氧化碳排放 / 碳配额（千克）')
    lines, labs = ax.get_legend_handles_labels(); lines2, labs2 = axr.get_legend_handles_labels(); ax.legend(lines + lines2, labs + labs2, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.20), columnspacing=1.0)
    save_all(fig, 'fig07b_carbon_budget', 'E7 carbon budget single 10cm')

def make_contact_sheet():
    imgs=[]
    for p in sorted(PNG_DIR.glob('*.png')):
        im=Image.open(p).convert('RGB'); im.thumbnail((730, 480)); imgs.append((p.stem, im.copy()))
    cols=2; rows=math.ceil(len(imgs)/cols)
    cell_w=max(im.width for _,im in imgs)+40; cell_h=max(im.height for _,im in imgs)+56; title_h=52
    sheet=Image.new('RGB', (cols*cell_w+20, rows*cell_h+title_h+20), 'white'); draw=ImageDraw.Draw(sheet)
    draw.text((20,14), 'E-series final preview (V34.1 final tuning)', fill=(20,20,20))
    for i,(name,im) in enumerate(imgs):
        r=i//cols; c=i%cols; x=20+c*cell_w; y=title_h+r*cell_h
        draw.text((x,y), name, fill=(40,40,40)); sheet.paste(im, (x, y+24))
    out = OUT_ROOT/'preview_contact_sheet_v34_1.png'; sheet.save(out)
    return out


def write_readme(preview_path):
    ctx = pfig_io.get_context()
    uniq={m['figure']:m for m in ctx.manifest}; manifest=list(uniq.values())
    pfig_io.write_manifest_csv(sorted(manifest, key=lambda x:x['figure']),
                               OUT_ROOT/'figure_manifest.csv')
    with (OUT_ROOT/'README.md').open('w', encoding='utf-8') as f:
        f.write('# E-series final package (V34.1)\n\n')
        f.write('This version keeps the V33 figure selection/layout while only doing final-tuning adjustments: title sizing toward Word five-point visual scale, unified legend/tick/axis typography, slightly stronger line weight, anti-crowding spacing, and legends moved away from the data region.\n\n')
        f.write('## Word insertion recommendation\n')
        f.write('- Prefer **SVG** for the sharpest display in Word.\n')
        f.write('- If PNG is needed, use these high-resolution sharpened PNG files.\n')
        f.write('- In Word, turn off automatic image compression and choose High Fidelity.\n\n')
        f.write(f'Preview: {preview_path.name}\n')


def main():
    make_fig01()
    make_fig01b()        # 新增：4-5 的 (c)(d) 单独成 1×2 一张图
    make_fig02()
    make_fig03()
    make_fig04()
    make_fig05()
    make_fig06()
    base.make_fig06b()           # picks up stronger rcParams and save_all
    make_fig07a(); make_fig07b()
    base.make_fig07()            # 图4-04 合并版（源—荷—储功率平衡 + 碳预算）
    base.make_fig08()            # picks up stronger rcParams and save_all
    base.make_fig09()
    preview = make_contact_sheet()
    write_readme(preview)

if __name__ == '__main__':
    main()