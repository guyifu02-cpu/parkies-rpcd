"""
A3 EV fleet heterogeneity figure, v2.

This version borrows visual idioms from the user's existing plotting packages:
- Pareto-style scatter from advanced_plot_preview_pkg_v1
- lollipop / ranked-dot style from plot_journal_figures_v12_ieee
- pressure-boundary landscape idea from advanced_plot_preview_pkg_v1
- grouped sensitivity interpretation from A1/A2 package
"""
from __future__ import annotations
import argparse, sys, textwrap
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

# 仓库根目录：pfig 包（plotting.code.pfig）在其下
REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from plotting.code.pfig import io as pfig_io  # noqa: E402

AVAILABLE_FONTS = {f.name for f in font_manager.fontManager.ttflist}
BASE_FONT = 'Times New Roman' if 'Times New Roman' in AVAILABLE_FONTS else 'DejaVu Serif'
plt.rcParams.update({
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.dpi': 600,
})

COL = {
    'grid': '#E7EAF0',
    'blue': '#4E79A7',
    'teal': '#76B7B2',
    'green': '#59A14F',
    'orange': '#F28E2B',
    'red': '#E15759',
    'purple': '#B07AA1',
    'gray': '#9AA3AF',
    'dark': '#2F3640',
    'soft_blue': '#DDEAF7',
    'soft_orange': '#FBE6D2',
    'soft_green': '#E2F2E0',
    'soft_red': '#F7DADA',
}
GROUP_COLOR = {
    'heterogeneity': '#4E79A7',
    'type mix': '#76B7B2',
    'penetration': '#E15759',
    'initial SOC': '#59A14F',
    'target SOC': '#F28E2B',
    'V2G willingness': '#B07AA1',
}
GROUP_ORDER = ['heterogeneity','type mix','penetration','initial SOC','target SOC','V2G willingness']

ORDER_H = ['H0_homogeneous','H1_mild_soc_dispersion','H2_type_heterogeneous']
ORDER_T = ['T_private_dominant','T_taxi_dominant','T_bus_dominant_mild','T_logistic_dominant','T_balanced']
ORDER_P = ['P0p50x','P0p75x','P1p00x','P1p25x']

LABEL_SHORT = {
    'H0_homogeneous': 'H0 homogeneous',
    'H1_mild_soc_dispersion': 'H1 mild dispersion',
    'H2_type_heterogeneous': 'H2 heterogeneous',
    'T_private_dominant': 'Private dominant',
    'T_taxi_dominant': 'Taxi dominant',
    'T_bus_dominant_mild': 'Bus dominant',
    'T_logistic_dominant': 'Logistic dominant',
    'T_balanced': 'Balanced',
    'P0p50x': 'P0.50×', 'P0p75x': 'P0.75×', 'P1p00x': 'P1.00×', 'P1p25x': 'P1.25×',
    'SOC_low_mild': 'SOC low', 'SOC_base': 'SOC base', 'SOC_high': 'SOC high', 'SOC_wide_proxy': 'SOC wide',
    'TAR80': 'Target 0.80', 'TAR85': 'Target 0.85', 'TAR90': 'Target 0.90',
    'V2G0': 'V2G 0', 'V2G25': 'V2G 0.25', 'V2G50': 'V2G 0.50', 'V2G75': 'V2G 0.75', 'V2G100': 'V2G 1.00',
}


def style_grid(ax, axis='both'):
    ax.grid(True, axis=axis, color=COL['grid'], lw=0.75, alpha=0.95)
    ax.set_axisbelow(True)


def _grid(grid_fn, ax, axis='both'):
    """网格：默认用本模块口径；上层显式传入 grid_fn 时用上层口径。"""
    (grid_fn or style_grid)(ax, axis=axis)


def score(s: pd.Series, higher_better: bool) -> pd.Series:
    s = pd.to_numeric(s, errors='coerce').astype(float)
    if float(s.max() - s.min()) < 1e-12:
        return pd.Series(np.full(len(s), 50.0), index=s.index)
    out = 100.0 * (s - s.min()) / (s.max() - s.min())
    return out if higher_better else 100.0 - out


def infer_group(config: str) -> str:
    if config.startswith('H'): return 'heterogeneity'
    if config.startswith('T_'): return 'type mix'
    if config.startswith('P'): return 'penetration'
    if config.startswith('SOC'): return 'initial SOC'
    if config.startswith('TAR'): return 'target SOC'
    if config.startswith('V2G'): return 'V2G willingness'
    return 'other'


def load_a3(zip_path: Path) -> pd.DataFrame:
    df = pfig_io.read_zip_csv(zip_path, 'A3_by_seed.csv')
    df['group_clean'] = df['config'].astype(str).map(infer_group)
    for c in ['NetCost','CO2','PeakGrid','EV_Throughput','EV_V2G_Discharge','EV_V2GRatio',
              'EV_TerminalGap','EV_CompletionRate','EV_Satisfaction','EV_LowCarbonChargeRatio',
              'EV_AvoidedEmission','QueueBacklog','Q_EV_Mean','Q_EV_Max','PaperScore','OverallFeasible','CarbonExcess']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df['FleetAdaptationIndex'] = (
        0.18*score(df['EV_LowCarbonChargeRatio'], True) +
        0.17*score(df['EV_AvoidedEmission'], True) +
        0.14*score(df['EV_V2GRatio'], True) +
        0.15*score(df['QueueBacklog'], False) +
        0.13*score(df['NetCost'], False) +
        0.13*score(df['CO2'], False) +
        0.10*score(df['PeakGrid'], False)
    )
    df['short_label'] = df['config'].map(LABEL_SHORT).fillna(df['config'])
    return df


def panel_a(ax, df: pd.DataFrame, grid_fn=None):
    sub = df[df['config'].isin(ORDER_H)].copy()
    sub['_order'] = sub['config'].map({c:i for i,c in enumerate(ORDER_H)})
    sub = sub.sort_values('_order')
    y = np.arange(len(sub))[::-1]
    # soft guide bands
    for yi in y:
        ax.axhline(yi, color=COL['grid'], lw=0.75, zorder=0)
    # lollipop bars
    for yi, (_, r) in zip(y, sub.iterrows()):
        col = COL['blue'] if r['OverallFeasible'] >= 0.5 else COL['red']
        ax.plot([0, r['FleetAdaptationIndex']], [yi, yi], color=col, lw=5.0, alpha=0.20, solid_capstyle='round')
        ax.scatter(r['FleetAdaptationIndex'], yi,
                   s=260 + 640*(r['EV_Throughput']-sub['EV_Throughput'].min())/(sub['EV_Throughput'].max()-sub['EV_Throughput'].min()+1e-12),
                   color=col, edgecolors='white', linewidths=1.15, zorder=3)
        ax.text(r['FleetAdaptationIndex']+2.0, yi, f"{r['FleetAdaptationIndex']:.1f}", va='center', fontsize=8.2, color=COL['dark'])
    ax.set_yticks(y)
    ax.set_yticklabels(sub['short_label'])
    ax.set_xlabel('车队适应指数')
    ax.set_title('(a) Heterogeneity-to-flexibility transition', pad=10)
    ax.set_xlim(0, max(100, sub['FleetAdaptationIndex'].max()*1.22))
    _grid(grid_fn, ax, axis='x')
    handles = [Line2D([0],[0], marker='o', color='none', markerfacecolor=COL['blue'], markeredgecolor='white', markersize=8, label='Feasible'),
               Line2D([0],[0], marker='o', color='none', markerfacecolor=COL['red'], markeredgecolor='white', markersize=8, label='Infeasible')]
    ax.legend(handles=handles, frameon=False, loc='lower right')


def panel_b(ax, df: pd.DataFrame, grid_fn=None):
    sub = df[df['config'].isin(ORDER_T)].copy()
    sub['_order'] = sub['config'].map({c:i for i,c in enumerate(ORDER_T)})
    sub = sub.sort_values('_order')
    ax.scatter(sub['NetCost'], sub['CO2'], s=70, color='#4E79A7', edgecolor='white', linewidth=1.0, alpha=0.95, zorder=3)
    # Pareto-style guide through sorted by NetCost, very light
    srt = sub.sort_values('NetCost')
    ax.plot(srt['NetCost'], srt['CO2'], color='#AEB8C4', lw=1.0, ls='--', zorder=1, alpha=0.75)
    offsets = {
        'T_private_dominant': (8, -14),
        'T_taxi_dominant': (-10, -16),
        'T_bus_dominant_mild': (-8, 10),
        'T_logistic_dominant': (8, 8),
        'T_balanced': (-8, 10),
    }
    for _, r in sub.iterrows():
        dx, dy = offsets.get(r['config'], (8, 8))
        ax.annotate(LABEL_SHORT[r['config']], (r['NetCost'], r['CO2']), textcoords='offset points', xytext=(dx, dy),
                    fontsize=7.5, ha='left' if dx >= 0 else 'right', color='#222222', zorder=6,
                    bbox=dict(facecolor='white', edgecolor='0.6', pad=0.15))
    ax.set_xlabel('净成本')
    ax.set_ylabel('二氧化碳排放量（千克）')
    ax.set_title('（a）车型结构运行图', pad=4)
    xspan = sub['NetCost'].max() - sub['NetCost'].min(); yspan = sub['CO2'].max() - sub['CO2'].min()
    ax.set_xlim(sub['NetCost'].min() - 0.22*xspan, sub['NetCost'].max() + 0.22*xspan)
    ax.set_ylim(sub['CO2'].min() - 0.22*yspan, sub['CO2'].max() + 0.24*yspan)
    _grid(grid_fn, ax)


def panel_c(ax, df: pd.DataFrame, grid_fn=None):
    sub = df[df['config'].isin(ORDER_P)].copy()
    sub['_order'] = sub['config'].map({c:i for i,c in enumerate(ORDER_P)})
    sub = sub.sort_values('_order')
    x = np.array([0.50, 0.75, 1.00, 1.25])
    y = sub['QueueBacklog'].to_numpy(float)
    ax.axhspan(0, 160, color=COL['soft_green'], alpha=0.55)
    ax.axhspan(160, max(460, y.max()+70), color=COL['soft_orange'], alpha=0.45)
    ax.plot(x, y, color='#9AA3AF', lw=1.7, zorder=2)
    colors = [COL['blue'] if ok>=0.5 else COL['red'] for ok in sub['OverallFeasible']]
    ax.scatter(x, y, s=90, color=colors, edgecolors='white', linewidths=1.1, zorder=4)
    for xi, yi, cfg, ok in zip(x, y, sub['config'], sub['OverallFeasible']):
        ax.annotate(LABEL_SHORT[cfg].replace('P',''), (xi, yi), textcoords='offset points', xytext=(0, 8),
                    ha='center', va='bottom', fontsize=7.3, color=COL['dark'])
    ax.text(0.505, 130, '稳定区', fontsize=7.5, color='#3E6B43')
    ax.text(0.505, 360, '压力边界区', fontsize=7.5, color='#9A6222')
    ax.set_xlabel('EV 渗透率系数')
    ax.set_ylabel('队列积压')
    ax.set_title('（b）渗透率压力图', pad=4)
    ax.set_xticks(x)
    ax.set_xlim(0.40, 1.46)
    ax.set_ylim(0, max(460, y.max()+120))
    _grid(grid_fn, ax)


def panel_d(ax, df: pd.DataFrame, grid_fn=None):
    # Ranked lollipop: cleaner than the dense heatmap for A3.
    d = df.copy().sort_values('FleetAdaptationIndex', ascending=True).reset_index(drop=True)
    y = np.arange(len(d))
    for yi, (_, r) in zip(y, d.iterrows()):
        col = GROUP_COLOR.get(r['group_clean'], COL['gray'])
        alpha = 0.30 if r['OverallFeasible'] >= 0.5 else 0.20
        ax.plot([0, r['FleetAdaptationIndex']], [yi, yi], color=col, lw=3.4, alpha=alpha, solid_capstyle='round')
        marker = 'o' if r['OverallFeasible'] >= 0.5 else 'X'
        ax.scatter(r['FleetAdaptationIndex'], yi, s=56 if marker=='o' else 70, marker=marker,
                   color=col, edgecolors='white', linewidths=0.8, zorder=3)
    labels = d['short_label'].tolist()
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.2)
    ax.set_xlabel('车队适应指数')
    ax.set_title('(d) Ranked EV-fleet configuration map', pad=10)
    ax.set_xlim(0, max(100, d['FleetAdaptationIndex'].max()*1.10))
    _grid(grid_fn, ax, axis='x')
    handles = [Line2D([0],[0], marker='o', color='none', markerfacecolor=GROUP_COLOR[g], markeredgecolor='white', markersize=6.5, label=g) for g in GROUP_ORDER]
    fail_handle = Line2D([0],[0], marker='X', color='none', markerfacecolor=COL['red'], markeredgecolor='white', markersize=7.0, label='failed')
    ax.legend(handles=handles+[fail_handle], frameon=False, ncol=2, loc='lower right', columnspacing=0.8, handletextpad=0.4)


def save_all(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ['png','pdf','svg']:
        fig.savefig(out_dir / f'{stem}.{ext}', bbox_inches='tight', dpi=600)
    plt.close(fig)


def write_readme(out_dir: Path):
    txt = textwrap.dedent('''
    # A1–A3 Plotting Package V4

    This version improves A3 visual design by borrowing better graphical styles from the earlier plotting packages:
    - lollipop/ranked-dot style from the IEEE journal plotting package,
    - Pareto-style bubble scatter from the advanced preview package,
    - pressure-boundary landscape from the E5 preview,
    - grouped resource-sensitivity style from the A1/A2 package.

    ## A3 rebuilt figure
    - (a) Heterogeneity-to-flexibility transition
    - (b) Type-mix Pareto operating map
    - (c) Penetration-pressure landscape
    - (d) Ranked EV-fleet configuration map

    This replaces the previous dense heatmap-heavy version. It is cleaner and better aligned with A3's physical meaning.
    ''').strip() + '\n'
    (out_dir/'README_A1_A2_A3_PLOTTING_V4.md').write_text(txt, encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a3-zip', default='/mnt/data/A03_EV_fleet_heterogeneity(1).zip')
    ap.add_argument('--out', default='/mnt/data/A1_A2_A3_plotting_package_v4')
    args = ap.parse_args()
    out = Path(args.out)
    preview = out/'preview_png'
    preview.mkdir(parents=True, exist_ok=True)
    df = load_a3(Path(args.a3_zip))
    fig = plt.figure(figsize=(14.2, 9.5), constrained_layout=False)
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.982, bottom=0.07, top=0.955, hspace=0.30, wspace=0.24)
    panel_a(fig.add_subplot(gs[0,0]), df)
    panel_b(fig.add_subplot(gs[0,1]), df)
    panel_c(fig.add_subplot(gs[1,0]), df)
    panel_d(fig.add_subplot(gs[1,1]), df)
    save_all(fig, preview, 'figA03_ev_fleet_heterogeneity')
    # updated contact sheet, carrying A1/A2 if they exist in package
    imgs = [preview/'figA01_hvac_virtual_storage_response.png', preview/'figA02_bes_capacity_sensitivity.png', preview/'figA03_ev_fleet_heterogeneity.png']
    pfig_io.make_contact_sheet(imgs, preview/'A1_A2_A3_preview_contact_sheet.png')
    write_readme(out)

if __name__ == '__main__':
    main()