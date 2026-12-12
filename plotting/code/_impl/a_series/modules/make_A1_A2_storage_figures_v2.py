from __future__ import annotations
import argparse, sys, textwrap
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize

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
    'blue_light': '#DDEAF7',
    'teal': '#76B7B2',
    'green': '#59A14F',
    'orange': '#F28E2B',
    'red': '#E15759',
    'purple': '#B07AA1',
    'gray': '#8B96A3',
    'dark': '#2F3640',
}

A1_ORDER = ['C0_E1_default','C1_mild_relax_22p8_26p4','C2_relax_22p5_26p7','C3_wide_safe_22p3_27p0']
A1_LABEL = {
    'C0_E1_default': 'C0\nDefault',
    'C1_mild_relax_22p8_26p4': 'C1\n22.8–26.4',
    'C2_relax_22p5_26p7': 'C2\n22.5–26.7',
    'C3_wide_safe_22p3_27p0': 'C3\n22.3–27.0',
}

A2_ORDER = ['BE0p50x','BE0p75x','BE1p00x','BE1p25x','BE1p50x',
            'BP0p50x','BP0p75x','BP1p00x','BP1p25x','BP1p50x',
            'BEff0p88','BEff0p92','BEff0p95','BEff0p98']
GROUP_STYLE = {
    'Energy capacity': dict(color='#4E79A7', marker='o'),
    'Power capacity': dict(color='#59A14F', marker='s'),
    'Round-trip efficiency': dict(color='#F28E2B', marker='^'),
}


def read_zip_csv(zip_path: Path, suffix: str) -> pd.DataFrame:
    """读 zip 内按后缀匹配的 CSV（实现见 pfig.io.read_zip_csv）。"""
    return pfig_io.read_zip_csv(zip_path, suffix)


def norm_score(s: pd.Series, higher_better: bool) -> pd.Series:
    s = s.astype(float)
    if float(s.max() - s.min()) < 1e-12:
        return pd.Series(np.full(len(s), 50.0), index=s.index)
    out = 100.0 * (s - s.min()) / (s.max() - s.min())
    if not higher_better:
        out = 100.0 - out
    return out


def style_grid(ax, axis='both'):
    ax.grid(True, axis=axis, color=COL['grid'], lw=0.8)
    ax.set_axisbelow(True)


def _grid(grid_fn, ax, axis='both'):
    """网格：默认用本模块口径；上层显式传入 grid_fn 时用上层口径。"""
    (grid_fn or style_grid)(ax, axis=axis)


def save_all(fig, out_dir: Path, stem: str, manifest: List[Dict[str, str]]):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ['png','pdf','svg']:
        fig.savefig(out_dir / f'{stem}.{ext}', bbox_inches='tight', dpi=600)
    plt.close(fig)
    manifest.append({'figure': stem, 'png': str(out_dir / f'{stem}.png')})


def load_a1(zip_path: Path) -> pd.DataFrame:
    df = read_zip_csv(zip_path, 'A1_by_seed.csv')
    df = df[df['config'].astype(str).isin(A1_ORDER)].copy()
    df['_order'] = df['config'].map({c:i for i,c in enumerate(A1_ORDER)})
    df = df.sort_values('_order').reset_index(drop=True)
    nums = ['NetCost','CO2','PeakGrid','QueueBacklog','PaperScore','ComfortViolation',
            'HVACVirtualCharge','HVACVirtualDischarge','HVACVirtualThroughput','HVAC_CarbonResponseScore']
    for c in nums:
        if c in df.columns:
            df[c]=pd.to_numeric(df[c], errors='coerce')
    df['label']=df['config'].map(A1_LABEL)
    df['HVACFlexIndex'] = (
        0.34*norm_score(df['HVACVirtualThroughput'], True) +
        0.22*norm_score(df['HVAC_CarbonResponseScore'], True) +
        0.16*norm_score(df['QueueBacklog'], False) +
        0.14*norm_score(df['PeakGrid'], False) +
        0.14*norm_score(df['NetCost'], False)
    )
    return df


def panel_a1_virtual_map(ax, df: pd.DataFrame, grid_fn=None):
    x = df['HVACVirtualCharge']
    y = df['HVACVirtualDischarge']
    size = 160 + 560*(df['HVACVirtualThroughput']-df['HVACVirtualThroughput'].min())/(df['HVACVirtualThroughput'].max()-df['HVACVirtualThroughput'].min()+1e-12)
    norm=Normalize(vmin=df['HVAC_CarbonResponseScore'].min(), vmax=df['HVAC_CarbonResponseScore'].max())
    sc=ax.scatter(x,y,s=size,c=df['HVAC_CarbonResponseScore'], cmap='YlGnBu', norm=norm,
                  edgecolors='white', linewidths=1.1, alpha=0.96, zorder=3)
    for _,row in df.iterrows():
        ax.text(row['HVACVirtualCharge']+25, row['HVACVirtualDischarge']+22, row['config'].split('_')[0], fontsize=8.6, color=COL['dark'])
    ax.set_xlabel('空调虚拟充能（千瓦时）')
    ax.set_ylabel('空调虚拟放能（千瓦时）')
    ax.set_title('(a) HVAC virtual-storage utilization map', pad=10)
    _grid(grid_fn, ax)
    cbar=plt.colorbar(sc, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label('碳响应得分')


def panel_a1_tradeoff_heatmap(ax, df: pd.DataFrame):
    metrics=[('NetCost','净成本',False),('CO2','CO$_2$',False),('PeakGrid','峰值',False),('QueueBacklog','队列',False),('HVACVirtualThroughput','HVAC\n吞吐量',True),('HVAC_CarbonResponseScore','碳\n响应',True)]
    mat=np.vstack([norm_score(df[c],hb).to_numpy(float) for c,_,hb in metrics]).T
    ax.imshow(mat, aspect='auto', cmap='GnBu', vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(metrics))); ax.set_xticklabels([m[1] for m in metrics])
    ax.set_yticks(np.arange(len(df))); ax.set_yticklabels(df['label'])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j,i,f'{mat[i,j]:.0f}',ha='center',va='center',fontsize=7.5, color='white' if mat[i,j]>60 else '#27445C')
    ax.set_title('（a）归一化运行权衡图', pad=4)


def panel_a1_flex_index(ax, df: pd.DataFrame, grid_fn=None):
    y=np.arange(len(df))
    colors=plt.get_cmap('YlGnBu')(0.30+0.55*(df['HVACFlexIndex']-df['HVACFlexIndex'].min())/(df['HVACFlexIndex'].max()-df['HVACFlexIndex'].min()+1e-12))
    ax.barh(y, df['HVACFlexIndex'], color=colors, edgecolor='white', height=0.58)
    for i,val in enumerate(df['HVACFlexIndex']):
        ax.text(val+3.0, i, f'{val:.1f}', va='center', fontsize=7.6, color=COL['dark'])
    best_idx = int(df['HVACFlexIndex'].idxmax())
    ax.scatter(df.loc[best_idx,'HVACFlexIndex'], best_idx, s=60, marker='*', color=COL['orange'], edgecolor='white', zorder=4)
    ax.set_yticks(y); ax.set_yticklabels(df['label']); ax.invert_yaxis()
    ax.set_title('(c) HVAC flexibility ranking', pad=10)
    ax.set_xlim(0, max(100, df['HVACFlexIndex'].max()*1.20))
    _grid(grid_fn, ax, axis='x')


def fig_a1(df: pd.DataFrame, out_dir: Path, manifest: List[Dict[str,str]]):
    fig=plt.figure(figsize=(14.2,4.7), constrained_layout=False)
    gs=fig.add_gridspec(1,3,left=0.055,right=0.985,bottom=0.14,top=0.93,wspace=0.32)
    panel_a1_virtual_map(fig.add_subplot(gs[0,0]), df)
    panel_a1_tradeoff_heatmap(fig.add_subplot(gs[0,1]), df)
    panel_a1_flex_index(fig.add_subplot(gs[0,2]), df)
    save_all(fig, out_dir, 'figA01_hvac_virtual_storage_response', manifest)


def load_a2(zip_path: Path) -> pd.DataFrame:
    df=read_zip_csv(zip_path, 'A2_by_seed.csv')
    df=df[df['config'].astype(str).isin(A2_ORDER)].copy()
    df['_order']=df['config'].map({c:i for i,c in enumerate(A2_ORDER)})
    df=df.sort_values('_order').reset_index(drop=True)
    numcols=['NetCost','CO2','PeakGrid','QueueBacklog','BES_Charge','BES_Discharge','BES_Throughput',
             'BES_LowCarbonChargeRatio','BES_AvoidedEmission','ComfortViolation','EV_TerminalGap','CarbonExcess','OverallFeasible','PaperScore']
    for c in numcols:
        if c in df.columns:
            df[c]=pd.to_numeric(df[c], errors='coerce')
    groups=[]; scales=[]; short=[]
    for c in df['config'].astype(str):
        if c.startswith('BEff'):
            groups.append('Round-trip efficiency')
            scales.append(float(c[4:].replace('p','.')))
            short.append(c.replace('BEff','η=').replace('p','.'))
        elif c.startswith('BE'):
            groups.append('Energy capacity')
            scales.append(float(c[2:].replace('p','.').replace('x','')))
            short.append(c.replace('BE','E=').replace('p','.'))
        elif c.startswith('BP'):
            groups.append('Power capacity')
            scales.append(float(c[2:].replace('p','.').replace('x','')))
            short.append(c.replace('BP','P=').replace('p','.'))
        else:
            groups.append('Other'); scales.append(np.nan); short.append(c)
    df['group']=groups; df['scale']=scales; df['short_label']=short
    df['BESLeverageIndex']=(
        0.22*norm_score(df['BES_Throughput'], True) +
        0.18*norm_score(df['BES_AvoidedEmission'], True) +
        0.12*norm_score(df['BES_LowCarbonChargeRatio'], True) +
        0.16*norm_score(df['PeakGrid'], False) +
        0.14*norm_score(df['QueueBacklog'], False) +
        0.10*norm_score(df['CO2'], False) +
        0.08*norm_score(df['NetCost'], False)
    )
    return df


def _bubble_sizes(s: pd.Series, lo=180, hi=760):
    return lo + (hi-lo)*(s-s.min())/(s.max()-s.min()+1e-12)


def panel_energy_capacity(ax, sub: pd.DataFrame, grid_fn=None):
    sizes=_bubble_sizes(sub['BES_AvoidedEmission'])
    sc=ax.scatter(sub['scale'], sub['BES_Throughput'], s=sizes, c=sub['QueueBacklog'], cmap='YlGnBu_r',
                  edgecolors='white', linewidths=1.0, alpha=0.95)
    ax.plot(sub['scale'], sub['BES_Throughput'], color=COL['blue'], lw=1.6, alpha=0.7)
    for _,r in sub.iterrows():
        ax.text(r['scale'], r['BES_Throughput']+45, r['config'], ha='center', va='bottom', fontsize=7.7)
    ax.set_xlabel('能量—容量系数')
    ax.set_ylabel('BES 吞吐量（千瓦时）')
    ax.set_title('(a) Energy-capacity leverage map', pad=10)
    _grid(grid_fn, ax)
    cbar=plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label('队列积压')


def panel_power_capacity(ax, sub: pd.DataFrame, grid_fn=None):
    sizes=_bubble_sizes(sub['BES_Throughput'], lo=70, hi=240)
    sub = sub.copy(); sub['CO2_t'] = sub['CO2'] / 1000.0   # kg -> 吨
    sc=ax.scatter(sub['scale'], sub['PeakGrid'], s=sizes, c=sub['CO2_t'], cmap='PuBuGn_r',
                  edgecolors='0.35', linewidths=0.8, alpha=0.95)
    ax.plot(sub['scale'], sub['PeakGrid'], color=COL['green'], lw=1.6, alpha=0.72)
    _yspan = float(sub['PeakGrid'].max() - sub['PeakGrid'].min())
    for _,r in sub.iterrows():
        ax.text(r['scale'] + 0.045, r['PeakGrid'] + 0.10*_yspan, r['short_label'], ha='left', va='bottom', fontsize=7.0, zorder=6)
    ax.set_xlabel('功率容量系数')
    ax.set_ylabel('电网峰值（千瓦）')
    ax.set_title('（a）功率容量削峰图', pad=4)
    ax.set_xlim(sub['scale'].min()-0.30, sub['scale'].max()+0.62)
    ax.set_ylim(sub['PeakGrid'].min() - 0.10*_yspan, sub['PeakGrid'].max() + 0.24*_yspan)
    _grid(grid_fn, ax)
    cbar=plt.colorbar(sc, ax=ax, fraction=0.025, pad=0.012, aspect=40)
    _ct = np.linspace(sub['CO2_t'].min(), sub['CO2_t'].max(), 4)
    cbar.set_ticks(_ct)
    cbar.ax.set_yticklabels([f'{t:.1f}' for t in _ct], fontsize=6.0)
    cbar.set_label('二氧化碳排放（吨）', fontsize=6.2); cbar.ax.yaxis.set_label_position('right')


def panel_efficiency(ax, sub: pd.DataFrame, grid_fn=None):
    sizes=_bubble_sizes(sub['BES_Throughput'], lo=70, hi=240)
    sc=ax.scatter(sub['scale'], sub['NetCost'], s=sizes, c=sub['BES_LowCarbonChargeRatio'], cmap='YlOrBr',
                  edgecolors='0.35', linewidths=0.8, alpha=0.95)
    ax.plot(sub['scale'], sub['NetCost'], color=COL['orange'], lw=1.6, alpha=0.72)
    yspan = float(sub['NetCost'].max() - sub['NetCost'].min())
    for _,r in sub.iterrows():
        ax.text(r['scale'] + 0.0045, r['NetCost'] + 0.10*yspan, r['short_label'], ha='left', va='bottom', fontsize=7.0, zorder=6)
    ax.set_xlabel('往返效率')
    ax.set_ylabel('净成本（元）')
    ax.set_title('（b）效率—运行效率图', pad=4)
    ax.set_xlim(sub['scale'].min()-0.030, sub['scale'].max()+0.052)
    ax.set_ylim(sub['NetCost'].min()-0.16*yspan, sub['NetCost'].max()+0.34*yspan)
    _grid(grid_fn, ax)
    cbar=plt.colorbar(sc, ax=ax, fraction=0.025, pad=0.012, aspect=40)
    _ct2 = np.linspace(sub['BES_LowCarbonChargeRatio'].min(), sub['BES_LowCarbonChargeRatio'].max(), 4)
    cbar.set_ticks(_ct2)
    cbar.ax.set_yticklabels([f'{t:.2f}' for t in _ct2], fontsize=6.5)
    cbar.set_label('低碳充电比例', fontsize=6.5); cbar.ax.yaxis.set_label_position('right')


def panel_tradeoff_heatmap_a2(ax, df: pd.DataFrame):
    metrics=[('NetCost','Cost',False),('CO2','CO$_2$',False),('PeakGrid','Peak',False),('QueueBacklog','Queue',False),('BES_Throughput','BES\nthroughput',True),('BES_AvoidedEmission','Avoided\nemission',True),('BES_LowCarbonChargeRatio','Low-carbon\ncharge',True)]
    mat=np.vstack([norm_score(df[c],hb).to_numpy(float) for c,_,hb in metrics]).T
    im=ax.imshow(mat, aspect='auto', cmap='GnBu', vmin=0, vmax=100)
    labels=[f"{r['config']}" for _,r in df.iterrows()]
    ax.set_xticks(np.arange(len(metrics))); ax.set_xticklabels([m[1] for m in metrics])
    ax.set_yticks(np.arange(len(df))); ax.set_yticklabels(labels, fontsize=7.8)
    for i in range(mat.shape[0]):
        ax.text(len(metrics)+0.05, i, f"{df.iloc[i]['BESLeverageIndex']:.1f}", va='center', ha='left', fontsize=7.7, color=COL['dark'])
    ax.text(len(metrics)+0.05, -0.9, 'Index', fontsize=8.0, color=COL['dark'])
    ax.set_title('(d) Cross-configuration trade-off matrix', pad=10)
    cbar=plt.colorbar(im, ax=ax, fraction=0.038, pad=0.02)
    cbar.set_label('得分')


def fig_a2(df: pd.DataFrame, out_dir: Path, manifest: List[Dict[str,str]]):
    fig=plt.figure(figsize=(13.8,9.1), constrained_layout=False)
    gs=fig.add_gridspec(2,2,left=0.065,right=0.98,bottom=0.08,top=0.955,hspace=0.30,wspace=0.22)
    panel_energy_capacity(fig.add_subplot(gs[0,0]), df[df['group']=='Energy capacity'].sort_values('scale'))
    panel_power_capacity(fig.add_subplot(gs[0,1]), df[df['group']=='Power capacity'].sort_values('scale'))
    panel_efficiency(fig.add_subplot(gs[1,0]), df[df['group']=='Round-trip efficiency'].sort_values('scale'))
    panel_tradeoff_heatmap_a2(fig.add_subplot(gs[1,1]), df)
    save_all(fig, out_dir, 'figA02_bes_capacity_sensitivity', manifest)


def write_readme(out_dir: Path):
    txt=textwrap.dedent('''
    # A1–A2 Storage Plotting Package V2

    This package rebuilds A1 and A2 plotting on a unified style basis.

    ## Included figures
    - figA01_hvac_virtual_storage_response
      - A1 top-left comfort-band panel removed.
      - Retains the original virtual-storage map, trade-off map, and flexibility ranking.
    - figA02_bes_capacity_sensitivity
      - BES energy-capacity leverage map
      - BES power-capacity peak-shaving map
      - BES efficiency operating-efficiency map
      - Cross-configuration trade-off matrix

    ## Extension logic for later A-series figures
    Reuse the same style blocks:
    1. one mechanism map / resource-response map,
    2. one normalized trade-off matrix,
    3. one integrated ranking or summary index,
    4. one family-specific parameter-response panel if the experiment has multiple groups.
    ''').strip() + '\n'
    (out_dir/'README_A1_A2_STORAGE_PLOTTING_V2.md').write_text(txt, encoding='utf-8')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--a1-zip', default='/mnt/data/A01_HVAC_virtual_storage(1).zip')
    ap.add_argument('--a2-zip', default='/mnt/data/A02_BES_capacity_sensitivity(1).zip')
    ap.add_argument('--out', default='/mnt/data/A1_A2_storage_plotting_package_v2')
    args=ap.parse_args()

    out_dir=Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    preview=out_dir/'preview_png'; preview.mkdir(exist_ok=True)
    manifest=[]

    a1=load_a1(Path(args.a1_zip))
    fig_a1(a1, preview, manifest)
    a2=load_a2(Path(args.a2_zip))
    fig_a2(a2, preview, manifest)

    pd.DataFrame(manifest).to_csv(preview/'figure_manifest.csv', index=False, encoding='utf-8-sig')
    pfig_io.make_contact_sheet([preview/'figA01_hvac_virtual_storage_response.png', preview/'figA02_bes_capacity_sensitivity.png'],
                               preview/'A1_A2_storage_preview_contact_sheet.png')
    write_readme(out_dir)

if __name__=='__main__':
    main()