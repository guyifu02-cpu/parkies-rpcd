from __future__ import annotations
import sys, textwrap, math
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 仓库根目录：pfig 包（plotting.code.pfig）与 A1/A2、A3 实现模块都在其下
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from plotting.code.pfig import paths  # noqa: E402
from plotting.code.pfig import io as pfig_io  # noqa: E402

# ---------------- paths ----------------
CODE_DIR = Path(__file__).resolve().parent
OUT = paths.A_OUT
PNG_DIR = OUT / 'png'
PDF_DIR = OUT / 'pdf'
SVG_DIR = OUT / 'svg'
EPS_DIR = OUT / 'eps'
PREVIEW_DIR = OUT / 'preview'
for d in [OUT, PNG_DIR, PDF_DIR, SVG_DIR, EPS_DIR, PREVIEW_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SRC_PKG = Path(__file__).resolve().parent / 'modules'
DATA = paths.DATA_ROOT
A1_ZIP = DATA / 'A01.zip'
A2_ZIP = DATA / 'A02.zip'
A3_ZIP = DATA / 'A03.zip'
A4B_ZIP = DATA / 'A04B.zip'
A5_ZIP = DATA / 'A05.zip'
A6B_ZIP = DATA / 'A06B.zip'

# ---------------- style ----------------
AVAILABLE_FONTS = {f.name for f in font_manager.fontManager.ttflist}
BASE_FONT = 'Times New Roman' if 'Times New Roman' in AVAILABLE_FONTS else 'DejaVu Serif'

COL = {
    'blue': '#4E79A7',
    'orange': '#F28E2B',
    'green': '#59A14F',
    'red': '#E15759',
    'purple': '#8F73C5',
    'teal': '#76B7B2',
    'gray': '#8B96A3',
    'navy': '#2F4B6C',
    'gold': '#D39C42',
    'soft_green': '#E4F2E3',
    'soft_orange': '#F8E9CC',
    'light_blue': '#DDEAF7',
    'grid': '#d9d9d9',
    'dark': '#222222',
}

plt.rcParams.update({
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'figure.dpi': 150,
    'savefig.dpi': 600,
})

manifest = []


def style_grid(ax, axis='both'):
    """统一网格（唯一实现见 pfig.io.style_grid；与 E34 原实现逐字相同）。"""
    pfig_io.style_grid(ax, axis)
def save_all(fig, stem, note=''):
    """图件四格式导出（唯一实现见 pfig.io.save_all），记账到本模块 manifest。"""
    pfig_io.save_all(fig, stem, OUT, manifest, note=note)


def make_contact_sheet(paths, outpath, ncols=2, thumb_w=920, margin=24, title='A-series V34.2 selected preview'):
    imgs=[]
    for p in paths:
        if not Path(p).exists():
            continue
        im=Image.open(p).convert('RGB')
        ratio=thumb_w/im.width
        im=im.resize((thumb_w, int(im.height*ratio)))
        canvas=Image.new('RGB', (thumb_w, im.height+44), 'white')
        canvas.paste(im, (0,44))
        d=ImageDraw.Draw(canvas)
        d.text((10,10), Path(p).stem, fill='black')
        imgs.append(canvas)
    if not imgs:
        return
    rows=math.ceil(len(imgs)/ncols)
    cell_h=max(im.height for im in imgs)
    sheet=Image.new('RGB', (ncols*thumb_w + (ncols+1)*margin, rows*cell_h + (rows+1)*margin + 60), '#f2f2f2')
    d=ImageDraw.Draw(sheet)
    d.text((24,16), title, fill='black')
    for idx,im in enumerate(imgs):
        r=idx//ncols; c=idx%ncols
        x=margin+c*(thumb_w+margin)
        y=60+margin+r*(cell_h+margin)
        sheet.paste(im, (x,y))
    sheet.save(outpath)


def load_summary(zip_path: Path, suffix: str) -> pd.DataFrame:
    """读汇总 CSV（按后缀在 zip 内定位、列名去 BOM；实现见 pfig.io.read_zip_csv）。"""
    return pfig_io.read_zip_csv(zip_path, suffix)


# ---------------- import source helpers for A1/A2/A3 ----------------

# A1/A2、A3 的面板由本模块调用：网格样式显式传入（统一走 pfig.io 的口径），
# 不再靠运行时改写对方模块的属性
from plotting.code._impl.a_series.modules import make_A1_A2_storage_figures_v2 as m_a12
from plotting.code._impl.a_series.modules import make_A3_ev_fleet_figures_v2 as m_a3

# ---------------- figure A01 ----------------

def make_A01():
    df = m_a12.load_a1(A1_ZIP)
    fig = plt.figure(figsize=(14/2.54, 6/2.54), constrained_layout=True)
    gs = fig.add_gridspec(1,2, wspace=0.04)
    ax1 = fig.add_subplot(gs[0,0])
    m_a12.panel_a1_tradeoff_heatmap(ax1, df)
    ax1.set_title('(a) Normalized operating trade-off map', pad=1)
    ax2 = fig.add_subplot(gs[0,1])
    m_a12.panel_a1_flex_index(ax2, df, grid_fn=style_grid)
    ax2.tick_params(left=False, labelleft=False)
    ax2.set_title('(b) HVAC flexibility ranking', pad=1)
    save_all(fig, 'figA01_selected_bc_v34_1', 'A01 keeps panels b,c in V34.1 style')

# ---------------- figure A02 ----------------

def make_A02():
    """4-16：四个指标合成 1×2 —— 每个面板用双 y 轴承载同族的两个指标。

    2×2 把同一组自变量（功率容量 / 往返效率）的结果切到四个小坐标区，
    既看不出两条曲线的联动，又让每个面板过窄。合并后：
      (a) 功率容量 → 电网峰值（左轴）+ BES 吞吐量（右轴）
      (b) 往返效率 → 净成本（左轴）+ 低碳充电比例（右轴）
    量纲差异由双轴解决，不归一化，保留原始数值的物理含义。
    """
    df = m_a12.load_a2(A2_ZIP)
    pc = (df[df['group'] == 'Power capacity']
          .groupby('scale', as_index=False)[['PeakGrid', 'BES_Throughput']].mean()
          .sort_values('scale').reset_index(drop=True))
    ef = (df[df['group'] == 'Round-trip efficiency']
          .groupby('scale', as_index=False)[['NetCost', 'BES_LowCarbonChargeRatio']].mean()
          .sort_values('scale').reset_index(drop=True))

    # subplots 生成的两个面板天然等宽；用 subplots_adjust 统一控制边距与中间间距，
    # 避免 constrained_layout + twinx 因两侧标签宽度不同而把面板压得不一样宽。
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14/2.54, 6.4/2.54))
    fig.subplots_adjust(left=0.080, right=0.960, bottom=0.150, top=0.950, wspace=0.52)

    def _dual(ax, sub, xlab, title, left, right):
        """left/right = (列名, 颜色, marker, 图例名, 轴标题)。"""
        x = sub['scale'].to_numpy(float)
        lcol, lcolor, lmk, llabel, lylab = left
        rcol, rcolor, rmk, rlabel, rylab = right
        ax.plot(x, sub[lcol], color=lcolor, lw=1.8, marker=lmk, ms=4.5,
                mfc='white', mec=lcolor, label=llabel, zorder=3)
        ax.set_xlabel(xlab); ax.set_ylabel(lylab, fontsize=7.5); ax.set_title(title, pad=4)
        ax.margins(y=0.20); style_grid(ax)
        axr = ax.twinx()
        axr.plot(x, sub[rcol], color=rcolor, lw=1.6, ls='--', marker=rmk, ms=4.2,
                 mfc='white', mec=rcolor, label=rlabel, zorder=3)
        axr.set_ylabel(rylab, fontsize=7.5); axr.margins(y=0.20)
        # 只标末点，并让两条序列的标注分居上下，避免与曲线/坐标轴重叠
        vals_l = sub[lcol].to_numpy(float)
        vals_r = sub[rcol].to_numpy(float)
        txt_l = f'{vals_l[-1]:.2f}' if abs(vals_l[-1]) < 10 else f'{vals_l[-1]:.0f}'
        txt_r = f'{vals_r[-1]:.2f}' if abs(vals_r[-1]) < 10 else f'{vals_r[-1]:.0f}'
        ax.annotate(txt_l, (x[-1], vals_l[-1]), textcoords='offset points',
                    xytext=(2, 9), ha='right', va='bottom', fontsize=6.8, color=lcolor)
        axr.annotate(txt_r, (x[-1], vals_r[-1]), textcoords='offset points',
                     xytext=(2, -12), ha='right', va='top', fontsize=6.8, color=rcolor)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = axr.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc='best', frameon=False, fontsize=6.5,
                  handlelength=1.2, labelspacing=0.2, borderaxespad=0.25)

    _dual(ax1, pc, '功率容量系数', '（a）功率容量—削峰与 BES 吞吐量',
          ('PeakGrid', COL['blue'], 'o', '电网峰值', '电网峰值（千瓦）'),
          ('BES_Throughput', COL['orange'], 's', 'BES 吞吐量', '吞吐量（千瓦时）'))
    _dual(ax2, ef, '往返效率', '（b）往返效率—净成本与低碳充电',
          ('NetCost', COL['navy'], 'o', '净成本', '净成本（元）'),
          ('BES_LowCarbonChargeRatio', COL['green'], 'D', '低碳充电占比', '低碳充电占比'))
    save_all(fig, 'figA02_1x2_indicators', 'A02 1x2 dual-axis four indicators')

# ---------------- figure A03 ----------------

def make_A03a():
    """4-17a：EV 车型结构——分组柱（5 结构 × 3 指标）+ 柱顶数值 + 柔和配色。

    参考了「分组柱 + 数值标注 + 误差棒」的学术图形式，但不照搬米色底/虚线网格：
    保持本工程的四边框、无网格、宋体 + Times、中文类目标签。
    三个指标量纲不同，统一归一化到「各指标最大值 = 100」，在同一根轴上比较。
    误差棒只在数据里确实存在多 seed 方差时才画（当前 A3 每个配置仅 1 seed，不伪造）。
    """
    df = m_a3.load_a3(A3_ZIP)
    raw = df[df['config'].isin(m_a3.ORDER_T)].copy()
    cols = ['NetCost', 'CO2', 'PeakGrid']
    g = raw.groupby('config')[cols].agg(['mean', 'std'])
    mean = g.xs('mean', axis=1, level=1).reindex(m_a3.ORDER_T)

    labels = ['私家车主导', '出租车主导', '公交主导', '物流车主导', '均衡']

    # 1×3 三个子图分别画原始值（元/kg/kW），去底部文字、左图内放彩色图例、无柱顶数字。
    fig = plt.figure(figsize=(13.2/2.54, 4.7/2.54), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.02)
    gsA = fig.add_gridspec(1, 3)
    specs = [('NetCost', '（a）净成本', '净成本（元）'),
             ('CO2', '（b）CO₂ 排放', '二氧化碳排放（吨）'),
             ('PeakGrid', '（c）电网峰值', '电网峰值（千瓦）')]
    xx = np.arange(len(labels))
    pal = [COL['gray'], COL['blue'], COL['orange'], COL['green'], COL['red']]
    for k, (col, ttl, ylab) in enumerate(specs):
        ax = fig.add_subplot(gsA[0, k])
        vals = mean[col].to_numpy(float)
        if col == 'CO2': vals = vals / 1000.0   # kg -> 吨
        ax.bar(xx, vals, 0.62, color=pal, edgecolor='white', linewidth=0.5, zorder=2)
        vlo, vhi = float(np.nanmin(vals)), float(np.nanmax(vals))
        span = max(vhi - vlo, abs(vhi) * 1e-3, 1e-9)
        ax.set_ylim(vlo - 0.45 * span, vhi + 0.62 * span)   # 截断放大差异（刻度可见）
        ax.set_xticks(xx); ax.set_xticklabels([])
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_title(ttl, pad=2)
        style_grid(ax, 'y')
        if k == 0:
            from matplotlib.patches import Patch
            _h = [Patch(facecolor=pal[i], edgecolor='none', label=labels[i]) for i in range(5)]
            ax.legend(handles=_h, frameon=False, fontsize=5.2, ncol=2, loc='upper left',
                      handlelength=0.9, handletextpad=0.25, columnspacing=0.6,
                      labelspacing=0.15, borderaxespad=0.2)
            vlo2, vhi2 = float(np.nanmin(vals)), float(np.nanmax(vals))
            sp2 = max(vhi2 - vlo2, abs(vhi2) * 1e-3, 1e-9)
            ax.set_ylim(vlo2 - 0.45 * sp2, vhi2 + 1.30 * sp2)
    save_all(fig, 'figA03a_fleet_structure', 'A03a 1x3 raw values')


def make_A03b():
    """4-17b：EV 渗透率压力（单版）。"""
    df = m_a3.load_a3(A3_ZIP)
    fig, ax = plt.subplots(figsize=(10/2.54, 6/2.54), constrained_layout=True)
    m_a3.panel_c(ax, df, grid_fn=style_grid)
    ax.set_title('')
    save_all(fig, 'figA03b_penetration', 'A03b single panel')

# ---------------- figure A04B ----------------

def make_A04B():
    """4-13：设计空间可行性 + 成本—碳排放权衡（双面板；碳量单位：吨）。"""
    df = load_summary(A4B_ZIP, 'A4B_summary_by_config.csv')
    label_map = {
        'D00_Baseline':'基准', 'D01_LowPV':'低光伏', 'D02_LowWT':'低风电', 'D03_LowRES':'低可再生',
        'D04_HighRES':'高可再生', 'D05_SmallBES':'小BES', 'D06_LargeBES':'大BES', 'D07_HighEV':'高EV',
        'D08_LowRES_SmallBES':'低可再生+小BES', 'D09_HighRES_LargeBES':'高可再生+大BES',
        'D10_PVlow_WThigh':'低光伏+高风电', 'D11_PVhigh_WTlow':'高光伏+低风电',
        'D12_LowRES_LargeBES':'低可再生+大BES', 'D13_HighRES_SmallBES':'高可再生+小BES',
        'D14_SmallBES_HighEV':'小BES+高EV', 'D15_LargeBES_HighEV':'大BES+高EV',
    }
    df['label'] = df['config'].map(label_map).fillna(df['config'])
    if 'CarbonQuota_mean' in df.columns and 'CO2_mean' in df.columns:
        df['carbon_margin'] = df['CarbonQuota_mean'] - df['CO2_mean']
    elif 'CarbonExcess_mean' in df.columns:
        df['carbon_margin'] = -df['CarbonExcess_mean']
    else:
        df['carbon_margin'] = -df['CO2_mean']
    df['carbon_margin'] = df['carbon_margin'] / 1000.0     # kg -> 吨
    df['CO2_t'] = df['CO2_mean'] / 1000.0                  # kg -> 吨
    rank = df.sort_values('carbon_margin', ascending=False).copy()

    def infer_family(c):
        s = str(c)
        if 'HighEV' in s: return '高EV压力'
        if 'BES' in s and any(k in s for k in ['HighRES','LowRES','LowPV','LowWT']): return 'BES重配'
        if any(k in s for k in ['HighRES','LowPV','LowWT','LowRES','HighPV','HighWT']): return '新能源重配'
        return '基准'
    df['family'] = df['config'].map(infer_family)
    fam_col = {'BES重配':COL['orange'], '基准':'#5B84B1', '高EV压力':COL['red'], '新能源重配':'#4C78A8'}

    fig = plt.figure(figsize=(14/2.54, 6/2.54), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, wspace=0.10)

    ax1 = fig.add_subplot(gs[0, 0])
    rank2 = rank.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(rank2))
    colors = [COL['green'] if v >= 0 else COL['red'] for v in rank2['carbon_margin']]
    ax1.barh(y, rank2['carbon_margin'], color=colors, alpha=0.85, edgecolor='white', linewidth=0.5)
    ax1.axvline(0, color='#6F7782', lw=1.0)
    ax1.set_yticks(y, rank2['label'], fontsize=6.8)
    ax1.set_xlabel('碳裕度（吨）')
    ax1.set_title('（a）设计空间碳可行性排序', pad=2)
    for yy, v in zip(y, rank2['carbon_margin']):
        ax1.text(v + (0.02 if v >= 0 else -0.02), yy, f'{v:+.3f}', va='center',
                 ha='left' if v >= 0 else 'right', fontsize=5.8, color='#333333')
    _xs = rank2['carbon_margin']
    _span = max(float(_xs.max() - _xs.min()), 1e-6)
    ax1.set_xlim(float(_xs.min()) - 0.42 * _span, float(_xs.max()) + 0.50 * _span)
    style_grid(ax1, axis='x')

    ax2 = fig.add_subplot(gs[0, 1])
    for fam, sub in df.groupby('family'):
        ax2.scatter(sub['CO2_t'], sub['NetCost_mean'], s=72, color=fam_col.get(fam, COL['gray']),
                    alpha=0.9, label=fam, edgecolors='white', linewidth=0.7, zorder=3)
    ax2.set_xlabel('二氧化碳排放量（吨）')
    ax2.set_ylabel('净运行成本（元）')
    ax2.set_title('（b）设计重配下的成本—碳排放权衡', pad=2)
    _x = df['CO2_t']; _y = df['NetCost_mean']
    _xspan = float(_x.max() - _x.min()); _yspan = float(_y.max() - _y.min())
    ax2.set_xlim(float(_x.min()) - 0.10 * _xspan, float(_x.max()) + 0.10 * _xspan)
    ax2.set_ylim(float(_y.min()) - 0.12 * _yspan, float(_y.max()) + 0.12 * _yspan)
    ax2.legend(frameon=False, loc='upper left', fontsize=6.6, ncol=2, markerscale=0.65,
               handlelength=1.0, handletextpad=0.3, columnspacing=0.6, labelspacing=0.25)
    style_grid(ax2)

    save_all(fig, 'figA04B_selected_ab_v34_1', 'A04B panels a,b (t units)')


# ---------------- figure A05 ----------------

def _a5_frame():
    df = load_summary(A5_ZIP, 'A5_summary_by_config.csv').copy()
    order = ['S0_Full_RPCD','S1_no_R_renewable','S2_no_P_price','S3_no_C_carbon','S4_no_D_deadline']
    return df.set_index('config').loc[order].reset_index()


def make_A05a():
    """4-11a：信号消融——照 unified.m 图3-10 的画法：以完整 RPCD 为基准的「变化量」柱（负向）。"""
    df = _a5_frame()
    ps = df['PaperScore_mean'].to_numpy(dtype=float)
    labels = ['完整', '不含 R', '不含 P', '不含 C', '不含 D']
    colors = [COL['gray'], COL['blue'], COL['orange'], COL['green'], COL['red']]
    dv = ps - ps[0]                       # 相对完整 RPCD 的评分变化（A5 越高越好 → 负值=变差）

    fig, ax = plt.subplots(figsize=(10/2.54, 6.2/2.54), constrained_layout=True)
    x = np.arange(len(df))
    for i, v in enumerate(dv):
        ax.bar(x[i], v, 0.58, color=colors[i], edgecolor='none', zorder=2)
    ax.axhline(0, color='#383838', lw=0.6, zorder=1)

    yv = dv[np.isfinite(dv)]
    ylo, yhi = float(yv.min()), float(yv.max())
    if ylo >= 0:
        ax.set_ylim(0, yhi * 1.28)
    elif yhi <= 0:
        ax.set_ylim(ylo * 1.28, 0)        # 全负：柱子从 0 向下，底部留白
    else:
        sp = yhi - ylo
        ax.set_ylim(ylo - 0.17 * sp, yhi + 0.18 * sp)

    yl = ax.get_ylim(); off = 0.035 * (yl[1] - yl[0])
    for i, v in enumerate(dv):
        if not np.isfinite(v):
            continue
        if v > 0:
            va, yy = 'bottom', v + off
        elif v < 0:
            va, yy = 'top', v - off
        else:
            va, yy = 'top', -off
        ax.text(x[i], yy, f'{v:+.0f}', ha='center', va=va, fontsize=7.5, color='#333333')

    ax.set_xticks(x, labels, fontsize=7.5)
    ax.set_ylabel('综合评分变化量')
    save_all(fig, 'figA05a_signal_ablation_gain', 'A05a signal ablation delta (3-10 style)')


def make_A05b():
    """4-11b：四指标对比（2×2 子图；横轴 5 配置、纵轴原始数值，不归一化）。"""
    df = _a5_frame()
    labels = ['完整', '不含 R', '不含 P', '不含 C', '不含 D']
    specs = [
        ('NetCost_mean', '（a）净成本', '净成本（元）', '{:.0f}'),
        ('CO2_mean', '（b）CO₂ 排放', '二氧化碳排放（吨）', '{:.2f}'),
        ('storage_low_carbon_charge_ratio_mean', '（c）低碳储能信号', '低碳储能充电比例', '{:.2f}'),
        ('PeakGrid_mean', '（d）电网峰值', '电网峰值（千瓦）', '{:.0f}'),
    ]
    bar_colors = [COL['gray'], COL['blue'], COL['orange'], COL['green'], COL['red']]
    x = np.arange(len(df))

    fig = plt.figure(figsize=(14/2.54, 9/2.54), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.02)
    gs = fig.add_gridspec(2, 2)
    for k, (col, title, ylab, fmt) in enumerate(specs):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        vals = df[col].to_numpy(float)
        if col == 'CO2_mean': vals = vals / 1000.0   # kg -> 吨
        ax.bar(x, vals, 0.60, color=bar_colors, edgecolor='none', zorder=2)
        vlo, vhi = float(np.nanmin(vals)), float(np.nanmax(vals))
        span = vhi - vlo if vhi > vlo else abs(vhi) * 0.1 + 1e-9
        # 纵轴截断到数据区间附近，让 3% 量级的差异也能看出来（刻度可见，不会误读）
        lo = 0.0 if vlo - 0.30 * span <= 0 else vlo - 0.30 * span
        ax.set_ylim(lo, vhi + 0.42 * span)
        for i, v in enumerate(vals):
            ax.text(x[i], v + 0.03 * span, fmt.format(v), ha='center', va='bottom', fontsize=6.5)
        ax.set_xticks(x, labels, fontsize=6.8)
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_title(title, pad=2)
        style_grid(ax, 'y')
    save_all(fig, 'figA05b_signal_metrics', 'A05b 2x2 raw four metrics')


# ---------------- figure A06B ----------------

def make_A06B():
    df1 = load_summary(A6B_ZIP, 'A6B1_summary_by_config.csv').copy()
    df1['quota_ratio']=df1['config'].str.extract(r'Q([0-9]p[0-9]+)')[0].str.replace('p','.').astype(float)
    df1['cq_scale']=df1['config'].str.extract(r'CQ([0-9]p[0-9]+)')[0].str.replace('p','.').astype(float)

    fig = plt.figure(figsize=(10/2.54, 6.6/2.54), constrained_layout=True)

    ax = fig.add_subplot(111)
    xs = sorted(df1['cq_scale'].unique())
    ys = sorted(df1['quota_ratio'].unique())
    Z = np.full((len(ys), len(xs)), np.nan, dtype=float)
    for i, yy in enumerate(ys):
        for j, xx in enumerate(xs):
            m = (np.isclose(df1['cq_scale'], xx)) & (np.isclose(df1['quota_ratio'], yy))
            if m.any():
                Z[i, j] = float(df1.loc[m, 'PaperScore_mean'].iloc[0])
    vmin, vmax = float(np.nanmin(Z)), float(np.nanmax(Z))
    im = ax.imshow(Z, cmap='coolwarm', aspect='auto', origin='lower', vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(xs)), [f'{v:.1f}' for v in xs])
    ax.set_yticks(np.arange(len(ys)), [f'{v:.2f}' for v in ys])
    ax.set_xlabel('碳队列缩放'); ax.set_ylabel('碳配额比例')
    for i in range(len(ys)):
        for j in range(len(xs)):
            v = Z[i, j]
            if np.isfinite(v):
                ax.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=6.8,
                        color='white' if (v - vmin) > 0.72 * (vmax - vmin) else 'black')
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label('综合评分')

    save_all(fig, 'figA06B_heatmap_single', 'A06B single heatmap')

# ---------------- README ----------------

def write_readme():
    txt = textwrap.dedent(f'''
    # A-series V34.2 selected plotting package

    This package rebuilds the A-series selected figures in a V34.1-style final-tuning aesthetic.

    ## Retained panels
    - A01: b,c
    - A02: b,c
    - A03: b,c
    - A04: b,f
    - A04B: a,b
    - A05: a,b
    - A06B: a,b (one 3D panel + panel b)
    - A07: a,b

    ## Output structure
    - `outputs/png/`: sharpened high-resolution PNGs for Word insertion
    - `outputs/pdf/`: vector PDF outputs
    - `outputs/svg/`: vector SVG outputs
    - `outputs/preview/`: contact sheet preview

    ## Style rules
    - Font family: {BASE_FONT}
    - Title / axis / legend unified to V34.1-like sizing
    - Slightly stronger lines and axis strokes
    - Light anti-overlap adjustment; no change to selected figure structure
    - Legends moved away from the main data region whenever possible
    ''').strip() + '\n'
    (OUT/'README_A_SERIES_V34_1.md').write_text(txt, encoding='utf-8')
    pfig_io.write_manifest_csv(manifest, OUT/'figure_manifest.csv')

# ---------------- main ----------------

def main():
    make_A01(); make_A02(); make_A03a(); make_A03b(); make_A04B(); make_A05a(); make_A05b(); make_A06B();     make_contact_sheet(sorted(str(p) for p in PNG_DIR.glob('*.png')), PREVIEW_DIR/'A_series_v34_1_selected_contact_sheet.png', ncols=2, title='A-series V34.2 selected preview')
    write_readme()
    # copy this script into package code dir

if __name__ == '__main__':
    main()