# -*- coding: utf-8 -*-
"""第 3 步（可选）：把 results/ 里的指标画成三张图。

    python make_figures.py          # 主结果
    python make_figures.py posforge # 消融结果

图内不写标题、不写结论，标题与解读交给 README / 论文；统一用一套克制的配色。

代码一边是"读结果 → 画图"，不重算任何指标：图与 results/*.json 永远一致。
图里的数字全部来自 results 目录，改论文数字后重跑这一步即可同步。
"""

import json
import sys

import matplotlib
matplotlib.use("Agg")          # 无窗口后端：不需要显示器也能出图（服务器/脚本里跑）
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIG, RES

SUF = "" if len(sys.argv) <= 1 else "_" + sys.argv[1]

# 全局样式：正文字体 9 磅、去掉上/右边框、刻度朝内、300 dpi，都是为了塞进双栏排版
plt.rcParams.update({
    "font.family": ["Times New Roman", "SimSun"],
    "font.size": 9,
    "axes.unicode_minus": False,     # 负号用 ASCII，避免中文字体缺字形显示成方块
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",         # 裁掉多余白边，插图时不用再手动裁
    "savefig.pad_inches": 0.02,
})

# 配色：主线条用深墨蓝，辅助用灰蓝，强调（融合）用暖橙。三色对比够，又不刺眼
INK, DG, MG = "#23303F", "#4A5B70", "#8A9AAD"
ACC, SKY, WARM = "#2E5EA6", "#8FB3D3", "#C06B3E"
# 三种打分方式在图例里的显示名（代码里用键，图里用中文）
NAME = {"raw_top3": "原始 768 维（不训练）", "head_top3": "投影 64 维（仅训练）",
        "blend_top3": "融合打分（本文）"}
LIB = {"chsig": "CHSig", "cedar": "CEDAR", "chisig": "ChiSig"}
W = 6.3      # 画布基准宽度（英寸），各图在此基础上按栏目宽度缩放


def fig_roc():
    """图 5：三条 ROC + 对角线。AUC 直接写进图例，省掉正文重复列数。"""
    z = np.load(RES / f"roc{SUF}.npz")
    summ = json.load(open(RES / f"summary{SUF}.json", encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(W * 0.72, 2.7))
    for m, c in (("raw_top3", MG), ("head_top3", ACC), ("blend_top3", WARM)):
        # fpr/tpr 是 eer_point 里 roc_curve 的原始输出，不重新排序，保证与 json 同源
        ax.plot(z[f"{m}_fpr"], z[f"{m}_tpr"], color=c, lw=1.2,
                label=f"{NAME[m]}（AUC {summ[m]['AUC']:.3f}）")
    # 随机猜测的对角线：让读者一眼看出曲线离开"瞎猜"有多远
    ax.plot([0, 1], [0, 1], ls=":", color=MG, lw=0.7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("误接受率 FAR")
    ax.set_ylabel("真迹接受率（1 − FRR）")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"roc{SUF}.png")
    plt.close(fig)


def fig_by_lib():
    """三库分组柱：每组三根柱对应三种打分方式，柱顶标 EER 数值。"""
    summ = json.load(open(RES / f"summary{SUF}.json", encoding="utf-8"))
    libs = list(summ["head_top3"]["by_lib"])     # 用任一种方法的键取库名即可
    x = np.arange(len(libs))
    fig, ax = plt.subplots(figsize=(W, 2.4))
    # 三根柱左右各偏 0.26，宽度 0.24，刚好不重叠也不留大缝
    for k, (m, c, off) in enumerate((("raw_top3", SKY, -0.26), ("head_top3", ACC, 0.0), ("blend_top3", WARM, 0.26))):
        v = [summ[m]["by_lib"][lb]["EER"] for lb in libs]
        ax.bar(x + off, v, width=0.24, color=c, edgecolor=INK, linewidth=0.4,
               label=NAME[m])
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi + 0.6, f"{vi:.1f}", ha="center", fontsize=7.5, color=DG)
    ax.set_xticks(x)
    ax.set_xticklabels([LIB.get(lb, lb) for lb in libs])
    ax.set_ylabel("EER / %")
    # 上限留 42% 抬头空间，避免数值标签压到图例
    ax.set_ylim(0, max(summ[m]["by_lib"][lb]["EER"] for m in ("raw_top3", "head_top3", "blend_top3")
                      for lb in libs) * 1.42)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=7.2,
              frameon=False, columnspacing=1.2, handlelength=1.4)
    fig.tight_layout()
    fig.savefig(FIG / f"by_lib{SUF}.png")
    plt.close(fig)


def fig_fold():
    """每折 EER 折线 + 均值虚线：看五折之间抖不抖（±1.6 个点）。"""
    pf = pd.read_csv(RES / f"per_fold{SUF}.csv")
    fig, ax = plt.subplots(figsize=(W * 0.8, 2.3))
    # 只画原始与融合两条：中间那条（仅投影头）在主图里已出现，这里省掉避免拥挤
    for m, c, mk in (("raw_top3", MG, "o"), ("blend_top3", WARM, "s")):
        d = pf[pf.method == m].sort_values("fold")
        ax.plot(d.fold, d.EER * 100, marker=mk, ms=3.6, lw=1.0, color=c, label=NAME[m])
        # 均值参考线用同色虚线，读者不用回头查表
        ax.axhline(d.EER.mean() * 100, color=c, ls="--", lw=0.7, alpha=0.6)
    ax.set_xticks(sorted(pf.fold.unique()))     # 每折都标刻度，不省略
    ax.set_xlabel("折号（书写人分组，测试人未参与训练）")
    ax.set_ylabel("EER / %")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / f"per_fold{SUF}.png")
    plt.close(fig)


def fig_ab_topk():
    """top-k 扫描：k=1/2/3/5 时两条线的 EER，标出每个点。"""
    ab = pd.read_csv(RES / "ablation.csv")
    raw = ab[(ab.method == "raw")].sort_values("k")                       # 不训练基线
    head = ab[(ab.config == "dim64_m0.8") & (ab.method == "head")].sort_values("k")   # 主配置
    fig, ax = plt.subplots(figsize=(W * 0.78, 2.4))
    ks = sorted(set(raw.k))            # 两条线的 k 集合必须一致，否则 x 轴对不齐
    x = np.arange(len(ks))
    ax.plot(x, raw.set_index("k").loc[ks, "EER"], marker="o", ms=4, lw=1.0,
            color=MG, label="原始 768 维（不训练）")
    ax.plot(x, head.set_index("k").loc[ks, "EER"], marker="s", ms=4, lw=1.2,
            color=ACC, label="融合打分（α = 0.6）")
    # 数值标签各标各的颜色，避免看错线；y 方向 +0.18 防止压线
    for xi, vi in zip(x, raw.set_index("k").loc[ks, "EER"]):
        ax.text(xi, vi + 0.18, f"{vi:.1f}", ha="center", va="bottom", fontsize=7.5, color=MG)
    for xi, vi in zip(x, head.set_index("k").loc[ks, "EER"]):
        ax.text(xi, vi + 0.18, f"{vi:.1f}", ha="center", va="bottom", fontsize=7.5, color=ACC)
    ax.set_xticks(x); ax.set_xticklabels([f"top-{k}" for k in ks])
    ax.set_xlabel("参考集取最像的 k 张")
    ax.set_ylabel("EER / %")
    # 纵轴按实际数据范围收紧，柱子之间的 1~2 个点的差别才看得出来
    ax.set_ylim(min(head.EER.min(), raw.EER.min()) - 1.0,
                max(raw.EER.max(), head.EER.max()) + 1.2)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "ablation_topk.png")
    plt.close(fig)


def _ab_bar(ax, xs, vals, labels, base=None):
    """消融柱状图公用画法：柱 + 数值标签 + 可选的"不训练"基线虚线。"""
    ax.bar(xs, vals, width=0.55, color=ACC, edgecolor=INK, linewidth=0.4)
    for xi, vi in zip(xs, vals):
        ax.text(xi, vi + 0.5, f"{vi:.1f}", ha="center", fontsize=7.5, color=DG)
    if base is not None:
        # 基线画成横线而不是另一根柱：读者看的是"柱比线低多少"，不是两根柱比高低
        ax.axhline(base, color=MG, ls="--", lw=0.8, alpha=0.8)
        ax.text(xs[-1] + 0.15, base, f"不训练 {base:.1f}", fontsize=7.5, color=MG,
                ha="left", va="center")
    ax.set_xticks(xs); ax.set_xticklabels(labels)
    ax.set_ylabel("EER / %")


def fig_ab_dim():
    """投影维度 32/64/128：三根柱都贴着基线，说明 64 维不是瓶颈。"""
    ab = pd.read_csv(RES / "ablation.csv")
    raw = ab[(ab.method == "raw") & (ab.k == 3)].EER.iloc[0]      # 取不训练的 k=3 作为参照
    d = ab[(ab.method == "head") & (ab.k == 3) & (ab.margin == 0.8) &
           (ab.config.str.startswith("dim"))]
    d = d.sort_values("dim")
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.4))
    _ab_bar(ax, np.arange(len(d)), d.EER.values, [f"{int(v)} 维" for v in d.dim], base=raw)
    ax.set_xlabel("投影头输出维度")
    ax.set_ylim(0, max(d.EER.max(), raw) * 1.18)      # 基线也纳入上限，虚线不出框
    fig.tight_layout()
    fig.savefig(FIG / "ablation_dim.png")
    plt.close(fig)


def fig_ab_margin():
    """margin 0.2/0.5/0.8 + 基线：这张图是全篇单项改善最大的一组。"""
    ab = pd.read_csv(RES / "ablation.csv")
    raw = ab[(ab.method == "raw") & (ab.k == 3)].EER.iloc[0]
    d = ab[(ab.method == "head") & (ab.k == 3) & (ab.config.str.startswith("dim64_m"))]
    d = d.sort_values("margin")          # 三档 margin 按升序排，横轴才是 0.2 → 0.5 → 0.8
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.4))
    _ab_bar(ax, np.arange(len(d)), d.EER.values, [f"m = {v}" for v in d.margin], base=raw)
    ax.set_xlabel("对比损失的负对边界 m")
    ax.set_ylim(0, max(d.EER.max(), raw) * 1.18)
    fig.tight_layout()
    fig.savefig(FIG / "ablation_margin.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    # 三张主图只依赖 summary/roc/per_fold，必须能画；三张消融图依赖 ablation.csv，缺了就跳过
    for f in (fig_roc, fig_by_lib, fig_fold):
        f()
        print("ok", f.__name__)
    if (RES / "ablation.csv").exists():
        for f in (fig_ab_topk, fig_ab_dim, fig_ab_margin):
            f()
            print("ok", f.__name__)
    print("->", FIG)
