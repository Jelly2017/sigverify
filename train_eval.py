# -*- coding: utf-8 -*-
"""第 2 步：训练投影头 → 留一参考 + top-3 打分 → EER（主流程）

一条流程同时产出三种打分方式，方便横向比较：
  raw_top3    不训练，直接用冻结的 768 维特征打分（基线）
  head_top3   只用训练后的 64 维投影特征打分
  blend_top3  两路分数按 (1-α)·原始 + α·投影 融合（主配置，α = 0.6）

口径要点：
  * 5 折按书写人切分，测试书写人完全不参与训练；没有额外验证集，
    超参（margin、α）在同一批测试折上选定，数字略偏乐观
  * 评估正样本用留一法（真迹轮流当查询），负样本每位书写人固定 IMP_K = 5 条
  * 只用 1 个种子 × 5 折，稳定性用"每折均值 ± 标准差"表示
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

from config import (WORK, RES, N_FOLDS, TOPK, MARGIN, DIM, EPOCHS, BATCH, LR, WD,
                     SEED, IMP_K, ALPHA)
# 环境变量开关：NO_CROSS=1 时训练里去掉异人负对，用于对照实验
NO_CROSS = bool(int(__import__("os").environ.get("NO_CROSS", "0")))

DEV = torch.device("cpu")          # 本机 torch 为 CPU 版，显式指定避免设备不一致

# 命令行：python train_eval.py [tag]  → 读 pairs_{tag}_fold*.csv、写 summary_{tag}.json
# 不传参数就是主实验，文件名不带后缀
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
SUF = "" if TAG == "" else "_" + TAG


# ---------------------------------------------------------------- 数据
def load_all():
    """读合并特征、图像总表与折划分，返回特征矩阵 + 文件名索引 + 表 + 折号映射。"""
    z = np.load(WORK / "features.npz", allow_pickle=True)
    feats = z["feats"].astype(np.float32)
    idx = {n: i for i, n in enumerate(z["filenames"])}   # 文件名 → 特征行号
    df = pd.read_csv(WORK / "images.csv")
    folds = pd.read_csv(WORK / "folds.csv")
    fold_of = dict(zip(folds.writer, folds.fold))        # 书写人 → 折号
    return feats, idx, df, fold_of


# ---------------------------------------------------------------- 模型
class Head(nn.Module):
    """768 → 256 → 64，输出 L2 归一化特征（余弦相似度 = 内积）。

    只有这一层是可训练的（约 20 万参数）；主干 ResNet18 全程冻结，
    所以 5 折 × 训练只要几分钟，还能在 CPU 上跑。
    中间那层 BN 在这里不起正则作用，主要是把 768 维特征的尺度拉到同一量级，
    否则不同库的扫描件亮度差异会直接变成相似度的偏置。
    """

    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(0.4), nn.Linear(256, DIM),
        )

    def forward(self, x):
        # 输出做 L2 归一化后，两个向量的点积就是余弦相似度，打分阶段不必再算范数
        return F.normalize(self.net(x), dim=1)


def train_head(feats, idx, pairs, seed):
    """在一折的配对表上训练投影头。配对表每行是 (a, b, label)，label=1 同人。"""
    torch.manual_seed(seed)
    head = Head(feats.shape[1]).to(DEV)
    opt = torch.optim.Adam(head.parameters(), LR, weight_decay=WD)
    # 先把整折配对的特征全部索引出来做成常量张量：768 维 × 11 万条约 340 MB，
    # 但只需要做一次，训练循环里就只剩矩阵乘法，比每条现查快得多
    xa = torch.tensor(np.stack([feats[idx[p]] for p in pairs["a"]])
                      )
    xb = torch.tensor(np.stack([feats[idx[p]] for p in pairs["b"]]))
    y = torch.tensor(pairs["label"].astype(np.float32).to_numpy())
    n = len(pairs)
    head.train()
    for ep in range(EPOCHS):
        # 每轮重新打乱顺序，避免同一批配对总是相邻出现（BN 的批统计会偏）
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            j = perm[i:i + BATCH]
            if len(j) < 2:
                continue                                     # BatchNorm 不接受单样本批次
            a, b = head(xa[j]), head(xb[j])
            s = (a * b).sum(1)                                   # 余弦相似度
            yy = y[j]
            # 正对往 1 拉（平方损失），负对推到 margin 之外才不罚：
            # 正对项 (1-s)^2；负对项 relu(s-m)^2，s < m 时梯度为 0，负对不再被逼更远
            loss = (yy * (1 - s).pow(2) + (1 - yy) * F.relu(s - MARGIN).pow(2)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval()                                              # 关掉 Dropout、冻结 BN 统计
    return head


@torch.no_grad()
def embed(head, feats, files, idx):
    """把一批文件名映射成向量。传 nn.Identity() 就是原始 768 维，传 head 就是 64 维。"""
    x = torch.tensor(np.stack([feats[idx[f]] for f in files]))
    return head(x).numpy()


# ---------------------------------------------------------------- 打分
def score_group(vals_g, vals_i, topk=TOPK):
    """留一参考：真迹轮流当查询，其余为模板；伪造用全部真迹当模板。top-k 平均。

    正样本：每个人手里有 m 张真迹，取 1 张当查询、剩下 m-1 张当参考集，
            轮流一遍就有 m 条正样本分数，且查询图从未出现在自己的参考集里。
    负样本：伪造件 / 异人真迹对全部 m 张真迹打分。
    top-k 取相似度最高的几张求平均：比 max 稳（不被一张潦草真迹带偏），
    比全平均高（不被低质量扫描件压低）。
    """
    G = np.stack(vals_g)                     # 该人的参考集，(m, d)
    pos = []
    for i in range(len(G)):
        cos = np.delete(G, i, axis=0) @ G[i]   # 留一：去掉自己再和查询算内积
        pos.append(np.sort(cos)[-min(topk, len(cos)):].mean())
    neg = [np.sort(G @ v)[-min(topk, len(G)):].mean() for v in vals_i]
    return np.array(pos), np.array(neg)


# ---------------------------------------------------------------- 指标
def eer_point(scores, labels):
    """EER：在 ROC 上找 FAR 与 FRR 最接近的点，取两者均值。

    返回 (EER, FAR, FRR, fpr, tpr)；后两项供画 ROC 曲线用。
    注意 EER 是"全局等错误率"，负样本条数与正样本不等不影响它，因为它按各自的比例算。
    """
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))   # |FAR - FRR| 最小的那个阈值点
    return (fpr[i] + fnr[i]) / 2, fpr[i], fnr[i], fpr, tpr


def frr_at(scores, labels, target_far):
    """固定误接受率（1% 或 5%）时的误拒绝率，业务上更关心的口径。"""
    fpr, tpr, _ = roc_curve(labels, scores)
    ok = np.where(fpr <= target_far)[0]        # 所有满足 FAR 上限的阈值
    return float(1 - tpr[ok[-1]])              # 取其中 FAR 最大的那个（最宽松）


# ---------------------------------------------------------------- 主流程
def main():
    t_all = time.time()
    feats, idx, df, fold_of = load_all()
    RES.mkdir(exist_ok=True)
    # NO_CROSS 模式下输出文件加 _nocross，避免覆盖主结果
    OSUF = SUF + ("_nocross" if NO_CROSS else "")
    print(f"数据：{len(df):,} 张图 / {df.writer.nunique()} 个书写人 / "
          f"{df.groupby(['writer','content']).ngroups:,} 个身份-内容组")

    # pool 累计五折的分数，最后合并算全局 EER；pool_lib 按库再存一份，用于分库指标
    pool = {m: ([], []) for m in ("raw_top3", "head_top3", "blend_top3")}
    pool_lib = {m: {} for m in ("raw_top3", "head_top3", "blend_top3")}     # 按库拆分，用于诊断
    per_fold = []

    for k in range(N_FOLDS):
        t0 = time.time()
        pairs = pd.read_csv(WORK / f"pairs{SUF}_fold{k}.csv")
        if NO_CROSS:                                         # 消融：训练里去掉异人负对
            pairs = pairs[pairs.kind != "cross"]
        # 训练书写人 = 折号不等于 k 的人；测试书写人是本折的人，顺序固定便于复现
        tr_w = set(folds_w for folds_w, f in fold_of.items() if f != k)
        te_w = sorted(w for w, f in fold_of.items() if f == k)

        # 每折换种子（SEED + k），五折之间相当于独立初始化，抖动才看得出来
        head = train_head(feats, idx, pairs, SEED + k)
        print(f"fold{k}: 训练 {len(pairs):,} 对，用时 {time.time() - t0:.0f}s，"
              f"开始评估 {len(te_w)} 位书写人")

        chunks = []
        for w in te_w:
            lib_w = df.loc[df.writer == w, "lib"].iloc[0]
            sub = df[(df.writer == w) & (df.label == 1)]
            if len(sub) < 2:
                continue                                     # 真迹不足 2 张无法留一
            gj = list(sub.filename)
            if lib_w == "chisig":
                # ChiSig 没有临摹件：负样本取"别人写的、名字属于此人名下"的真迹，
                # 也就是报告里说的"同名不同人"，这是真实业务里最难的一档
                imp = list(df[(df.content.isin(sub.content)) &
                              (df.writer != w) & (df.label == 1)].filename)
            else:
                # CHSig / CEDAR 有熟练临摹件，直接用该人的伪造图当负样本
                imp = list(df[(df.writer == w) & (df.label == 0)].filename)
            if not imp:
                continue
            # 按书写人固定抽 5 条：不随留档张数或姓名数量变化，跨库、跨实验才可比
            rng = np.random.RandomState(SEED + w)
            if len(imp) > IMP_K:                             # 固定负样本预算，不随留档张数膨胀
                imp = list(rng.choice(imp, IMP_K, replace=False))
            # 同一批查询 / 负样本，分别在原始 768 维与投影 64 维上打一次分
            pr, nr = score_group(embed(nn.Identity(), feats, gj, idx),
                                 embed(nn.Identity(), feats, imp, idx))
            ph, nh = score_group(embed(head, feats, gj, idx),
                                 embed(head, feats, imp, idx))
            chunks.append((lib_w, pr, nr, ph, nh))

        # 三种打分方式逐人算完再整体合并（不是先算三套 EER 再平均）
        for label_name in ("raw_top3", "head_top3", "blend_top3"):
            sc, y, sc_lib, y_lib = [], [], {}, {}
            for lib_w, pr, nr, ph, nh in chunks:
                if label_name == "raw_top3":
                    p, n = pr, nr
                elif label_name == "head_top3":
                    p, n = ph, nh
                else:
                    # 0.4 : 0.6 融合。原始维保留投影头压掉的笔压细节，
                    # 投影维负责拉开整体距离，两者错误不完全重叠
                    p = (1 - ALPHA) * pr + ALPHA * ph
                    n = (1 - ALPHA) * nr + ALPHA * nh
                sc.append(np.concatenate([p, n]))
                y.append(np.concatenate([np.ones(len(p)), np.zeros(len(n))]))
                sc_lib.setdefault(lib_w, []).append(np.concatenate([p, n]))
                y_lib.setdefault(lib_w, []).append(
                    np.concatenate([np.ones(len(p)), np.zeros(len(n))]))
            for lb in sc_lib:                                # 同一折内按库累加
                pool_lib[label_name].setdefault(lb, ([], []))
                pool_lib[label_name][lb][0].append(np.concatenate(sc_lib[lb]))
                pool_lib[label_name][lb][1].append(np.concatenate(y_lib[lb]))
            sc, y = np.concatenate(sc), np.concatenate(y)
            e, fa, fr, fpr, tpr = eer_point(sc, y)
            pool[label_name][0].append(sc); pool[label_name][1].append(y)
            per_fold.append({"fold": k, "method": label_name, "EER": round(e, 4),
                             "FAR": round(fa, 4), "FRR": round(fr, 4),
                             "AUC": round(float(roc_auc_score(y, sc)), 4),
                             "n_pos": int(y.sum()), "n_neg": int((1 - y).sum())})

    # ---- 五折合并：先拼分数再算指标，等价于把 5 个测试折当成一个大测试集 ----
    summary, curves = {}, {}
    for m, (s, y) in pool.items():
        s, y = np.concatenate(s), np.concatenate(y)
        e, fa, fr, fpr, tpr = eer_point(s, y)
        summary[m] = {"EER": round(float(e) * 100, 2),
                      "AUC": round(float(roc_auc_score(y, s)), 3),
                      "FRR@FAR1%": round(frr_at(s, y, 0.01) * 100, 1),
                      "FRR@FAR5%": round(frr_at(s, y, 0.05) * 100, 1),
                      "n_pos": int(y.sum()), "n_neg": int((1 - y).sum())}
        curves[m] = (fpr, tpr, roc_auc_score(y, s))
        by_lib = {}
        for lb, (sl, yl) in pool_lib[m].items():
            s2, y2 = np.concatenate(sl), np.concatenate(yl)
            # 分库单独算 ROC：三库难度差一个数量级，混在一起算会被样本最多的 ChiSig 主导
            by_lib[lb] = {"EER": round(float(eer_point(s2, y2)[0]) * 100, 2),
                          "AUC": round(float(roc_auc_score(y2, s2)), 3),
                          "n_pos": int(y2.sum()), "n_neg": int((1 - y2).sum())}
        summary[m]["by_lib"] = by_lib

    # ---- 落盘：每折表、汇总 json、ROC 坐标 ----
    pf = pd.DataFrame(per_fold)
    pf.to_csv(RES / f"per_fold{OSUF}.csv", index=False, encoding="utf-8")
    # 每折 EER 的均值与标准差：mean/std 是在小数上算的，乘 100 转成百分数再取两位
    fold_mean = pf.groupby("method").EER.agg(["mean", "std"]).mul(100).round(2)
    for m in summary:
        summary[m]["EER_fold_mean"] = float(fold_mean.loc[m, "mean"])
        summary[m]["EER_fold_std"] = float(fold_mean.loc[m, "std"])

    json.dump(summary, open(RES / f"summary{OSUF}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    np.savez_compressed(RES / f"roc{OSUF}.npz",
                        **{f"{m}_fpr": c[0] for m, c in curves.items()},
                        **{f"{m}_tpr": c[1] for m, c in curves.items()})
    print("\n=== 主结果 ===")
    for m, d in summary.items():
        print(f"{m:10s} global EER {d['EER']:5.2f}%  AUC {d['AUC']:.3f}  "
              f"每折 {d['EER_fold_mean']:.1f}±{d['EER_fold_std']:.1f}%  "
              f"FRR@FAR1% {d['FRR@FAR1%']:.1f}%  FRR@FAR5% {d['FRR@FAR5%']:.1f}%")
        for lb, v in d["by_lib"].items():
            print(f"    └ {lb:7s} EER {v['EER']:5.2f}%  AUC {v['AUC']:.3f}  "
                  f"(pos {v['n_pos']} / neg {v['n_neg']})")

    print(f"\n总用时 {(time.time() - t_all) / 60:.1f} 分钟，结果写入 {RES}")


if __name__ == "__main__":
    main()
