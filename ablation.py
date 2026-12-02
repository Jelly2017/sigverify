# -*- coding: utf-8 -*-
"""消融实验：top-k（1/2/3/5）、投影维度（32/64/128）、margin（0.2/0.5/0.8）

与主流程共用同一批配对文件、同一个 5 折书写人切分、同一个随机种子，
每次只改一个旋钮，其余不动。顺带导出主配置（64 维 / margin 0.8 / top-3）的
逐样本分数，供误差分析取判错样本。

用法：python ablation.py          → results/ablation.csv + results/score_dump.csv

为什么分成"基准 + 只拧一个旋钮"的写法：同时改两个旋钮就分不清改善来自哪一个。
表 4 里每行的差异都能归到单一因素，读者才能判断哪个设计决策真的有用。
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

from config import WORK, RES, N_FOLDS, SEED, EPOCHS, BATCH, LR, WD, IMP_K, ALPHA

DEV = torch.device("cpu")

# (标签, 维度, margin, 要评估的 k)
CONFIGS = [                       # 基准 = 最终配置（64 维 / margin 0.8 / top-3），每次只拧一个旋钮
    ("dim64_m0.8", 64, 0.8, (1, 2, 3, 5)),   # top-k 扫描
    ("dim32_m0.8", 32, 0.8, (3,)),           # 投影维度
    ("dim128_m0.8", 128, 0.8, (3,)),
    ("dim64_m0.2", 64, 0.2, (3,)),           # 负对边界
    ("dim64_m0.5", 64, 0.5, (3,)),
]
# 基准行同时承担两件事：出 top-k 曲线，以及导出 score_dump.csv 给误差分析用。
# 因此它需要扫 4 个 k，其余四行只看主配置的 k=3，省掉四分之三的训练时间。


def load_all():
    """读特征、图像表、折号，口径与 train_eval.load_all 完全一致。"""
    z = np.load(WORK / "features.npz", allow_pickle=True)
    feats = z["feats"].astype(np.float32)
    idx = {n: i for i, n in enumerate(z["filenames"])}
    df = pd.read_csv(WORK / "images.csv")
    folds = pd.read_csv(WORK / "folds.csv")
    fold_of = dict(zip(folds.writer, folds.fold))
    return feats, idx, df, fold_of


class Head(nn.Module):
    """与主流程同结构的投影头，唯一区别是输出维度可配置（32/64/128 要能扫）。"""

    def __init__(self, d_in, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(0.4), nn.Linear(256, dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)     # L2 归一化 → 内积即余弦


def train_head(feats, idx, pairs, seed, dim, margin):
    """训练一个投影头。margin 作为参数传入，这样同一份代码能跑三个 margin。

    损失与主流程逐字一致：正对 (1-s)^2，负对 relu(s-margin)^2。
    """
    torch.manual_seed(seed)
    head = Head(feats.shape[1], dim).to(DEV)
    opt = torch.optim.Adam(head.parameters(), LR, weight_decay=WD)
    # 整折配对的特征一次索引成常量张量，训练循环里只剩矩阵乘法
    xa = torch.tensor(np.stack([feats[idx[p]] for p in pairs["a"]]))
    xb = torch.tensor(np.stack([feats[idx[p]] for p in pairs["b"]]))
    y = torch.tensor(pairs["label"].astype(np.float32).to_numpy())
    n = len(pairs)
    head.train()
    for _ in range(EPOCHS):
        perm = torch.randperm(n)                   # 每轮打乱，避免 BN 吃到成组的同类样本
        for i in range(0, n, BATCH):
            j = perm[i:i + BATCH]
            if len(j) < 2:
                continue                           # BatchNorm 不接受单样本批次
            a, b = head(xa[j]), head(xb[j])
            s = (a * b).sum(1)                     # 余弦相似度
            yy = y[j]
            loss = (yy * (1 - s).pow(2) + (1 - yy) * F.relu(s - margin).pow(2)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    return head


@torch.no_grad()
def embed(model, feats, files, idx):
    """文件名列表 → 向量矩阵。model 传 nn.Identity() 即原始 768 维。"""
    x = torch.tensor(np.stack([feats[idx[f]] for f in files]))
    return model(x).numpy()


def score_group(vals_g, vals_i, topk):
    """留一 + top-k 平均。这里 topk 是变量（要扫 1/2/3/5），所以不做默认值。"""
    G = np.stack(vals_g)
    # 留一：正样本查询图不进自己的参考集，避免"自己跟自己比"的虚高分数
    pos = [np.sort(np.delete(G, i, axis=0) @ G[i])[-min(topk, len(G) - 1):].mean()
           for i in range(len(G))]
    neg = [np.sort(G @ v)[-min(topk, len(G)):].mean() for v in vals_i]
    return np.array(pos), np.array(neg)


def eer_point(scores, labels):
    """EER：ROC 上 |FAR-FRR| 最小的点，(FAR+FRR)/2。"""
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return (fpr[i] + fnr[i]) / 2


def frr_at(scores, labels, target_far):
    """FAR 不超过 target_far 时能达到的最低 FRR。"""
    fpr, tpr, _ = roc_curve(labels, scores)
    ok = np.where(fpr <= target_far)[0]
    return float(1 - tpr[ok[-1]])


# 原始 768 维分数在五折里被反复用到（每个 config、每个 k 都要一次），
# 全局缓存一份，避免十几次重复前向
_RAW = {}


def raw_rows(files_g, files_i):
    """原始 768 维特征按文件名切片（只做一次全量前向，之后纯 numpy 索引）。"""
    M, P = _RAW["M"], _RAW["P"]
    return M[[P[f] for f in files_g]], M[[P[f] for f in files_i]]


def evaluate_fold(feats, idx, df, fold_of, model, fold, ks, dump=None):
    """只评估第 fold 折（测试书写人全部未参与训练），返回 {k: [scores, labels]}。

    dump 不为空时，把 k=3 的逐样本分数追加进去（正样本一行、负样本一行）。
    误差分析就是从这份 dump 里挑分数接近阈值的样本看的。
    """
    # 第一次调用时把全体 768 维特征算出来缓存：Identity 前向没参数，结果完全可复用
    if not _RAW:
        files = list(df.filename)
        _RAW["M"] = embed(nn.Identity(), feats, files, idx)
        _RAW["P"] = {f: i for i, f in enumerate(files)}
    pool = {kk: [[], []] for kk in ks}
    te_w = sorted(w for w, f in fold_of.items() if f == fold)
    for w in te_w:
        sub = df[(df.writer == w) & (df.label == 1)]
        if len(sub) < 2:
            continue                                    # 真迹不足 2 张无法留一
        lib = df.loc[df.writer == w, "lib"].iloc[0]
        gj = list(sub.filename)
        if lib == "chisig":
            # ChiSig 无临摹件：负样本取同名不同编号的真迹（最难的一档）
            cand = df[(df.content.isin(sub.content)) &
                      (df.writer != w) & (df.label == 1)].filename
        else:
            cand = df[(df.writer == w) & (df.label == 0)].filename
        imp = list(cand)
        if not imp:
            continue
        rng = np.random.RandomState(SEED + w)
        if len(imp) > IMP_K:                                  # 固定负样本预算，与留档张数解耦
            imp = list(rng.choice(imp, IMP_K, replace=False))
        vel = embed(model, feats, gj, idx)                    # 训练后（或 Identity）的向量
        vei = embed(model, feats, imp, idx)
        vl, vi = raw_rows(gj, imp)                            # 原始 768 维只算一次，后续切片复用
        for kk in ks:
            p, n = score_group(vel, vei, kk)                  # 投影头那一路
            pr, nr = score_group(vl, vi, kk)                  # 原始 768 维那一路
            p = (1 - ALPHA) * pr + ALPHA * p                 # 与主实验同口径：原始余弦 + 投影头余弦
            n = (1 - ALPHA) * nr + ALPHA * n
            pool[kk][0].append(np.concatenate([p, n]))
            pool[kk][1].append(np.concatenate([np.ones(len(p)), np.zeros(len(n))]))
            if dump is not None and kk == 3:                  # 只导主配置 k=3 的分数
                for f, s in zip(gj, p):
                    dump.append({"fold": fold, "writer": w, "lib": lib, "kind": "genuine",
                                 "filename": f, "score": float(s)})
                for f, s in zip(imp, n):
                    dump.append({"fold": fold, "writer": w, "lib": lib, "kind": "impostor",
                                 "filename": f, "score": float(s)})
    return pool


def main():
    t0 = time.time()
    feats, idx, df, fold_of = load_all()
    fold_pairs = {k: pd.read_csv(WORK / f"pairs_fold{k}.csv") for k in range(N_FOLDS)}
    rows = []

    # ---- 基线：不训练，直接用 768 维特征打分（top-k 也扫一遍）
    # 这条线回答"冻结特征本身有多强"，也是判断投影头到底有没有价值的参照系
    raw_pool = {kk: [[], []] for kk in (1, 2, 3, 5)}
    for k in range(N_FOLDS):
        res = evaluate_fold(feats, idx, df, fold_of, nn.Identity(), k, (1, 2, 3, 5))
        for kk in raw_pool:
            raw_pool[kk][0].extend(res[kk][0])
            raw_pool[kk][1].extend(res[kk][1])
    for kk in raw_pool:
        s = np.concatenate(raw_pool[kk][0])
        y = np.concatenate(raw_pool[kk][1])
        rows.append({"method": "raw", "config": "no_training", "dim": 768, "margin": "",
                     "k": kk, "EER": round(float(eer_point(s, y)) * 100, 2),
                     "AUC": round(float(roc_auc_score(y, s)), 3),
                     "FRR@FAR1%": round(frr_at(s, y, 0.01) * 100, 1),
                     "FRR@FAR5%": round(frr_at(s, y, 0.05) * 100, 1)})
    print(f"raw 完成，用时 {time.time() - t0:.0f}s", flush=True)

    dump = []
    for name, dim, margin, ks in CONFIGS:
        t1 = time.time()
        # 每个 config 都要重新训五折（维度或 margin 变了），所以这里套一层按折的循环
        pool = {kk: [[], []] for kk in ks}
        for k in range(N_FOLDS):
            head = train_head(feats, idx, fold_pairs[k], SEED + k, dim, margin)
            res = evaluate_fold(feats, idx, df, fold_of, head, k, ks,
                                dump=dump if name == "dim64_m0.8" else None)
            for kk in ks:
                pool[kk][0].extend(res[kk][0])
                pool[kk][1].extend(res[kk][1])
        for kk in ks:
            s = np.concatenate(pool[kk][0])
            y = np.concatenate(pool[kk][1])
            rows.append({"method": "head", "config": name, "dim": dim, "margin": margin,
                         "k": kk, "EER": round(float(eer_point(s, y)) * 100, 2),
                         "AUC": round(float(roc_auc_score(y, s)), 3),
                         "FRR@FAR1%": round(frr_at(s, y, 0.01) * 100, 1),
                         "FRR@FAR5%": round(frr_at(s, y, 0.05) * 100, 1)})
        print(f"{name} 完成，用时 {time.time() - t1:.0f}s", flush=True)
        # 每个 config 跑完就落一次盘：中途被打断也不至于全丢（五个 config 约半小时）
        RES.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(RES / "ablation.csv", index=False, encoding="utf-8")

    RES.mkdir(exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "ablation.csv", index=False, encoding="utf-8")
    if dump:
        # 12,702 行：11,862 真 + 840 伪，是图 12 与误差分析的原料
        pd.DataFrame(dump).to_csv(RES / "score_dump.csv", index=False, encoding="utf-8")
    print("\n" + out.to_string(index=False))
    print(f"\n总用时 {(time.time() - t0) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
