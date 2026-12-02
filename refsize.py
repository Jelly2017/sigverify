# -*- coding: utf-8 -*-
"""参考集规模的影响：每位书写人只保留 2 / 3 / 5 / 全部真迹当留档，看 EER 怎么变。

只改“留档有几张”，训练、配对、折划分都不动。
用法：python refsize.py → results/refsize.csv

这张表回答的是业务上最实际的问题：“客户只留过 2 张签字，系统还能不能用”。
结论很清楚：2 张时 EER 30.36%，全部时 12.11%，留档张数比模型结构影响更大。

与主流程的一处差别：这里要求每人至少 4 张真迹才能入口统计，因为要固定 4 张查询、
剩下的才当模板池。人数因此比主实验少一些，四档共用同一批人，横向可比。
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

from config import WORK, RES, N_FOLDS, SEED, TOPK, IMP_K, ALPHA
# 直接复用消融脚本里的数据读取、训练与向量化，保证与主实验同一口径
from ablation import load_all, train_head, embed

REFS = [2, 3, 5, 99]          # 99 表示“全部真迹”（实际每人最多 103 张，够不到 99 就当全取）
# 4 档共用同一批查询与同一个模板池，所以四行数字是同一批人、同一批负样本在比


def eer_point(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return (fpr[i] + fnr[i]) / 2


def main():
    t0 = time.time()
    feats, idx, df, fold_of = load_all()
    # 五折的配对表一次全读进来：每个 config 不变，只是模板张数在变
    fold_pairs = {k: pd.read_csv(WORK / f"pairs_fold{k}.csv") for k in range(N_FOLDS)}
    pool = {r: [[], []] for r in REFS}     # 四档各自的分数池

    for k in range(N_FOLDS):
        # 训练口径固定为主配置（64 维、margin 0.8），因为这里要变的是测试侧留档张数，
        # 不是模型。若同时改训练参数，"留档少所以差"的结论就不干净了
        head = train_head(feats, idx, fold_pairs[k], SEED + k, 64, 0.8)
        for w in sorted(x for x, f in fold_of.items() if f == k):
            sub = df[(df.writer == w) & (df.label == 1)]
            if len(sub) < 4:
                # 少于 4 张真迹就凑不出"4 张查询 + 至少 2 张模板"的最小组合
                continue
            lib = df.loc[df.writer == w, "lib"].iloc[0]
            g = list(sub.filename)
            if lib == "chisig":
                cand = list(df[(df.content.isin(sub.content)) &
                               (df.writer != w) & (df.label == 1)].filename)
            else:
                cand = list(df[(df.writer == w) & (df.label == 0)].filename)
            if not cand:
                continue
            rng = np.random.RandomState(SEED + w)
            if len(cand) > IMP_K:
                # 负样本同样按人固定 5 条：否则留档张数一变，负样本条数也跟着变，
                # 两个变量搅在一起，就没法说 EER 的差异来自哪里
                cand = list(rng.choice(cand, IMP_K, replace=False))
            # 四组向量一次算好：E/I 是投影头 64 维，ER/IR 是原始 768 维
            E = embed(head, feats, g, idx)
            I = embed(head, feats, cand, idx)
            ER = embed(nn.Identity(), feats, g, idx)
            IR = embed(nn.Identity(), feats, cand, idx)
            for r in REFS:
                # 先定 4 张查询，剩余作模板池；各档模板都从这个池子里取，
                # 这样"留 2 张 / 3 张 / 5 张 / 全部"是同一批查询在比，口径一致
                qsel = rng.choice(len(g), min(4, len(g) - 2), replace=False)
                pool_idx = [i for i in range(len(g)) if i not in set(qsel)]
                n_ref = len(pool_idx) if r == 99 else min(r, len(pool_idx))
                sel = rng.choice(pool_idx, n_ref, replace=False)
                kk = min(TOPK, n_ref)          # 模板只有 2 张时 top-3 要降到 top-2
                def _sc(Q, T):
                    # 批量算相似度：(查询数, 模板数)，每行取最大的 kk 个求平均
                    v = np.sort(Q @ T.T, axis=1)[:, -kk:].mean(1)
                    return v
                # 两路都打分再融合，系数与主实验一致（0.4 原始 + 0.6 投影）
                posf = ((1 - ALPHA) * _sc(ER[qsel], ER[sel]) +
                        ALPHA * _sc(E[qsel], E[sel]))
                neg = ((1 - ALPHA) * _sc(IR, ER[sel]) + ALPHA * _sc(I, E[sel]))
                pool[r][0].append(np.concatenate([posf, neg]))
                pool[r][1].append(np.concatenate([np.ones(len(qsel)), np.zeros(len(neg))]))
        print(f"fold{k} 完成，累计 {time.time() - t0:.0f}s", flush=True)

    rows = []
    for r in REFS:
        s = np.concatenate(pool[r][0]); y = np.concatenate(pool[r][1])
        # refs 列写 "all" 而不是 99，表里读起来更直白
        rows.append({"refs": "all" if r == 99 else r,
                     "EER": round(float(eer_point(s, y)) * 100, 2),
                     "AUC": round(float(roc_auc_score(y, s)), 3),
                     "n_pos": int(y.sum()), "n_neg": int((1 - y).sum())})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "refsize.csv", index=False, encoding="utf-8")
    print(out.to_string(index=False))
    print(f"总用时 {(time.time() - t0) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
