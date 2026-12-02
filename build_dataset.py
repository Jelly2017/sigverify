# -*- coding: utf-8 -*-
"""第 1 步：三库统一 → 重编书写人 → 书写人分组 5 折 → 严格分层 + 1:1:1 采样

三个库的语义差异在这里一次性抹平：
  CHSig  30 人，每人 10 真 + 10 伪，label 逐图给出
  CEDAR  55 人，每人 24 真 + 24 伪，label 逐图给出
  ChiSig 500 姓名 × 103 编号 = 2060 类，每类≤5 张，全部是真迹（真伪只在配对关系里）

采样是两层：
  第一层 配比  正对 : 伪造负对 : 异人负对 = 1 : 1 : 1（解决正负失衡）
  第二层 库别  每一类都按"正对在各库的占比 w_l"分配名额，库内再随机抽（解决库别失衡）

产物（都写进 data/merged/）：
  features.npz        13,482 × 768 的合并特征，train_eval.py 直接读
  images.csv          图像总表（filename/writer/content/label/lib）
  folds.csv           每个书写人属于第几折
  pairs_fold0..4.csv  每折的训练对（a/b/writer/label/kind/lib）
  stats.json          每折规模，可与报告表 2 逐格对照
"""

import itertools
import json

import numpy as np
import pandas as pd

from config import SOURCE, WORK, N_FOLDS, SEED, NEG_PER_POS

# 全局只用一个 RandomState。所有抽样都从它派生，种子固定所以结果可复现；
# 不用全局 np.random 是为了避免别的库偷偷调用把序列打乱。
RNG = np.random.RandomState(SEED)


def load_sources():
    """读三库标签 + 特征，返回统一的大表和特征矩阵。

    统一后的四条约定：
      writer   书写人编号，三库互不重叠（ChiSig 加 1000）
      content  内容标识，同一 content 才允许配对比较（防模型靠"写的是不是同一个字"取巧）
      label    1 真迹 / 0 该人临摹件（ChiSig 全 1）
      lib      来源库，出分库指标时用
    """
    ch = pd.read_csv(SOURCE / "chsig_labels.csv")
    ce = pd.read_csv(SOURCE / "cedar_labels.csv")
    cs = pd.read_csv(SOURCE / "chisig_labels.csv")

    ch["lib"] = "chsig"
    # CHSig 一人只写自己那一段签名，所以 content 直接由书写人编号生成
    ch["content"] = "chsig_" + ch["writer"].astype(str)
    ce["lib"] = "cedar"
    ce["content"] = "cedar_" + ce["writer"].astype(str)        # CEDAR 编号已是 101-155
    cs["lib"] = "chisig"
    # ChiSig 里编号 >100 的 20 个人与编号 -100 的人是同一人（20 组姓名集合完全一致，
    # 属于同一人的两次采集）。不合并的话，同一个人的两批图会被当成"不同人"，
    # 在异人负对与评估负样本里各制造上万条假负对。
    ids = set(cs.writer.unique())
    dup = {w for w in ids if w > 100 and (w - 100) in ids}     # 需要并入低编号的那批
    cs["writer"] = cs["writer"].map(lambda w: w - 100 if w in dup else w)
    cs["writer"] = cs["writer"] + 1000                         # 避开 CHSig 1-30 / CEDAR 101-155
    cs["content"] = "chisig_name" + cs["name_id"].astype(str)  # 同 content = 同一姓名
    cs["label"] = 1                                            # 每张都是该编号书写人的真迹

    # 三库只取需要的五列合并，顺序无关紧要，后面都按列名取
    df = pd.concat([ch[["filename", "writer", "content", "label", "lib"]],
                    ce[["filename", "writer", "content", "label", "lib"]],
                    cs[["filename", "writer", "content", "label", "lib"]]],
                   ignore_index=True)

    # 特征按库分别存，这里按顺序竖着拼起来，并记下文件名 → 行号的映射
    feats, fnames = None, []
    for f in ("chsig_features.npz", "cedar_features.npz", "chisig_features.npz"):
        z = np.load(SOURCE / f, allow_pickle=True)
        feats = z["feats"] if feats is None else np.vstack([feats, z["feats"]])
        fnames += list(z["filenames"])
    fmap = {n: i for i, n in enumerate(fnames)}
    # 断言而不是静默丢图：标签与特征对不上说明某个库的特征文件过期了，
    # 这种情况必须当场报错，否则后面指标会莫名变化
    assert df.filename.isin(fmap).all(), "标签里有图片缺特征"

    # 按标签表的顺序重排特征行，使 df 第 i 行 ↔ feats 第 i 行
    feats = feats[df.filename.map(fmap).to_numpy()]
    return df.reset_index(drop=True), feats


def build_folds(df):
    """按库内书写人顺序取模分折：同一书写人只出现在一折里。

    为什么按书写人而不是按图分：同一人的图一旦跨折，测试集里就出现了训练时
    见过的人，等于开卷考试，EER 会虚低。按书写人切分保证测试书写人完全没参与训练。
    取模（i % 5）而不是随机，是为了让分折结果与随机种子无关、谁都能复算。
    """
    rows = []
    for lib, sub in df.groupby("lib"):
        for i, w in enumerate(sorted(sub.writer.unique())):
            rows.append({"writer": w, "lib": lib, "fold": i % N_FOLDS})
    return pd.DataFrame(rows)


def pair_pools(df):
    """构造正对与伪造负对的完整候选池，并记录每条所属的库。

    正对：同一书写人、同一 content 的两张真迹，C(n,2) 组合。
    伪造负对：同一书写人、同一 content 的一张真迹 × 一张临摹，笛卡尔积。
    两类都必须"同人同文本"，否则模型比的是"写的是不是同一段字"，不是笔迹。
    """
    pos, forge = [], []
    for (ident, _content), sub in df.groupby(["writer", "content"]):
        lib = sub.lib.iloc[0]
        g = sub[sub.label == 1]        # 该组的真迹
        f = sub[sub.label == 0]        # 该组的临摹件
        for a, b in itertools.combinations(sorted(g.filename), 2):
            pos.append((a, b, ident, lib))
        for a, b in itertools.product(sorted(g.filename), sorted(f.filename)):
            forge.append((a, b, ident, lib))
    # 注意：ChiSig 没有临摹图（label 全为 1），因此不进入 forge 池。
    # 它的"同名不同编号"属于异人负对（impostor），由 sample_cross 生成，不是 forgery。
    return pd.DataFrame(pos, columns=["a", "b", "writer", "lib"]), \
           pd.DataFrame(forge, columns=["a", "b", "writer", "lib"])


def sample_cross(df, writers, lib, n, rng):
    """同库、不同书写人、不同内容的两张真迹 → 异人负对（组合级拒绝采样）。

    只挑真迹，是因为这里要负的是"另一个人的笔迹"；不同内容这个条件是为了
    让配对里不出现"一眼就能看出写的是不同字"的捷径。
    组合数量是上亿量级，穷举不现实，所以直接随机抽两个下标，命中条件才留下。
    """
    sub = df[(df.label == 1) & (df.writer.isin(writers) & (df.lib == lib))].reset_index(drop=True)
    W, C = sub.writer.to_numpy(), sub.content.to_numpy()
    out, guard = [], 0
    # guard 是死循环保险：候选池太小（比如某折只剩两三个人）时，
    # 可能怎么抽都不满足条件，最多试 n*200 次就放弃，不至于卡死
    while len(out) < n and guard < n * 200:
        guard += 1
        i, j = rng.randint(0, len(sub), 2)
        if W[i] != W[j] and C[i] != C[j]:
            out.append((sub.filename[i], sub.filename[j], W[i], lib))
    return pd.DataFrame(out, columns=["a", "b", "writer", "lib"])


def allocate(weights, total):
    """最大余数法：把 total 按 weights 精确分到整数名额，保证求和 == total。

    直接 round(total * w) 会出现"四舍五入后加起来不等于 total"的尴尬，
    最大余数法先取地板，再按小数部分从大到小补足差额，一行都不多不少。
    """
    raw = {k: total * v for k, v in weights.items()}
    base = {k: int(np.floor(v)) for k, v in raw.items()}
    rest = total - sum(base.values())
    for k in sorted(raw, key=lambda k: -(raw[k] - base[k]))[:max(rest, 0)]:
        base[k] += 1
    return base


def stratified_sample(pool, quotas, rng):
    """按库名额分层抽样：库内等概率随机抽，不跨库混抽；候选不足时有放回补齐。

    不整体混抽的原因：ChiSig 的正对占三分之二，一混抽名额就几乎被它吃光，
    中文多书写人的样本会盖掉 CHSig/CEDAR 的临摹样本，训练分布严重偏斜。
    候选不足（CEDAR 每折可用的真临摹对约 25,344，比配额少三成）时有放回补齐，
    重复的配对对训练无害，只是同一条被多喂几次。
    """
    parts = []
    for lib, quota in quotas.items():
        sub = pool[pool.lib == lib]
        if quota <= 0 or len(sub) == 0:
            continue
        take = min(quota, len(sub))
        parts.append(sub.iloc[rng.choice(len(sub), take, replace=False)])
        if quota > take:
            print(f"    [提示] {lib} 候选 {len(sub)} < 配额 {quota}，有放回补 {quota - take} 条")
            parts.append(sub.iloc[rng.choice(len(sub), quota - take, replace=True)])
    return pd.concat(parts, ignore_index=True)


def main(mode="full"):
    """mode='full'      正对 + 伪造负对 + 异人负对（1:1:1）
       mode='posforge' 只有正对 + 伪造负对（真临摹），异人负对不用"""
    tag = "" if mode == "full" else "_" + mode
    WORK.mkdir(parents=True, exist_ok=True)
    df, feats = load_sources()
    folds = build_folds(df)
    print(f"合并完成：{len(df):,} 张图 / {df.writer.nunique()} 个书写人 "
          f"（CHSig {df.lib.eq('chsig').sum()}，CEDAR {df.lib.eq('cedar').sum()}，"
          f"ChiSig {df.lib.eq('chisig').sum()}）")

    pos, forge = pair_pools(df)
    print(f"候选池：正对 {len(pos):,}   伪造负对 {len(forge):,}   （异人负对按需采样）")
    print("正对按库：" + str(pos.groupby("lib").size().to_dict()))

    # 这份 stats 只是给人看的摘要，数值都会同时打印在屏幕上，写盘是为了事后核对
    stats = {"images": int(len(df)), "writers": int(df.writer.nunique()),
             "pos_pool": int(len(pos)), "forge_pool": int(len(forge)), "folds": {}}

    for k in range(N_FOLDS):
        # 第 k 折：其余四折的书写人做训练，本折书写人只做测试
        tr_w = set(folds[folds.fold != k].writer)
        te_w = set(folds[folds.fold == k].writer)

        # 基准取"本折训练书写人的全部正对"，负对配额与之等量，从而得到 1:1:1
        p = pos[pos.writer.isin(tr_w)]
        n = len(p)                                          # 基准：本折正对数
        w_lib = (p.groupby("lib").size() / n).to_dict()      # 各库正对占比 w_l
        quota = n * NEG_PER_POS

        # 正对 / 异人负对：三库都可用，按 w_l 分
        quotas = allocate(w_lib, quota)
        # 伪造负对：只有 CHSig、CEDAR 有临摹图，配额在这两库内按正对占比重新归一
        # （若不重新归一，ChiSig 那部分配额会空出来，导致伪造负对总量偏少）
        f_avail = forge[forge.writer.isin(tr_w)]
        w_forge = (f_avail.groupby("lib").size() / len(f_avail)).to_dict()
        forge_quotas = allocate(w_forge, quota)

        f_s = stratified_sample(f_avail, forge_quotas, RNG)
        if mode == "full":
            # 异人负对没有现成池子，逐库按名额现场采样
            c_s = pd.concat([sample_cross(df, tr_w, lb, q, RNG)
                             for lb, q in quotas.items()], ignore_index=True)
        else:
            c_s = pd.DataFrame(columns=["a", "b", "writer", "lib"])

        # 三类拼在一起，用 label 区分正负、用 kind 记录类别（后续消融与分库统计要用）
        pairs = pd.concat([
            p.assign(label=1, kind="pos"),
            f_s.assign(label=0, kind="forge"),
            c_s.assign(label=0, kind="cross"),
        ], ignore_index=True)[["a", "b", "writer", "label", "kind", "lib"]]
        pairs.to_csv(WORK / f"pairs{tag}_fold{k}.csv", index=False, encoding="utf-8")

        by_lib = pairs.groupby(["kind", "lib"]).size().unstack(fill_value=0)
        stats["folds"][k] = {"train_writers": len(tr_w), "test_writers": len(te_w),
                            "mode": mode,
                            "pos": int(len(p)), "forge": int(len(f_s)), "cross": int(len(c_s)),
                            "total": int(len(pairs)),
                            "by_lib": {kk: {lb: int(v) for lb, v in rr.items()}
                                       for kk, rr in by_lib.iterrows()}}
        print(f"  fold{k}: 训练 {len(tr_w):3d} 人 / 测试 {len(te_w):3d} 人 → "
              f"正 {len(p):,} + 伪 {len(f_s):,} + 异 {len(c_s):,} = {len(pairs):,} 对")
        print("    " + by_lib.to_string().replace("\n", "\n    "))

    # 特征与表一起落盘：features.npz 约 36 MB，是 train_eval.py 唯一的数据入口
    np.savez_compressed(WORK / "features.npz", filenames=df.filename.to_numpy(), feats=feats)
    df.to_csv(WORK / "images.csv", index=False, encoding="utf-8")
    folds.to_csv(WORK / "folds.csv", index=False, encoding="utf-8")
    json.dump(stats, open(WORK / f"stats{tag}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n产物写入 {WORK}（模式 {mode}）")


if __name__ == "__main__":
    import sys
    mode = "full"
    if "--mode" in sys.argv:
        mode = sys.argv[sys.argv.index("--mode") + 1]
    main(mode)
