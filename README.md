# 基于深度特征的离线手写签名真伪验证

给定一张待检签名和该客户留档的若干张真迹，输出 0 到 1 之间的相似度分数，用于把可疑件排到人工复核队列的前面。**系统定位是预警与排序，不自动放行。**

---

## 一、项目内容

### 1.1 任务

金融合同、票据背书、授权委托书上的签字页目前仍靠双人复核逐份目视比对。本项目把它做成一个可复现的离线验证流程：主干网络不训练，只用 ImageNet 预训练的 ResNet18 提取特征，在特征上训练一个很小的投影头，再用本人留档真迹当参考集打分。

与"签名真伪分类"的区别：本任务不是判断"这张字像不像人写的"，而是判断"是不是这个人写的"，因此必须与本人留档比对，属于 1:1 验证。

### 1.2 方法

| 环节 | 做法 |
|---|---|
| 特征 | 冻结的 ResNet18，取 layer3（256 维）与 layer4（512 维）的全局平均池化拼接，L2 归一化，共 768 维 |
| 投影头 | 768 → 256（BN、ReLU、Dropout 0.4）→ 64，输出 L2 归一化 |
| 训练目标 | 余弦空间上的对比损失，正对向 1 靠，负对推到边界 m = 0.8 之外 |
| 打分 | 待检签名与参考真迹逐张算余弦，取最像的 top-3 平均 |
| 融合 | S = 0.4 · S<sub>raw</sub> + 0.6 · S<sub>head</sub>，原始 768 维与 64 维各算一次再融合 |
| 判定 | S ≥ τ 判为本人，S < τ 转人工复核；τ = 0.954 由 EER 工作点确定 |

![整体流程](figures/01_流程总览.png)

*图 1　离线签名验证的整体流程（上为待检签名，下为本人留档真迹，两条路径共用同一个特征提取器）*

主干与残差块的结构：

![ResNet18 结构](figures/02_ResNet18结构.png)

![残差块](figures/03_残差块.png)

### 1.3 数据

三个公开签名库统一到一套口径，合计 13,482 张图、168 位书写人、1,745 个"身份—内容"组：

| 库 | 语言 | 图像 | 书写人 | 结构 | 真伪标签 |
|---|---|---|---|---|---|
| CHSig | 中文 | 600 | 30 | 每人 10 真迹 + 10 熟练临摹，同一段文本 | 文件名前缀 g_ / f_ |
| CEDAR | 英文 | 2,640 | 55 | 每人 24 真迹 + 24 临摹 | 前缀 cg_ / cf_ |
| ChiSig | 中文 | 10,242 | 83 | 500 个姓名，多人同写一名，全部真迹 | 无真伪列，关系只在配对中 |

三类训练对按 1:1:1 分层采样（正对、真临摹负对、异人负对各 38,853 条，第 0 折）：

![三类配对](figures/04_三类配对示例.png)

*图 4　三类配对示例：①正对（同人同文本两张真迹）②真临摹负对（同人同文本一真一伪）③同名不同人的异人配对（评估阶段使用）*

---

## 二、主要实验结果

### 2.1 主结果（五折合并，11,862 条正样本 / 840 条负样本）

| 打分方式 | global EER | AUC | 每折 EER | FRR@FAR=1% | FRR@FAR=5% |
|---|---|---|---|---|---|
| 不训练，原始 768 维 | **19.77%** | 0.877 | 19.2%±3.1% | 88.6% | 63.1% |
| 只训投影头，64 维 | **14.77%** | 0.927 | 15.2%±1.3% | 71.9% | 39.9% |
| **融合打分（主配置）** | **12.93%** | **0.944** | **13.3%±1.6%** | **60.0%** | **36.7%** |

![ROC](figures/05_ROC曲线.png)

*图 5　三种打分方式的 ROC 曲线；与对角线的交点横坐标即等错误率，e = 12.86%（合并池口径）*

分库结果（主配置下）：

| 库 | 不训练 | 只训投影头 | 融合 |
|---|---|---|---|
| CHSig | 18.50% | 17.50% | **15.33%** |
| CEDAR | 3.30% | 1.30% | **0.78%** |
| ChiSig | 18.85% | 21.89% | **16.09%** |

![分库 EER](figures/07_分库EER.png)

*图 6　三个库在三种打分方式下的 EER。ChiSig 在只训投影头时反而变差（18.85% → 21.89%），融合把三库同时拉回来*

融合系数 α 的影响（第 0 折）：

![α 曲线](figures/06_融合系数α.png)

*图 7　α 从 0（只用原始余弦）到 1（只用投影头）的 EER 变化。α = 0.6 是折中点，不是最低点*

### 2.2 消融

固定主配置（K = 3、64 维、m = 0.8），只改一个旋钮：

| 配置 | EER | 说明 |
|---|---|---|
| top-1 / 2 / 3 / 5 | 12.62% / 12.98% / **12.93%** / 13.60% | 训练后 k 的影响基本被抹平；top-1 偏低但只押一张，稳定性差 |
| 32 / 64 / 128 维 | 13.09% / **12.93%** / 13.05% | 维度几乎无影响，64 维不是瓶颈 |
| m = 0.2 / 0.5 / 0.8 | 15.64% / 14.28% / **12.93%** | 唯一敏感的超参，两端差 2.7 个百分点 |

![topk](figures/08_topk消融.png)
![维度](figures/09_维度消融.png)
![margin](figures/10_margin消融.png)

*图 8–10　参考集 top-k、投影维度、对比损失 margin 的消融*

参考集张数实验（同一批查询）：

| 留档张数 | 2 | 3 | 5 | 全部 |
|---|---|---|---|---|
| EER | 30.36% | 27.83% | 24.72% | **12.11%** |

### 2.3 稳定性与误差

![每折](figures/11_每折波动.png)

*图 11　五折 EER：11.1% / 13.3% / 13.9% / 15.4% / 12.7%，均值 13.3%、标准差 1.6%*

阈值 τ = 0.954 时，11,862 条真迹误拒 1,471 条（12.4%），840 条负样本误接受 111 条（13.2%）；分库为 CHSig 拒 9.7% / 受 20.0%，CEDAR 3.0% / 0.4%，ChiSig 13.7% / 19.3%。

![判错样本](figures/12_判错样本.png)

*图 12　四个典型判错样本：(a)(b) 真迹被误拒（0.905、0.912），(c)(d) 被误接受（0.973、0.974）*

误差集中在三处：留档只有 2 张、签名占画布过小（整幅缩放到 224 后笔画细节丢失）、同名不同人（中文骨架由姓名决定）。三者都不是调参能解决的。

### 2.4 三条主要结论

1. 只训投影头不够。它在 CHSig 与 CEDAR 上有效，却把 ChiSig 从 18.85% 恶化到 21.89%，融合才把三库同时拉回来。
2. 参考集比模型更要紧。留档 2 张时 EER 30.36%，全部留档 12.11%；而投影维度 32 与 128 只差 0.16 个百分点。
3. 三个旋钮里只有 margin 有脾气。m 从 0.5 调到 0.8，带来主结果最大的单项改善（14.28% → 12.93%）。

---

## 三、运行环境与依赖

- **Python 3.10 及以上**（开发环境为 Python 3.13）
- **纯 CPU 可跑**，不需要显卡；本机 torch 为 CPU 版
- 内存建议 ≥ 8 GB（特征矩阵与配对表约 200 MB 量级）

```bash
pip install -r requirements.txt
```

`requirements.txt` 中的 torch 为 CPU 版本；若装 GPU 版，请按官方命令替换。所有脚本无其他系统依赖，Windows / Linux / macOS 均可。

各步骤耗时（本机 CPU，i5 级笔记本）：

| 步骤 | 耗时 |
|---|---|
| 提取特征（三库各一次） | 合计约 2 分钟 |
| 构建数据集与配对 | 约 20 秒 |
| 训练 + 五折评估 | 约 3.5 分钟 |
| 消融实验（12 组） | 约 20 分钟 |
| 参考集张数实验 | 约 4 分钟 |

---

## 四、数据获取与准备

### 4.1 原始数据源

三个库均为公开的手写签名数据集，出处如下。本文只使用其图像与真伪标签，未做任何人工标注改动。

| 数据集 | 语言 | 原始规模 | 获取地址 | 备注 |
|---|---|---|---|---|
| CHSig | 中文 | 600 张，30 位书写人，每人 10 真 + 10 伪 | `https://github.com/JingBao512/CHSing` | GitHub 仓库，直接下 zip（约 34 MB），解压后是一人一目录的 png，带透明通道 |
| CEDAR | 英文 | 2,640 张，55 位书写人，每人 24 真 + 24 伪 | `http://www.cedar.buffalo.edu/NIJ/data/signatures.rar` | 布法罗大学 CEDAR 中心官方发布，签名图在 `full_org/`（真迹）与 `full_forg/`（伪造）两个目录；GitHub 与 Kaggle 上的同名包多为二手镜像，建议用官方链接 |
| ChiSig | 中文 | 10,242 张，500 个姓名，多人同写一名 | 仓库说明：`https://github.com/dskezju/Chisig`；数据包由论文给出的 Google Drive 链接下载 | 数据集随论文《Signature Detection, Restoration, and Verification》发布，代码仓库存放标注与读取脚本；下载到的压缩包实际是 gzip，改后缀为 `.tar.gz` 再解压 |

核对方式：CHSig 应为 600 张、CEDAR 2,640 张、ChiSig 10,242 张，与本仓库 `data/raw/` 的三目录文件数一致；数量不符说明下错了版本或漏解压子目录。

**本仓库已在 `data/raw/` 中附带可直接使用的图像集**（共 13,482 张，232 MB，已统一预处理），无需重新下载即可复现全部结果。只有想从头验证预处理过程时，才需要按上表取原始版本。

### 4.2 已完成的统一处理

1. **转灰度、贴白底、统一到 256×256**：CHSig 原始图是带透明通道的 png，透明区若直接转灰度会变黑，因此先合成到白底；三库最终统一为 256×256 的单通道 png。
2. **统一命名**：CHSig 保留 `g_`（真迹）/ `f_`（伪造）；CEDAR 官方包按 `full_org/`（真迹）与 `full_forg/`（伪造）分目录、文件名形如 `original_*` / `forgeries_*`，统一改为平铺的 `cg_*` / `cf_*`；ChiSig 原名是中文，统一为 `chi_<编号>_<姓序号>_<张>.png`。
3. **合并重复身份**：ChiSig 编号大于 100 的 20 个人与"编号减 100"者为同一人的两次采集（姓名集合一致、特征余弦 0.85–0.93），合并后书写人由 188 降为 168。
4. **编号加 1000**：ChiSig 原生编号 1–199 与 CHSig 的 1–30、CEDAR 的 101–155 撞号，统一加 1000 区分。

### 4.3 数据目录

```
data/
├─ raw/
│  ├─ chsig/images/     600 张   g_10_0.png（真迹）、f_10_0.png（临摹）
│  ├─ cedar/images/    2,640 张   cg_110_1.png（真迹）、cf_110_1.png（临摹）
│  └─ chisig/images/  10,242 张   chi_7_1_1.png（编号 7 写的第 1 个姓名第 1 张）
├─ source/               标签表与 768 维特征（已预先算好，可直接训练）
│  ├─ chsig_labels.csv     filename / writer / content / label
│  ├─ cedar_labels.csv
│  ├─ chisig_labels.csv
│  └─ *_features.npz       每库一个，含 filenames 与 feats(768)
├─ merged/               已附带的配对表与合并特征（26 MB）
│  ├─ images.csv           13,482 行  filename / writer / content / lib / label / fold
│  ├─ folds.csv             168 行   每位书写人属于哪一折
│  ├─ stats.json            每折训练/测试人数与三类配对数（可与报告表 2 对照）
│  ├─ pairs_fold0.csv ～ pairs_fold4.csv   五折训练配对，每折 10.8 万～11.7 万行
│  │                        列：a / b / writer / label / kind / lib，kind ∈ pos / forge / cross
│  └─ features.npz          合并特征，约 36 MB，未附带，运行 build_dataset.py 生成
```

`label` 含义：1 = 该书写人的真迹，0 = 该书写人对应的临摹件；ChiSig 全为 1，真伪关系只由配对构造。

`kind` 含义：`pos` 为同人同文本的正对，`forge` 为同人同文本的真临摹负对，`cross` 为异人负对。

**想快速核对配对规模**，不必重跑：直接看 `data/merged/stats.json`，或 `pairs_fold0.csv` 里按 `kind` 分组计数，第 0 折三类各 38,853 条、合计 116,559，与报告表 2 一致。

---

## 五、运行步骤

在仓库根目录依次执行（命令均为 Windows/Linux 通用的相对路径）：

### 步骤 1（可选）：从图片重新提取特征

仓库已附带 `data/source/*_features.npz`，**跳过这一步也能直接复现结果**。若要验证特征提取过程：

```bash
python extract_features.py --images data/raw/chsig/images  --out data/source/chsig_features.npz
python extract_features.py --images data/raw/cedar/images  --out data/source/cedar_features.npz
python extract_features.py --images data/raw/chisig/images --out data/source/chisig_features.npz
```

预期输出：`600 张 -> ... (600, 768)`、`2640 张 -> ...`、`10242 张 -> ...`。重提结果与附带特征逐条余弦为 1.0000。

### 步骤 2：构建数据集与训练对

```bash
python build_dataset.py
```

预期输出：合并 13,482 张 / 168 人；正对候选 46,893、真临摹负对 34,680；每折约 11 万对训练数据。产物写入 `data/merged/`。

**这一步必须跑**，因为它要生成 13,482 × 768 的合并特征 `data/merged/features.npz`（约 36 MB，未随仓库提供）。五折配对表、`images.csv`、`folds.csv`、`stats.json` 已经随仓库附好了（约 26 MB），跑的时候会被同名文件覆盖，内容与附带的完全一致，不受影响。

### 步骤 3：训练与五折评估（主结果）

```bash
python train_eval.py
```

预期输出（这就是报告表 3 与图 5 的数字）：

```
raw_top3   global EER 19.77%  AUC 0.877
head_top3  global EER 14.77%  AUC 0.927
blend_top3 global EER 12.93%  AUC 0.944
```

运行后写入 `results/`：`summary.json`（三种打分方式的全局与分库指标、每折均值和标准差）、`per_fold.csv`（每折 EER / FAR / FRR / AUC）、`roc.npz`（ROC 与 EER 曲线的坐标）。仓库里这份 `results/` 是实际跑通一次的产物，可直接与报告对照，也可删掉重跑覆盖。

### 步骤 4（可选）：消融与参考集实验

```bash
python ablation.py     # 约 20 分钟，写 results/ablation.csv 与 results/score_dump.csv
python refsize.py      # 约 4 分钟，写 results/refsize.csv
python make_figures.py # 重画 ROC / 分库 / 每折 / 三张消融图到 figures/
```

### 复现核对表

跑完步骤 2、3 后，以下数字应与报告完全一致：

| 指标 | 预期值 |
|---|---|
| 图像 / 书写人 / 身份内容组 | 13,482 / 168 / 1,745 |
| 第 0 折训练对（正/伪/异） | 38,853 / 38,853 / 38,853，合计 116,559 |
| 评估正 / 负样本 | 11,862 / 840 |
| global EER（raw / head / blend） | 19.77% / 14.77% / 12.93% |
| AUC（raw / head / blend） | 0.877 / 0.927 / 0.944 |
| 每折 EER 均值±标准差 | 13.3%±1.6% |
| FRR@FAR=1%（blend） | 60.0% |
| 分库 EER（CHSig / CEDAR / ChiSig） | 15.33% / 0.78% / 16.09% |
| EER 工作点阈值 τ | 0.954（FAR = FRR = 12.86%） |

阈值 τ 的由来见报告三（五）：在全部候选分数上扫一遍，取 FAR 与 FRR 最接近的那个点。用仓库里的 `results/score_dump.csv`（主配置 12,702 条逐样本分数，列 fold / writer / lib / kind / filename / score）可以复算：τ = 0.9543，FAR = FRR = 12.86%，EER 12.86%。

---

## 六、目录结构

```
sigverify/
├─ README.md                 本文件
├─ requirements.txt          依赖清单（CPU 即可）
├─ config.py                 全部路径与超参（5 折、种子 2026、margin 0.8、64 维、TOPK=3、ALPHA=0.6、IMP_K=5）
├─ extract_features.py       第 0 步：读图→灰度→224×224→ResNet18→768 维
├─ build_dataset.py          第 1 步：三库合并、合并重复身份、分折、造三类配对
├─ train_eval.py             第 2 步：训练投影头、留一评估、输出 EER / AUC / ROC
├─ ablation.py               消融：top-k、维度、margin
├─ refsize.py                参考集张数实验（2 / 3 / 5 / 全部）
├─ make_figures.py           出图
├─ data/                     数据（详见第四节）
├─ results/                  结果（全部为实际跑通的产物）
│  ├─ summary.json              主结果（raw / head / blend + 分库 + 每折均值）
│  ├─ per_fold.csv              每折 EER / FAR / FRR / AUC
│  ├─ ablation.csv              12 组消融（top-k、维度、margin）
│  ├─ refsize.csv               留档张数实验（2 / 3 / 5 / 全部）
│  ├─ score_dump.csv            12,702 条逐样本分数（算 τ、取判错样本）
│  └─ roc.npz                   三条 ROC 与 EER 曲线的坐标
└─ figures/                  全部配图（图 1–图 12）
```

---

## 七、说明与已知局限

- **没有独立验证集**。5 折按书写人切分，每折 4 折训练、1 折测试；margin、α 等超参在同一批测试折上选择，数字略偏乐观。
- **预处理是整幅缩放到 224×224**，未按笔迹外接框裁剪，长宽比被拉平，签名占画布小的样本损失最大。这是误差分析里的第一条欠账。
- **训练负对与评估负对不完全一致**：训练中异人负对取"不同人、不同姓名"的真迹对；评估中 ChiSig 用"同名不同人"的真迹对，CHSig / CEDAR 用真临摹件。试过把训练侧也换成同名对，结果反而更差，所以维持现状，这个对照实验没有随仓库提供。
- **评估负样本 840 条**，FAR = 1% 时只对应约 8 条样本，颗粒较粗。
- 结果只反映这三个公开库的分布，不代表任意业务场景。

---

## 八、参考文献

研究正文不在本仓库内，这里只列参考文献：

1. Hafemann L G, Sabourin R, Oliveira L S. Learning features for offline handwritten signature verification using deep convolutional neural networks. *Pattern Recognition*, 2017, 70: 163-176.
2. Souza V L F, Oliveira A L I, Sabourin R, et al. A writer-independent approach for offline signature verification using deep convolutional neural networks. *IJCNN*, 2018: 1-8.
3. Yilmaz M B, Yanikoglu B. Score level fusion of classifiers in off-line signature verification. *Information Fusion*, 2016, 32: 109-119.
4. Kittler J, Hatef M, Duin R P W, et al. On combining classifiers. *IEEE TPAMI*, 1998, 20(3): 226-239.
5. He K, Zhang X, Ren S, et al. Deep residual learning for image recognition. *CVPR*, 2016: 770-778.

数据集出处：

6. Signature detection, restoration, and verification: a novel Chinese document signature forgery detection benchmark. *CVPRW*, 2022.（ChiSig，代码与数据入口 `https://github.com/dskezju/Chisig`）
7. Center of Excellence for Document Analysis and Recognition, University at Buffalo. CEDAR Signature Database.（`http://www.cedar.buffalo.edu/NIJ/data/signatures.rar`）
8. CHSig Chinese handwritten signature dataset.（`https://github.com/JingBao512/CHSing`）
