# data 目录说明

## 结构

```
data/
├─ raw/                图像（已统一为 256×256 单通道 png，共 13,482 张，约 232 MB）
│  ├─ chsig/images/    600 张   g_10_0.png（真迹）、f_10_0.png（熟练临摹）
│  ├─ cedar/images/   2,640 张  cg_110_1.png（真迹）、cf_110_1.png（临摹）
│  └─ chisig/images/  10,242 张 chi_7_1_1.png（原编号 7 写的第 1 个姓名第 1 张）
├─ source/             标签表与 768 维特征（已预先算好）
│  ├─ chsig_labels.csv
│  ├─ cedar_labels.csv
│  ├─ chisig_labels.csv
│  └─ chsig_features.npz / cedar_features.npz / chisig_features.npz
└─ merged/             图像总表、折划分、五折配对表（features.npz 由 build_dataset.py 生成）
```

## 原始数据源

三个库均为公开数据集，本目录里的图像是预处理后的版本。若要取原始版本，按下面的地址：

| 数据集 | 语言 | 原始规模 | 仓库 / 官方地址 |
|---|---|---|---|
| CHSig | 中文 | 600 张，30 位书写人，每人 10 真 + 10 伪 | GitHub：[JingBao512/CHSing](https://github.com/JingBao512/CHSing) |
| CEDAR | 英文 | 2,640 张，55 位书写人，每人 24 真 + 24 伪 | 官方发布（布法罗大学 CEDAR 中心，非 GitHub）：[signatures.rar](http://www.cedar.buffalo.edu/NIJ/data/signatures.rar) |
| ChiSig | 中文 | 10,242 张，500 个姓名，多人同写一名 | GitHub：[dskezju/Chisig](https://github.com/dskezju/Chisig)（标注与读取脚本）；数据包：[Google Drive](https://drive.google.com/file/d/176bG9Hp_uX9bJvIFt437wqAbEqEMqsO7/view) |

几点说明：

- CHSig 的仓库名是 `CHSing`（仓库所有者自己拼的，不是 `CHSig`），搜名字时容易找错。仓库里是分人的 png 图，直接下 zip，约 34 MB。
- CEDAR 没有官方 GitHub 仓库，官方向来是从上面那个 `signatures.rar` 下载；GitHub 与 Kaggle 上的同名包都是二手镜像，文件数常有增删，不建议用来核对。
- ChiSig 的数据包是论文给出的 Google Drive 文件，下载下来实际是 gzip 格式，把后缀改成 `.tar.gz` 再解压；`dskezju/Chisig` 仓库放的是标注与读取脚本，不是图像本体。
- 三个库取下来之后都要经过本目录第四节的预处理（灰度贴白底、统一 256×256、CEDAR 改名、ChiSig 合并重复身份），否则和本仓库 `raw/` 里的图对不上。

数量自检：CHSig 600 张、CEDAR 2,640 张、ChiSig 10,242 张，与 `raw/` 三个目录的文件数一致；不符说明下错版本或漏解压子目录。

## 字段含义

标签表统一为以下列（不同库多出的列如 `idx`、`name_id` 只是原始编号，训练不使用）：

| 列 | 含义 |
|---|---|
| filename | 图像文件名，与 `raw/` 下实际文件名一一对应 |
| writer | 统一后的书写人编号（ChiSig 已合并重复身份并 +1000，避免与 CHSig 的 1–30、CEDAR 的 101–155 撞号） |
| content | 内容标识，即"写的这一段文本或这一个姓名"；同一 content 才允许配对比较 |
| label | 1 = 该书写人的真迹；0 = 该书写人对应的临摹件（ChiSig 全为 1） |

## 三个库的原始差异与已做的处理

1. **CHSig**：原始图是 RGBA png，透明背景。直接 `convert("L")` 会得到黑底，笔迹与背景糊在一起，因此统一先合成到白色底图再转灰度。文件名前缀本身就是标签，g_ 为真迹、f_ 为临摹。
2. **CEDAR**：官方包按 `full_org/`（真迹）与 `full_forg/`（伪造）分目录，文件名形如 `original_<人>_<张>.png` 与 `forgeries_<人>_<张>.png`，已统一为平铺的 `cg_*` / `cf_*`。
3. **ChiSig**：原始为中文命名的 jpg，已转换为 `chi_<编号>_<姓序号>_<张>.png`；全部是真迹，没有临摹件，真伪关系只能靠配对构造。
4. **重复身份合并**：ChiSig 编号大于 100 的 20 个人与"编号减 100"者是同一人的两次采集（姓名集合完全一致、特征余弦 0.85–0.93），已合并。
5. **统一尺寸**：全部图像统一为 256×256；特征提取时再缩放到 224×224 送入 ResNet18。

## 规模核对

| 库 | 图像 | 书写人 | 身份内容组 |
|---|---|---|---|
| CHSig | 600 | 30 | 30 |
| CEDAR | 2,640 | 55 | 55 |
| ChiSig | 10,242 | 83 | 1,660 |
| 合计 | 13,482 | 168 | 1,745 |

## merged 目录

| 文件 | 内容 |
|---|---|
| `images.csv` | 13,482 行图像总表，列 filename / writer / content / label / lib |
| `folds.csv` | 168 行，每个书写人属于第几折 |
| `stats.json` | 每折训练与测试人数、三类配对数、各库配对数 |
| `pairs_fold0..4.csv` | 五折训练配对，列 a / b / writer / label / kind / lib，kind ∈ pos / forge / cross |
| `features.npz` | 合并特征，约 36 MB，运行 `build_dataset.py` 生成，未随仓库提供 |

## 复现提示

- 三个目录下的文件名、标签表 `filename` 列、特征文件里的 `filenames` 三者完全一致，可直接用 `train_eval.py` 评估，也可用 `extract_features.py` 重提特征（重提结果与附带特征逐条余弦为 1.0000）。
- 标签表中不含任何本机绝对路径，换机器跑不需要改路径。
