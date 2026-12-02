# -*- coding: utf-8 -*-
"""第 0 步：把某个库的签名图片提成 768 维特征。

    python extract_features.py --images data/raw/cedar --out data/source/cedar_features.npz

做法：冻结的 ImageNet-ResNet18，layer3 与 layer4 全局平均池化后拼接、L2 归一化。
输出 npz 里是 filenames（按文件名排序，与 labels.csv 对得上）与 feats（float32）。

三个库各跑一次即可；已有 `data/source/*_features.npz` 时不需要跑。

为什么值得单独跑一遍：这一步是整个流程里唯一读原图的地方，后面所有实验都在
已存好的特征矩阵上做矩阵运算。所以只要重提的特征与仓库里附带的逐条余弦为 1.0，
就说明"图 → 特征"这段没有环境相关的坑（缩放插值、色彩模式、ImageNet 归一化）。
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

# ImageNet 的均值与标准差。形状写成 (1,3,1,1) 是为了直接和 (N,3,H,W) 的批次做广播，
# 不用再写循环逐通道归一化。
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class FeatureNet(nn.Module):
    """ResNet18 中间层 → 256 + 512 = 768 维。

    只借它的卷积部分当"固定特征提取器"，不训练、不接最后的 1000 类分类头：
      * layer3 输出 256 通道（浅层，笔画走向与粗细）
      * layer4 输出 512 通道（深层，整体字形结构）
    768 维这个数字不是设计的，是 256 + 512 拼出来的结果。
    """

    def __init__(self):
        super().__init__()
        body = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        # children() 顺序：conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool, fc
        # 取前 7 个正好到 layer3，切在这里是为了同时拿到 layer3 与 layer4 的中间特征图
        self.stem = nn.Sequential(*list(body.children())[:7])   # 到 layer3
        self.layer4 = body.layer4

    def forward(self, x):
        # m3: (N, 256, 14, 14)；layer4(m3): (N, 512, 7, 7)
        # 各自对空间维求平均（全局平均池化），把任意大小的特征图压成一个通道向量，
        # 这样签名写在画面偏左还是偏右都不影响结果
        m3 = self.stem(x)
        return torch.cat([m3.mean(dim=(2, 3)), self.layer4(m3).mean(dim=(2, 3))], dim=1)


def load_gray(p):
    """读图并转灰度；带透明通道的图先贴到白底，否则透明区会变黑。

    这是踩过的坑：CHSig 的 png 带 alpha 通道，直接 convert("L") 会把透明像素
    变成黑色，笔迹和背景糊成一团，同一个人的两张图分数都能差出很多。
    alpha_composite 到白底之后，才和肉眼看到的一致。
    """
    im = Image.open(p)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        canvas = Image.new("RGBA", im.size, (255, 255, 255, 255))   # 纯白底
        im = Image.alpha_composite(canvas, im)                      # 前景叠到白底上
    return im.convert("L")                                          # 单通道灰度


@torch.no_grad()
def extract(files, net, batch=64, size=224):
    """批量前向，返回 (N, 768) 的 float32 矩阵。batch=64 是为了 CPU 内存不吃紧。"""
    out = []
    for i in range(0, len(files), batch):
        xs = []
        for p in files[i:i + batch]:
            # 整幅图直接缩放到 224×224（非等比），长宽比会被拉平。
            # 这是已知的取舍：签名占比小的样本因此损失细节，误差分析里专门提过。
            im = load_gray(p).resize((size, size), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0          # 归一到 0~1
            # 灰度图复制成 3 通道，才能喂给按 RGB 预训练的 ResNet18
            xs.append(torch.from_numpy(arr).unsqueeze(0).repeat(3, 1, 1))
        x = (torch.stack(xs) - MEAN) / STD                          # ImageNet 标准化
        # 输出再做 L2 归一化：之后余弦相似度就等于内积，打分阶段不用反复算范数
        out.append(torch.nn.functional.normalize(net(x), dim=1).numpy())
    return np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="图片目录")
    ap.add_argument("--out", required=True, help="输出 npz 路径")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张（调试）")
    args = ap.parse_args()

    # 按文件名排序，保证 npz 里的顺序稳定、可与其他库/标签表按名对索引
    files = sorted(Path(args.images).glob("*.png"))
    if args.limit:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"{args.images} 下没有 png")

    net = FeatureNet().eval()          # eval 关掉 BN 的滑动更新与 Dropout
    feats = extract(files, net)
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, filenames=np.array([p.name for p in files]), feats=feats)
    print(f"{len(files)} 张 -> {dst}  {feats.shape}")


if __name__ == "__main__":
    main()
