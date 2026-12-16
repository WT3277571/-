"""
模型定义：同一个 10 类手写数字分类任务上的三种模型，以及 CNN 的消融变体。

  softmax : 784-10                    线性基线（多项 Logistic 回归）
  mlp     : 784-128-10                单隐层全连接网络（引入非线性）
  cnn     : 2 层卷积 + 池化 + FC      带局部感受野与权值共享的归纳偏置

消融变体（详见 VARIANTS）覆盖「结构」与「训练策略」两类：
  结构：减少卷积层 / 去掉 FC 隐层 / 通道减半 / 去掉池化
  策略：Dropout / 权重衰减 / 随机平移增强
"""
from __future__ import annotations

import torch.nn as nn


class SoftmaxRegression(nn.Module):
    """线性基线：输入展平后直接做 784 -> 10 的线性映射。"""

    def __init__(self, input_dim: int = 784, num_classes: int = 10,
                 dropout: float = 0.0):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.fc(x.reshape(x.size(0), -1))


class MLP(nn.Module):
    def __init__(self, hidden=(128,), dropout: float = 0.0,
                 input_dim: int = 784, num_classes: int = 10):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.reshape(x.size(0), -1))


class SmallCNN(nn.Module):
    """可配置的小型 CNN：卷积层数、通道数、池化、FC 隐层、Dropout 均可调。"""

    def __init__(self, channels=(16, 32), use_pool: bool = True,
                 hidden: int = 128, dropout: float = 0.0,
                 num_classes: int = 10):
        super().__init__()
        feats, prev = [], 1
        for ch in channels:
            feats += [nn.Conv2d(prev, ch, kernel_size=3, padding=1),
                      nn.ReLU(inplace=True)]
            if use_pool:
                feats.append(nn.MaxPool2d(2))
            prev = ch
        self.features = nn.Sequential(*feats)
        # 28 -> 14 -> 7（有池化）或保持 28（无池化）
        spatial = 28 // (2 ** len(channels)) if use_pool else 28
        flat = prev * spatial * spatial

        head = [nn.Flatten()]
        if hidden and hidden > 0:
            head += [nn.Linear(flat, hidden), nn.ReLU(inplace=True)]
            if dropout > 0:
                head.append(nn.Dropout(dropout))
            head.append(nn.Linear(hidden, num_classes))
        else:
            head.append(nn.Linear(flat, num_classes))
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# 三个基础模型
# ---------------------------------------------------------------------------
MODEL_REGISTRY = {
    "softmax": dict(factory=lambda **kw: SoftmaxRegression(**kw),
                    desc="Softmax 784-10（线性）"),
    "mlp":     dict(factory=lambda **kw: MLP(hidden=(128,), **kw),
                    desc="MLP 784-128-10"),
    "cnn":     dict(factory=lambda **kw: SmallCNN(**kw),
                    desc="CNN 2×Conv+Pool+FC128"),
}

# ---------------------------------------------------------------------------
# CNN 消融变体：结构参数 + 训练策略参数，全部集中定义，保证消融可复现
# ---------------------------------------------------------------------------
_BASE = dict(channels=(16, 32), use_pool=True, hidden=128, dropout=0.0,
             weight_decay=0.0, augment=False)

VARIANTS = {
    "cnn_base":    dict(_BASE, label="CNN 基线", kind="参照",
                        desc="2 层卷积 + 池化 + FC128"),
    "cnn_1conv":   dict(_BASE, channels=(16,), label="仅 1 层卷积", kind="结构",
                        desc="去掉第 2 层卷积，检验网络深度"),
    "cnn_nofc":    dict(_BASE, hidden=0, label="去掉 FC 隐层", kind="结构",
                        desc="卷积特征直接线性分类，检验分类头容量"),
    "cnn_halfch":  dict(_BASE, channels=(8, 16), label="通道数减半", kind="结构",
                        desc="卷积通道 16/32 → 8/16，检验宽度"),
    "cnn_nopool":  dict(_BASE, use_pool=False, label="去掉池化", kind="结构",
                        desc="不做下采样，检验池化的作用与代价"),
    "cnn_dropout": dict(_BASE, dropout=0.5, label="Dropout 0.5", kind="策略",
                        desc="FC 隐层后加 Dropout，检验正则化"),
    "cnn_wd":      dict(_BASE, weight_decay=1e-4, label="权重衰减 1e-4", kind="策略",
                        desc="Adam 加 L2 惩罚，检验正则化"),
    "cnn_aug":     dict(_BASE, augment=True, label="随机平移增强", kind="策略",
                        desc="训练时 ±2 像素随机平移，检验数据增强"),
}


def variant_config(name: str) -> dict:
    """返回一个变体的完整配置（含模型构造参数与训练策略参数）。"""
    if name in VARIANTS:
        return dict(VARIANTS[name])
    if name == "cnn":
        return dict(_BASE, label="CNN 基线", kind="基础", desc=MODEL_REGISTRY["cnn"]["desc"])
    if name in ("softmax", "mlp"):
        return dict(model=name, dropout=0.0, weight_decay=0.0,
                    augment=False, label=name, kind="基础", desc="")
    raise ValueError(f"未知模型或变体：{name}")


def build_model(name: str, dropout: float = 0.0) -> nn.Module:
    if name in VARIANTS or name == "cnn":
        cfg = variant_config(name)
        return SmallCNN(channels=cfg["channels"], use_pool=cfg["use_pool"],
                        hidden=cfg["hidden"], dropout=cfg["dropout"])
    if name not in MODEL_REGISTRY:
        raise ValueError(f"未知模型 {name}，可选：{list(MODEL_REGISTRY) + list(VARIANTS)}")
    return MODEL_REGISTRY[name]["factory"](dropout=dropout)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
