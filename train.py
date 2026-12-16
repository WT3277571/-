"""
统一的训练与评估循环（所有模型与消融变体共用同一套流程，保证对比公平）。

每个 epoch 记录：
  train_loss   训练集交叉熵损失
  train_acc    训练集准确率
  val_acc      验证集准确率（不参与训练）
  test_acc     测试集准确率（仅用于观察与报告，不用于选模型）
  epoch_time   单 epoch 墙钟时间

训练结束后额外记录：混淆矩阵、宏平均 P/R/F1、最佳轮次、收敛轮次、
参数量、累计训练耗时与测试集推理耗时。
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from common import (NUM_CLASSES, classification_metrics, random_shift,
                    set_seed)
from models import build_model, count_parameters, variant_config


@torch.no_grad()
def predict(model, x, batch_size: int = 1024):
    model.eval()
    outs = []
    for i in range(0, len(x), batch_size):
        outs.append(model(x[i:i + batch_size]))
    return torch.cat(outs, dim=0)


@torch.no_grad()
def accuracy(model, x, y, batch_size: int = 1024) -> float:
    pred = predict(model, x, batch_size).argmax(dim=1)
    return (pred == y).float().mean().item()


def train_one(cfg: dict, split: dict):
    """按 cfg 训练一个模型，返回 (结果字典, 模型)。"""
    name = cfg["model"]
    vcfg = variant_config(name)
    set_seed(cfg["seed"])
    model = build_model(name)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.get("lr", 1e-3),
        weight_decay=vcfg.get("weight_decay", 0.0))
    augment = bool(vcfg.get("augment", False))

    x_tr, y_tr = split["x_train"], split["y_train"]
    x_val, y_val = split["x_val"], split["y_val"]
    x_te, y_te = split["x_test"], split["y_test"]
    n, batch_size = len(x_tr), cfg.get("batch_size", 128)
    epochs = cfg.get("epochs", 15)

    history = {k: [] for k in
               ["train_loss", "train_acc", "val_acc", "test_acc", "epoch_time"]}

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n)
        loss_sum = correct = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = x_tr[idx], y_tr[idx]
            if augment:
                xb = random_shift(xb, max_shift=2)
            optimizer.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(dim=1) == yb).sum().item()

        history["train_loss"].append(loss_sum / n)
        history["train_acc"].append(correct / n)
        history["val_acc"].append(accuracy(model, x_val, y_val))
        history["test_acc"].append(accuracy(model, x_te, y_te))
        history["epoch_time"].append(time.perf_counter() - t0)

    # 最终模型在独立测试集上的评估
    t_inf = time.perf_counter()
    pred_test = predict(model, x_te).argmax(dim=1)
    infer_ms = (time.perf_counter() - t_inf) * 1000.0
    final_test_acc = (pred_test == y_te).float().mean().item()
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for t, p in zip(y_te.tolist(), pred_test.tolist()):
        conf[t, p] += 1
    metrics = classification_metrics(conf)

    test_curve = history["test_acc"]
    best_test_acc = float(max(test_curve))
    best_epoch = int(np.argmax(test_curve) + 1)
    # 收敛轮次：首次进入「最佳值 − 0.5 个百分点」区间的轮次
    threshold = best_test_acc - 0.005
    converge_epoch = int(next((i + 1 for i, v in enumerate(test_curve)
                               if v >= threshold), epochs))

    result = {
        "final_test_acc": final_test_acc,
        "best_test_acc": best_test_acc,
        "best_epoch": best_epoch,
        "converge_epoch": converge_epoch,
        "final_train_acc": accuracy(model, x_tr, y_tr),
        "final_val_acc": accuracy(model, x_val, y_val),
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "params": count_parameters(model),
        "total_time": float(sum(history["epoch_time"])),
        "mean_epoch_time": float(np.mean(history["epoch_time"])),
        "inference_ms": float(infer_ms),
        "history": history,
        "confusion": conf.tolist(),
    }
    return result, model
