"""
运行全部真实实验（无任何编造数据）。实验围绕同一个简单选题：
「同一个 10 类手写数字分类任务，模型结构如何影响性能与错误类型」。

实验分三组，组内除声明的自变量外全部配置一致：

  A 主对比   main      3 模型 × 5 随机种子，完整 55000 训练图，15 epochs
  B 消融     ablation  8 个 CNN 变体 × 3 随机种子，10000 训练图，12 epochs
  C 数据量   curve     5 个训练规模 × 3 模型，12 epochs（单种子）

输出（全部落在 results/）：
  runs.json            逐次训练的完整记录（每 epoch 曲线、混淆矩阵、指标）
  summary_main.csv     主对比聚合统计
  summary_ablation.csv 消融聚合统计
  summary_curve.csv    数据量曲线聚合统计
  per_class.csv        每个数字类别的准确率
  error_cases.json     高/低置信度错分样本
  meta.json            数据、环境、配置与耗时
"""
from __future__ import annotations

import csv
import platform
import time
from collections import defaultdict

import numpy as np
import torch

from common import (BASE_SEED, DATA_URL, N_TEST, N_VAL, RESULTS_DIR,
                    TRAIN_POOL, build_split, load_mnist, save_json)
from models import VARIANTS
from train import predict, train_one

BATCH_SIZE = 128
LR = 1e-3

# ---- A 主对比 ----
MAIN_MODELS = ["softmax", "mlp", "cnn"]
MAIN_SEEDS = [BASE_SEED + i for i in range(5)]
MAIN_EPOCHS = 15
MAIN_N_TRAIN = TRAIN_POOL

# ---- B 消融 ----
ABL_VARIANTS = list(VARIANTS.keys())          # 含 cnn_base 作为内部参照
ABL_SEEDS = [BASE_SEED + i for i in range(3)]
ABL_EPOCHS = 12
ABL_N_TRAIN = 10000

# ---- C 数据量 ----
CURVE_NS = [2000, 5000, 10000, 20000, 55000]
CURVE_MODELS = ["softmax", "mlp", "cnn"]
CURVE_EPOCHS = 12
CURVE_SEED = BASE_SEED

MODEL_LABELS = {
    "softmax": "Softmax 回归", "mlp": "MLP", "cnn": "CNN",
    **{k: v["label"] for k, v in VARIANTS.items()},
}


def _agg(records, key):
    a = np.array([r[key] for r in records], dtype=float)
    return float(a.mean()), (float(a.std(ddof=1)) if len(a) > 1 else 0.0)


def write_summary_main(records):
    groups = defaultdict(list)
    for r in records:
        if r["group"] == "main":
            groups[r["model"]].append(r)
    path = RESULTS_DIR / "summary_main.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "n_runs", "test_acc_mean", "test_acc_std",
                    "train_acc_mean", "val_acc_mean", "train_test_gap",
                    "macro_precision", "macro_recall", "macro_f1",
                    "params", "mean_train_time_s", "mean_epoch_time_s",
                    "mean_converge_epoch", "inference_ms"])
        for m in MAIN_MODELS:
            rs = groups[m]
            mu, sd = _agg(rs, "final_test_acc")
            w.writerow([
                m, len(rs), f"{mu:.4f}", f"{sd:.4f}",
                f"{np.mean([r['final_train_acc'] for r in rs]):.4f}",
                f"{np.mean([r['final_val_acc'] for r in rs]):.4f}",
                f"{np.mean([r['final_train_acc'] - r['final_test_acc'] for r in rs]):.4f}",
                f"{np.mean([r['macro_precision'] for r in rs]):.4f}",
                f"{np.mean([r['macro_recall'] for r in rs]):.4f}",
                f"{np.mean([r['macro_f1'] for r in rs]):.4f}",
                int(rs[0]["params"]),
                f"{np.mean([r['total_time'] for r in rs]):.2f}",
                f"{np.mean([r['mean_epoch_time'] for r in rs]):.3f}",
                f"{np.mean([r['converge_epoch'] for r in rs]):.1f}",
                f"{np.mean([r['inference_ms'] for r in rs]):.1f}",
            ])
    return path


def write_summary_ablation(records):
    groups = defaultdict(list)
    for r in records:
        if r["group"] == "ablation":
            groups[r["model"]].append(r)
    path = RESULTS_DIR / "summary_ablation.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["variant", "label", "kind", "n_runs", "test_acc_mean",
                    "test_acc_std", "delta_vs_base", "train_test_gap",
                    "macro_f1", "params", "mean_train_time_s"])
    with path.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        base_mu = _agg(groups["cnn_base"], "final_test_acc")[0]
        for v in ABL_VARIANTS:
            rs = groups[v]
            mu, sd = _agg(rs, "final_test_acc")
            w.writerow([
                v, MODEL_LABELS[v], VARIANTS[v]["kind"], len(rs),
                f"{mu:.4f}", f"{sd:.4f}", f"{mu - base_mu:+.4f}",
                f"{np.mean([r['final_train_acc'] - r['final_test_acc'] for r in rs]):.4f}",
                f"{np.mean([r['macro_f1'] for r in rs]):.4f}",
                int(rs[0]["params"]),
                f"{np.mean([r['total_time'] for r in rs]):.2f}",
            ])
    return path


def write_summary_curve(records):
    path = RESULTS_DIR / "summary_curve.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["n_train", "model", "test_acc", "train_test_gap",
                    "params", "train_time_s"])
        for r in records:
            if r["group"] != "curve":
                continue
            w.writerow([
                r["n_train"], r["model"], f"{r['final_test_acc']:.4f}",
                f"{r['final_train_acc'] - r['final_test_acc']:.4f}",
                r["params"], f"{r['total_time']:.2f}",
            ])
    return path


def write_per_class(records):
    path = RESULTS_DIR / "per_class.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "digit", "correct", "total", "accuracy"])
        for r in records:
            if r["group"] != "main" or r["seed"] != BASE_SEED:
                continue
            conf = np.array(r["confusion"], dtype=float)
            total = conf.sum(axis=1)
            for d in range(10):
                w.writerow([r["model"], d, int(conf[d, d]), int(total[d]),
                            f"{conf[d, d] / total[d]:.4f}"])
    return path


def collect_error_cases(model, split):
    """收集 CNN 的高置信度 / 低置信度错分样本，以及置信度分布统计。"""
    logits = predict(model, split["x_test"])
    probs = torch.softmax(logits, dim=1).max(dim=1).values
    pred = logits.argmax(dim=1)
    mis = (pred != split["y_test"]).nonzero().flatten()
    mis = mis[torch.argsort(probs[mis], descending=True)]
    hi, lo = mis[:12], mis[-12:]

    def pack(sel):
        return {
            "indices": sel.tolist(),
            "pred": pred[sel].tolist(),
            "true": split["y_test"][sel].tolist(),
            "confidence": [round(float(probs[i]), 4) for i in sel],
        }

    mis_probs = probs[(pred != split["y_test"])]
    return {
        "high": pack(hi), "low": pack(lo),
        "cnn_total_errors": int(len(mis)),
        "mis_confidence_mean": round(float(mis_probs.mean()), 4),
        "mis_conf_gt_09_frac": round(float((mis_probs > 0.9).float().mean()), 4),
        "mis_conf_lt_05_frac": round(float((mis_probs < 0.5).float().mean()), 4),
    }


def main():
    t_start = time.perf_counter()
    data = load_mnist()
    print(f"数据：MNIST 60000/10000；验证 {N_VAL}，测试 {N_TEST}，"
          f"训练池 {TRAIN_POOL}（固定划分、嵌套子集）", flush=True)

    records, error_cases = [], {}
    total = (len(MAIN_MODELS) * len(MAIN_SEEDS)
             + len(ABL_VARIANTS) * len(ABL_SEEDS)
             + len(CURVE_NS) * len(CURVE_MODELS))
    done = 0

    def run(group, model, seed, n_train, epochs, tag=""):
        nonlocal done
        split = build_split(data, n_train=n_train, seed=BASE_SEED)
        cfg = dict(model=model, seed=seed, epochs=epochs,
                   batch_size=BATCH_SIZE, lr=LR)
        t0 = time.perf_counter()
        result, mdl = train_one(cfg, split)
        rec = dict(group=group, model=model, seed=seed, n_train=n_train,
                   epochs=epochs, batch_size=BATCH_SIZE, lr=LR)
        rec.update(result)
        rec["wall_time"] = time.perf_counter() - t0
        records.append(rec)
        done += 1
        print(f"[{done:2d}/{total}] {group:<8s} {model:<11s} {tag:<7s} "
              f"seed={seed} n={n_train:<5d} ep={epochs:<2d} "
              f"acc={result['final_test_acc']:.4f} "
              f"gap={result['final_train_acc'] - result['final_test_acc']:.4f} "
              f"params={result['params']:>8d} t={rec['wall_time']:.1f}s",
              flush=True)
        save_json(records, "runs.json")
        return split, mdl

    # ---- A 主对比 ----
    print(f"\n=== A 主对比：{len(MAIN_MODELS)} 模型 × {len(MAIN_SEEDS)} 种子 × "
          f"{MAIN_EPOCHS} epochs @ {MAIN_N_TRAIN} ===", flush=True)
    for m in MAIN_MODELS:
        for s in MAIN_SEEDS:
            split, mdl = run("main", m, s, MAIN_N_TRAIN, MAIN_EPOCHS)
            if m == "cnn" and s == BASE_SEED:
                error_cases = collect_error_cases(mdl, split)

    # ---- B 消融 ----
    print(f"\n=== B 消融：{len(ABL_VARIANTS)} 变体 × {len(ABL_SEEDS)} 种子 × "
          f"{ABL_EPOCHS} epochs @ {ABL_N_TRAIN} ===", flush=True)
    for v in ABL_VARIANTS:
        for s in ABL_SEEDS:
            run("ablation", v, s, ABL_N_TRAIN, ABL_EPOCHS,
                tag=VARIANTS[v]["kind"])

    # ---- C 数据量曲线 ----
    print(f"\n=== C 数据量：{len(CURVE_NS)} 规模 × {len(CURVE_MODELS)} 模型 × "
          f"{CURVE_EPOCHS} epochs ===", flush=True)
    for n in CURVE_NS:
        for m in CURVE_MODELS:
            run("curve", m, CURVE_SEED, n, CURVE_EPOCHS, tag=f"n={n}")

    save_json(error_cases, "error_cases.json")
    write_summary_main(records)
    write_summary_ablation(records)
    write_summary_curve(records)
    write_per_class(records)

    meta = {
        "title": "手写数字识别：Softmax 回归 / MLP / CNN 三种模型的对比与错分分析",
        "data": {
            "name": "MNIST handwritten digits",
            "source_url": DATA_URL,
            "original_split": "60000 train / 10000 test, 28x28 grayscale, 10 classes",
            "used_val": N_VAL, "used_test": N_TEST, "train_pool": TRAIN_POOL,
            "normalization": "(x/255 - 0.1307) / 0.3081",
            "split_note": "固定种子打乱后末 5000 张为验证集；各实验取训练池固定前缀，构成嵌套子集",
        },
        "environment": {
            "os": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__,
            "device": "CPU", "torch_num_threads": 10,
        },
        "optimizer": dict(name="Adam", lr=LR, batch_size=BATCH_SIZE),
        "groups": {
            "main": dict(models=MAIN_MODELS, seeds=MAIN_SEEDS,
                         epochs=MAIN_EPOCHS, n_train=MAIN_N_TRAIN,
                         runs=len(MAIN_MODELS) * len(MAIN_SEEDS)),
            "ablation": dict(variants=ABL_VARIANTS, seeds=ABL_SEEDS,
                             epochs=ABL_EPOCHS, n_train=ABL_N_TRAIN,
                             runs=len(ABL_VARIANTS) * len(ABL_SEEDS)),
            "curve": dict(n_train_list=CURVE_NS, models=CURVE_MODELS,
                          epochs=CURVE_EPOCHS, seed=CURVE_SEED,
                          runs=len(CURVE_NS) * len(CURVE_MODELS)),
        },
        "total_runs": len(records),
        "total_wall_time_s": round(time.perf_counter() - t_start, 1),
    }
    save_json(meta, "meta.json")
    print(f"\n全部完成：{len(records)} 次真实训练，耗时 "
          f"{meta['total_wall_time_s']}s", flush=True)


if __name__ == "__main__":
    main()
