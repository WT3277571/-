"""
读取真实实验结果，生成报告所需的全部配图与关键数值。

输出 figures/*.png（dpi=200）以及 results/key_numbers.json
（报告中出现的每一个数字都从这里自动读取，不手写、不编造）。
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

from common import BASE_SEED, DATA_DIR, FIGURES_DIR, N_TEST, RESULTS_DIR, load_json
from models import VARIANTS
from run_experiments import (ABL_EPOCHS, ABL_N_TRAIN, ABL_SEEDS, ABL_VARIANTS,
                            CURVE_EPOCHS, CURVE_MODELS, CURVE_NS,
                            MAIN_EPOCHS, MAIN_MODELS, MAIN_N_TRAIN,
                            MAIN_SEEDS, MODEL_LABELS)

_avail = {f.name for f in font_manager.fontManager.ttflist}
_cn = next((f for f in ["Microsoft YaHei", "SimHei", "SimSun",
                        "Noto Sans CJK SC"] if f in _avail), None)
plt.rcParams["font.sans-serif"] = [_cn, "DejaVu Sans"] if _cn else ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def T(cn: str, en: str) -> str:
    return cn if _cn else en


def pick(runs, **cond):
    return [r for r in runs if all(r.get(k) == v for k, v in cond.items())]


def mean_std(records, key="final_test_acc"):
    a = np.array([r[key] for r in records], dtype=float)
    return float(a.mean()), (float(a.std(ddof=1)) if len(a) > 1 else 0.0)


def curve_stats(records, key):
    arr = np.array([r["history"][key] for r in records], dtype=float)
    return arr.mean(axis=0), arr.std(axis=0, ddof=1)


def savefig(fig, name):
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("figure:", path, flush=True)


COLORS = {"softmax": "#718096", "mlp": "#2b6cb0", "cnn": "#2f855a"}
SHORT = {"softmax": "Softmax", "mlp": "MLP", "cnn": "CNN"}
KIND_COLOR = {"参照": "#718096", "结构": "#2b6cb0", "策略": "#dd6b20"}


# ---------------------------------------------------------------------------
def fig_training_curves(runs, key):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
    ax = axes[0]
    for m in MAIN_MODELS:
        rs = pick(runs, group="main", model=m)
        mu, sd = curve_stats(rs, "test_acc")
        ep = np.arange(1, len(mu) + 1)
        ax.plot(ep, mu, marker="o", ms=3, color=COLORS[m], label=SHORT[m])
        ax.fill_between(ep, mu - sd, mu + sd, color=COLORS[m], alpha=0.15)
    ax.set_xlabel(T("训练轮次 (epoch)", "Epoch"))
    ax.set_ylabel(T("测试集准确率", "Test accuracy"))
    ax.set_title(T("(a) 三种模型测试准确率（5 次重复，均值±标准差）",
                   "(a) Test accuracy, 5 runs, mean±SD"))
    ax.grid(alpha=0.3); ax.legend(fontsize=9)

    ax = axes[1]
    rs = pick(runs, group="main", model="cnn")
    ep = np.arange(1, MAIN_EPOCHS + 1)
    for k, c, lab in [("train_acc", "#2b6cb0", T("训练集", "Train")),
                      ("val_acc", "#dd6b20", T("验证集", "Validation")),
                      ("test_acc", "#2f855a", T("测试集", "Test"))]:
        mu, sd = curve_stats(rs, k)
        ax.plot(ep, mu, marker="o", ms=3, color=c, label=lab)
        ax.fill_between(ep, mu - sd, mu + sd, color=c, alpha=0.12)
    ax.set_xlabel(T("训练轮次 (epoch)", "Epoch"))
    ax.set_ylabel(T("准确率", "Accuracy"))
    ax.set_title(T("(b) CNN 的训练 / 验证 / 测试准确率",
                   "(b) CNN train / val / test accuracy"))
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout()
    savefig(fig, "fig1_training_curves.png")

    for m in MAIN_MODELS:
        rs = pick(runs, group="main", model=m)
        key["main"][m]["mean_converge_epoch"] = round(float(np.mean(
            [r["converge_epoch"] for r in rs])), 1)
        key["main"][m]["mean_best_epoch"] = round(float(np.mean(
            [r["best_epoch"] for r in rs])), 1)
        key["main"][m]["mean_test_acc"] = round(mean_std(rs)[0], 4)


def fig_model_comparison(runs, key):
    means, stds = [], []
    for m in MAIN_MODELS:
        rs = pick(runs, group="main", model=m)
        mu, sd = mean_std(rs)
        means.append(mu); stds.append(sd)
        d = key["main"][m]
        d.update({
            "test_acc_mean": round(mu, 4), "test_acc_std": round(sd, 4),
            "train_acc_mean": round(float(np.mean(
                [r["final_train_acc"] for r in rs])), 4),
            "val_acc_mean": round(float(np.mean(
                [r["final_val_acc"] for r in rs])), 4),
            "gap": round(float(np.mean(
                [r["final_train_acc"] - r["final_test_acc"] for r in rs])), 4),
            "macro_precision": round(float(np.mean(
                [r["macro_precision"] for r in rs])), 4),
            "macro_recall": round(float(np.mean(
                [r["macro_recall"] for r in rs])), 4),
            "macro_f1": round(float(np.mean([r["macro_f1"] for r in rs])), 4),
            "params": int(rs[0]["params"]),
            "mean_time_s": round(float(np.mean([r["total_time"] for r in rs])), 2),
            "mean_epoch_time_s": round(float(np.mean(
                [r["mean_epoch_time"] for r in rs])), 3),
            "inference_ms": round(float(np.mean(
                [r["inference_ms"] for r in rs])), 1),
        })
    key["gain_cnn_over_softmax"] = round(means[2] - means[0], 4)
    key["gain_cnn_over_mlp"] = round(means[2] - means[1], 4)

    # 配对 t 检验（同一批种子下两两比较，检验差异是否显著）
    from scipy import stats
    accs = {m: np.array([r["final_test_acc"] for r in pick(runs, group="main", model=m)])
            for m in MAIN_MODELS}
    key["ttest"] = {}
    for a, b in [("cnn", "mlp"), ("cnn", "softmax"), ("mlp", "softmax")]:
        tstat, pval = stats.ttest_rel(accs[a], accs[b])
        key["ttest"][f"{a}_vs_{b}"] = {
            "t": round(float(tstat), 3), "p": round(float(pval), 8)}

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar([SHORT[m] for m in MAIN_MODELS], means, yerr=stds, capsize=6,
                  color=[COLORS[m] for m in MAIN_MODELS],
                  edgecolor="black", linewidth=0.6, width=0.55)
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.008, f"{m:.4f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel(T("测试集准确率（5 次重复，均值±标准差）",
                    "Test accuracy (5 runs, mean±SD)"))
    ax.set_title(T("三种模型的分类准确率对比",
                   "Classification accuracy of the three models"))
    ax.set_ylim(min(means) - 0.06, min(1.0, max(means) + 0.06))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    savefig(fig, "fig2_model_comparison.png")


def fig_learning_curve(runs, key):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for m in MAIN_MODELS:
        ys = [pick(runs, group="curve", model=m, n_train=n)[0]["final_test_acc"]
              for n in CURVE_NS]
        ax.plot(CURVE_NS, ys, marker="o", color=COLORS[m], label=SHORT[m])
        key["curve"][m] = [round(float(v), 4) for v in ys]
    ax.set_xscale("log")
    ax.set_xticks(CURVE_NS, [f"{n // 1000}k" for n in CURVE_NS])
    ax.set_xlabel(T("训练样本数（对数轴）", "Number of training samples (log)"))
    ax.set_ylabel(T("测试集准确率", "Test accuracy"))
    ax.set_title(T("训练数据量对三种模型的影响（12 epochs）",
                   "Effect of training set size (12 epochs)"))
    ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.tight_layout()
    savefig(fig, "fig3_learning_curve.png")
    key["curve_ns"] = CURVE_NS
    # 不同数据规模下的领先幅度与各自提升幅度（结论方向由数据决定，不预设）
    key["gain_cnn_at_2k"] = round(key["curve"]["cnn"][0]
                                  - key["curve"]["softmax"][0], 4)
    key["gain_cnn_at_55k"] = round(key["curve"]["cnn"][-1]
                                   - key["curve"]["softmax"][-1], 4)
    key["gain_cnn_over_mlp_at_2k"] = round(key["curve"]["cnn"][0]
                                           - key["curve"]["mlp"][0], 4)
    key["gain_cnn_over_mlp_at_55k"] = round(key["curve"]["cnn"][-1]
                                            - key["curve"]["mlp"][-1], 4)
    key["curve_lift"] = {
        m: round(key["curve"][m][-1] - key["curve"][m][0], 4)
        for m in MAIN_MODELS}
    key["gain_cnn_softmax_series"] = [
        round(key["curve"]["cnn"][i] - key["curve"]["softmax"][i], 4)
        for i in range(len(CURVE_NS))]


def fig_ablation(runs, key):
    base_mu = mean_std(pick(runs, group="ablation", model="cnn_base"))[0]
    means, stds, labels, colors = [], [], [], []
    for v in ABL_VARIANTS:
        rs = pick(runs, group="ablation", model=v)
        mu, sd = mean_std(rs)
        means.append(mu); stds.append(sd)
        labels.append(VARIANTS[v]["label"])
        colors.append(KIND_COLOR[VARIANTS[v]["kind"]])
        key["ablation"][v] = {
            "label": VARIANTS[v]["label"], "kind": VARIANTS[v]["kind"],
            "desc": VARIANTS[v]["desc"],
            "test_acc_mean": round(mu, 4), "test_acc_std": round(sd, 4),
            "delta_vs_base": round(mu - base_mu, 4),
            "gap": round(float(np.mean(
                [r["final_train_acc"] - r["final_test_acc"] for r in rs])), 4),
            "params": int(rs[0]["params"]),
            "mean_time_s": round(float(np.mean(
                [r["total_time"] for r in rs])), 2),
        }
    key["ablation_base"] = round(base_mu, 4)

    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    x = np.arange(len(ABL_VARIANTS))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors,
                  edgecolor="black", linewidth=0.5, width=0.62)
    ax.axhline(base_mu, ls="--", color="#c53030", lw=1.2,
               label=T("CNN 基线", "CNN baseline"))
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.004, f"{m:.3f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel(T("测试集准确率（3 次重复，均值±标准差）",
                    "Test accuracy (3 runs, mean±SD)"))
    ax.set_title(T("CNN 消融实验：结构与训练策略的作用",
                   "CNN ablation: architecture and training strategy"))
    lo = min(means) - 0.03
    ax.set_ylim(max(0, lo), min(1.0, max(means) + 0.035))
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout()
    savefig(fig, "fig4_ablation.png")


def fig_gap_regularization(runs, key):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))
    ax = axes[0]
    gaps, es = [], []
    for m in MAIN_MODELS:
        rs = pick(runs, group="main", model=m)
        g = [r["final_train_acc"] - r["final_test_acc"] for r in rs]
        gaps.append(float(np.mean(g))); es.append(float(np.std(g, ddof=1)))
    ax.bar([SHORT[m] for m in MAIN_MODELS], gaps, yerr=es, capsize=6,
           color=[COLORS[m] for m in MAIN_MODELS], edgecolor="black",
           linewidth=0.6, width=0.55)
    for i, g in enumerate(gaps):
        ax.text(i, g + 0.0015, f"{g * 100:.2f}pp", ha="center", fontsize=9)
    ax.set_ylabel(T("训练准确率 − 测试准确率", "Train acc − test acc"))
    ax.set_title(T("(a) 三种模型的过拟合程度（5 次重复）",
                   "(a) Overfitting gap of the three models"))
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    reg = ["cnn_base", "cnn_dropout", "cnn_wd", "cnn_aug"]
    vals = [key["ablation"][v]["gap"] for v in reg]
    labs = [VARIANTS[v]["label"] for v in reg]
    cols = [KIND_COLOR["参照"]] + [KIND_COLOR["策略"]] * 3
    ax.bar(labs, vals, color=cols, edgecolor="black", linewidth=0.6, width=0.55)
    for i, g in enumerate(vals):
        ax.text(i, g + 0.0015, f"{g * 100:.2f}pp", ha="center", fontsize=8.5)
    ax.set_ylabel(T("训练准确率 − 测试准确率", "Train acc − test acc"))
    ax.set_title(T("(b) 正则化策略对过拟合的影响",
                   "(b) Effect of regularization on the gap"))
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    savefig(fig, "fig5_gap_regularization.png")


def fig_confusion_perclass(runs, key):
    r0 = pick(runs, group="main", model="cnn", seed=BASE_SEED)[0]
    conf = np.array(r0["confusion"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4),
                             gridspec_kw=dict(width_ratios=[0.9, 1.3]))
    ax = axes[0]
    im = ax.imshow(conf, cmap="Blues")
    ax.set_xlabel(T("预测类别", "Predicted")); ax.set_ylabel(T("真实类别", "True"))
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_title(T("(a) CNN 混淆矩阵", "(a) CNN confusion matrix"))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1]
    x = np.arange(10); w = 0.26
    per_class = {}
    for i, m in enumerate(MAIN_MODELS):
        rr = pick(runs, group="main", model=m, seed=BASE_SEED)[0]
        c = np.array(rr["confusion"], dtype=float)
        acc = np.diag(c) / c.sum(axis=1)
        per_class[m] = [round(float(v), 4) for v in acc]
        ax.bar(x + (i - 1) * w, acc, w, label=SHORT[m], color=COLORS[m],
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x, [str(d) for d in range(10)])
    ax.set_xlabel(T("数字类别", "Digit")); ax.set_ylabel(T("类别准确率", "Per-class accuracy"))
    ax.set_title(T("(b) 三种模型的逐类准确率", "(b) Per-class accuracy"))
    ax.set_ylim(0.85, 1.015); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout()
    savefig(fig, "fig6_confusion_perclass.png")

    off = conf.copy(); np.fill_diagonal(off, 0)
    pairs = []
    for _ in range(6):
        t, p = np.unravel_index(np.argmax(off), off.shape)
        pairs.append({"true": int(t), "pred": int(p), "count": int(off[t, p])})
        off[t, p] = 0
    key["top_confused_pairs"] = pairs
    key["cnn_total_errors"] = int(conf.sum() - np.trace(conf))
    key["per_class_accuracy"] = per_class


def fig_error_cases(error_cases):
    with np.load(DATA_DIR / "mnist.npz") as d:
        xraw = d["x_test"][:N_TEST]
    hi, lo = error_cases["high"], error_cases["low"]
    # 严格按置信度挑选：上排最高 6 个、下排最低 6 个
    hi_order = np.argsort(hi["confidence"])[-6:][::-1]
    lo_order = np.argsort(lo["confidence"])[:6]
    fig, axes = plt.subplots(2, 6, figsize=(10.2, 3.9))
    for row, case, order, color in [(0, hi, hi_order, "#c53030"),
                                    (1, lo, lo_order, "#2b6cb0")]:
        for j, ax in zip(range(6), axes[row]):
            k = int(order[j])
            i, t, p, c = (case["indices"][k], case["true"][k],
                          case["pred"][k], case["confidence"][k])
            ax.imshow(xraw[i], cmap="gray")
            ax.set_title(f"T:{t} P:{p} ({c:.2f})", fontsize=8.5, color=color)
            ax.axis("off")
    fig.text(0.5, 0.99, T("上排：置信度最高的 6 个错分；下排：置信度最低的 6 个错分",
                          "Top: 6 most confident errors; bottom: 6 least confident errors"),
             ha="center", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    savefig(fig, "fig7_error_cases.png")


def fig_flowchart(meta):
    """横向紧凑版流程图（4+3 两行），避免竖版占掉整页。"""
    g = meta["groups"]
    steps = [
        (T("1  数据准备", "1  Data"),
         T("MNIST 60k/10k\n固定划分，验证 5k", "MNIST 60k/10k\nfixed split, 5k val")),
        (T("2  预处理", "2  Preprocess"),
         T("标准化 28×28 灰度\n增强仅用于指定消融", "Normalize 28x28\naug. in one ablation")),
        (T("3  三种模型", "3  Models"),
         T("Softmax 线性 / MLP 非线性\nCNN 局部感受野", "Softmax / MLP / CNN\nlocal receptive fields")),
        (T("4  主对比 A", "4  Main A"),
         T(f"3 模型×{len(g['main']['seeds'])} 种子×{g['main']['epochs']}ep\n{g['main']['n_train']} 张训练图",
           f"3 models x {len(g['main']['seeds'])} seeds\n@55k, 15 epochs")),
        (T("5  消融 B", "5  Ablation B"),
         T(f"{len(g['ablation']['variants'])} 变体×{len(g['ablation']['seeds'])} 种子\n结构 + 训练策略",
           f"{len(g['ablation']['variants'])} variants\nx {len(g['ablation']['seeds'])} seeds")),
        (T("6  数据量 C", "6  Data-size C"),
         T(f"{len(g['curve']['n_train_list'])} 规模×3 模型\n检验数据量依赖",
           f"{len(g['curve']['n_train_list'])} sizes x 3 models")),
        (T("7  评估与分析", "7  Analysis"),
         T("P/R/F1、混淆矩阵\n错分案例、过拟合差", "P/R/F1, confusion\nerror cases, gap")),
    ]
    fig, ax = plt.subplots(figsize=(11.5, 4.0))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    w, h = 0.225, 0.36
    row1 = [(0.012 + i * 0.25, 0.55) for i in range(4)]
    row2 = [(0.137 + i * 0.25, 0.08) for i in range(3)]
    for i, (title, desc) in enumerate(steps):
        x, y = (row1[i] if i < 4 else row2[i - 4])
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            linewidth=1.0, edgecolor="#333333", facecolor="#ffffff"))
        ax.text(x + w / 2, y + h * 0.74, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="#000000")
        ax.text(x + w / 2, y + h * 0.34, desc, ha="center", va="center",
                fontsize=7.0, color="#000000", linespacing=1.3)
        # 行内箭头
        nxt = (row1[i + 1] if i < 3 else (row2[i - 4 + 1] if 4 <= i < 6 else None))
        if nxt:
            ax.annotate("", xy=(nxt[0] - 0.006, y + h / 2),
                        xytext=(x + w + 0.006, y + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.2))
    # 行间向下箭头（表示流程继续）
    ax.annotate("", xy=(0.5, 0.50), xytext=(0.5, 0.545),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.3))
    ax.set_title(T(f"实验整体流程（三组实验，共 {meta['total_runs']} 次训练）",
                   f"Overall pipeline ({meta['total_runs']} training runs)"),
                 fontsize=12, fontweight="bold", pad=8)
    savefig(fig, "fig8_flowchart.png")


def main():
    runs = load_json("runs.json")
    meta = load_json("meta.json")
    error_cases = load_json("error_cases.json")
    env = meta["environment"]
    key = {
        "meta": {
            "total_runs": meta["total_runs"],
            "total_wall_time_s": meta["total_wall_time_s"],
            "torch": env["torch"], "python": env["python"], "os": env["os"],
            "n_train": MAIN_N_TRAIN, "n_val": meta["data"]["used_val"],
            "n_test": meta["data"]["used_test"],
            "train_pool": meta["data"]["train_pool"],
            "main_epochs": MAIN_EPOCHS, "main_seeds": MAIN_SEEDS,
            "abl_epochs": ABL_EPOCHS, "abl_n_train": ABL_N_TRAIN,
            "abl_seeds": ABL_SEEDS, "curve_epochs": CURVE_EPOCHS,
            "batch_size": meta["optimizer"]["batch_size"],
            "lr": meta["optimizer"]["lr"],
        },
        "main": {m: {"label": MODEL_LABELS[m]} for m in MAIN_MODELS},
        "ablation": {}, "curve": {},
        "error_stats": {
            "cnn_total_errors": error_cases["cnn_total_errors"],
            "mis_confidence_mean": error_cases["mis_confidence_mean"],
            "mis_conf_gt_09_frac": error_cases["mis_conf_gt_09_frac"],
            "mis_conf_lt_05_frac": error_cases["mis_conf_lt_05_frac"],
        },
    }
    fig_training_curves(runs, key)
    fig_model_comparison(runs, key)
    fig_learning_curve(runs, key)
    fig_ablation(runs, key)
    fig_gap_regularization(runs, key)   # 依赖 key["ablation"]
    fig_confusion_perclass(runs, key)
    fig_error_cases(error_cases)
    fig_flowchart(meta)
    out = RESULTS_DIR / "key_numbers.json"
    out.write_text(json.dumps(key, indent=2, ensure_ascii=False), encoding="utf-8")
    print("key numbers:", out, flush=True)


if __name__ == "__main__":
    main()
