"""
生成字号更大、更清晰的「图 1 实验整体流程」高清版。
用于把已交付 Word/PDF 中的流程图替换为更易读的版本，不改变原有生成链路。
输出：figures/fig8_flowchart_hd.png（dpi 350）
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "results/meta.json").read_text(encoding="utf-8"))

_avail = {f.name for f in font_manager.fontManager.ttflist}
_cn = next((f for f in ["Microsoft YaHei", "SimHei", "SimSun",
                        "Noto Sans CJK SC"] if f in _avail), None)
plt.rcParams["font.sans-serif"] = [_cn, "DejaVu Sans"] if _cn else ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

g = META["groups"]
steps = [
    ("1  数据准备", f"MNIST 60k/10k\n固定划分，验证 {META['data']['used_val'] // 1000}k"),
    ("2  预处理", "标准化 28×28 灰度\n增强仅用于指定消融"),
    ("3  三种模型", "Softmax 线性 / MLP 非线性\nCNN 局部感受野"),
    ("4  主对比 A", f"3 模型×{len(g['main']['seeds'])} 种子×{g['main']['epochs']}ep\n{g['main']['n_train']} 张训练图"),
    ("5  消融 B", f"{len(g['ablation']['variants'])} 变体×{len(g['ablation']['seeds'])} 种子\n结构 + 训练策略"),
    ("6  数据量 C", f"{len(g['curve']['n_train_list'])} 规模×3 模型\n检验数据量依赖"),
    ("7  评估与分析", "P/R/F1、混淆矩阵\n错分案例、过拟合差"),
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
        linewidth=1.2, edgecolor="#333333", facecolor="#ffffff"))
    ax.text(x + w / 2, y + h * 0.74, title, ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="#000000")
    ax.text(x + w / 2, y + h * 0.34, desc, ha="center", va="center",
            fontsize=8.8, color="#000000", linespacing=1.3)
    nxt = (row1[i + 1] if i < 3 else (row2[i - 4 + 1] if 4 <= i < 6 else None))
    if nxt:
        ax.annotate("", xy=(nxt[0] - 0.006, y + h / 2),
                    xytext=(x + w + 0.006, y + h / 2),
                    arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.4))
ax.annotate("", xy=(0.5, 0.50), xytext=(0.5, 0.545),
            arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5))
ax.set_title(f"实验整体流程（三组实验，共 {META['total_runs']} 次训练）",
             fontsize=14, fontweight="bold", pad=8)

out = ROOT / "figures/fig8_flowchart_hd.png"
fig.savefig(out, dpi=350, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved", out, out.stat().st_size // 1024, "KB")
