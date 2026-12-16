"""
深度学习课程设计 —— 公共工具模块

研究主题：手写数字识别中 Softmax / MLP / CNN 三种模型结构的对比
本模块提供：数据加载、固定划分、随机种子控制、数据增强、评估指标、结果持久化。
所有随机过程均使用显式种子，保证实验完全可复现。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
for _d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

BASE_SEED = 20261209
N_VAL = 5000              # 验证集（从原 60000 训练图中留出，不参与训练）
N_TEST = 10000            # 完整测试集
TRAIN_POOL = 60000 - N_VAL   # 55000，训练池；各实验取固定前缀构成嵌套子集
NUM_CLASSES = 10
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
NUM_THREADS = 10
DATA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def set_seed(seed: int, threads: int = NUM_THREADS) -> None:
    """固定 Python / NumPy / PyTorch 的随机状态。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)


def load_mnist() -> dict:
    """从本地 mnist.npz 载入 MNIST，做标准化并加上通道维。"""
    path = DATA_DIR / "mnist.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"未找到 {path}，请先下载 MNIST（来源：{DATA_URL}）"
        )
    with np.load(path) as d:
        x_train = d["x_train"].astype(np.float32) / 255.0
        y_train = d["y_train"].astype(np.int64)
        x_test = d["x_test"].astype(np.float32) / 255.0
        y_test = d["y_test"].astype(np.int64)

    x_train = (x_train - MNIST_MEAN) / MNIST_STD
    x_test = (x_test - MNIST_MEAN) / MNIST_STD
    return {
        "x_all": torch.from_numpy(x_train[:, None, :, :].copy()),
        "y_all": torch.from_numpy(y_train),
        "x_test": torch.from_numpy(x_test[:N_TEST, None, :, :].copy()),
        "y_test": torch.from_numpy(y_test[:N_TEST]),
    }


def build_split(data: dict, n_train: int | None = None,
                seed: int = BASE_SEED, n_val: int = N_VAL) -> dict:
    """固定划分：训练池 / 验证集 / 独立测试集。

    用固定种子打乱 60000 张原训练图，末尾 n_val 张作为验证集，其余为训练池。
    各实验取训练池的前 n_train 张，因此不同数据规模之间是嵌套子集，
    且所有实验共用同一次划分，保证对比公平。
    """
    x, y = data["x_all"], data["y_all"]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    pool = idx[:len(y) - n_val]
    va = idx[len(y) - n_val:]
    if n_train is None or n_train > len(pool):
        n_train = len(pool)
    tr = torch.from_numpy(pool[:n_train].astype(np.int64).copy())
    va = torch.from_numpy(va.astype(np.int64).copy())
    return {
        "x_train": x[tr],
        "y_train": y[tr],
        "x_val": x[va],
        "y_val": y[va],
        "x_test": data["x_test"],
        "y_test": data["y_test"],
        "n_train": int(n_train),
    }


def random_shift(x: torch.Tensor, max_shift: int = 2) -> torch.Tensor:
    """轻量数据增强：对 batch 内每张图做独立的随机水平/垂直平移（零填充）。

    用 affine_grid + grid_sample 实现，避免引入 torchvision 依赖。
    """
    b = x.size(0)
    tx = (torch.rand(b) * 2 - 1) * (max_shift / x.size(-1))
    ty = (torch.rand(b) * 2 - 1) * (max_shift / x.size(-2))
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


def classification_metrics(conf: np.ndarray) -> dict:
    """由混淆矩阵计算宏平均 Precision / Recall / F1 与总准确率。"""
    conf = np.asarray(conf, dtype=float)
    tp = np.diag(conf)
    fp = conf.sum(axis=0) - tp
    fn = conf.sum(axis=1) - tp
    eps = 1e-12
    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    f1 = 2 * p * r / (p + r + eps)
    return {
        "accuracy": float(tp.sum() / conf.sum()),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f1.mean()),
    }


def save_json(obj, name: str) -> Path:
    path = RESULTS_DIR / name
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_json(name: str):
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))
