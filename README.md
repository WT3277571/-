# 手写数字识别：Softmax 回归 / MLP / CNN 三种模型的对比与错分分析

深度学习课程设计（2026 秋季）技术报告配套代码与实验结果。

## 选题

在 MNIST 上对比线性 Softmax 回归、单隐层 MLP 与小型 CNN，考察「模型结构」对分类性能与错误类型的影响。共三组实验：

- **A 主对比**：3 模型 × 5 个随机种子 × 15 epochs，完整 55,000 张训练图
- **B 消融**：CNN 的 7 个结构与训练策略变体 × 3 种子
- **C 数据量对照**：2k / 5k / 10k / 20k / 55k 五个训练规模 × 3 模型

另含混淆矩阵、逐类准确率与高/低置信度错分案例分析。共 54 次真实训练，全部在普通 CPU 上完成（约 26 分钟）。

## 目录结构

| 路径 | 内容 |
| --- | --- |
| `code/` | 8 个脚本：数据加载与固定划分、模型与消融变体定义、统一训练循环、三组实验组织、图表生成、报告生成、排版辅助 |
| `results/` | 54 次训练的逐轮原始记录 `runs.json`、汇总 CSV、关键数值 `key_numbers.json`、运行日志 |
| `figures/` | 8 张 300 dpi 实验配图 |
| `report.html` | 报告源文件，由 `code/build_report.py` 从结果自动生成 |
| `data/` | 运行时存放 MNIST 数据（不纳入版本控制，见下） |

## 环境

Python 3.13，PyTorch 2.15（CPU），其余依赖见 `requirements.txt`。实验环境为 Windows 10 / CPU / 12 线程。

```bash
pip install -r requirements.txt
```

## 复现步骤

1. 下载 MNIST 到 `data/mnist.npz`（11 MB，Keras 官方托管镜像）：

```bash
mkdir -p data
python -c "import urllib.request; urllib.request.urlretrieve('https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz', 'data/mnist.npz')"
```

2. 按顺序运行（后一步读取前一步的落盘结果）：

```bash
python code/run_experiments.py   # 54 次训练，约 26 分钟（CPU），产出 results/
python code/make_figures.py     # 产出 figures/ 与 results/key_numbers.json
python code/build_report.py     # 产出 report.html（所有数值自动从结果读取）
```

`code/fix_alignment.py`（修正 Word 中表格/图片居中）与 `code/upscale_pdf_images.py`（恢复 PDF 内图像的高清分辨率）为报告排版辅助脚本，仅在生成 docx/PDF 后使用，不影响实验复现。

## 主要结果（A 组，5 次重复，均值 ± 标准差）

| 模型 | 测试准确率 (%) | 参数量 | 累计训练耗时 (s) |
| --- | --- | --- | --- |
| Softmax 回归 | 92.37 ± 0.22 | 7,850 | 5.7 |
| MLP | 97.67 ± 0.09 | 101,770 | 10.3 |
| CNN | **98.86 ± 0.18** | 206,922 | 111.4 |

CNN 对 MLP、Softmax 回归的配对 t 检验 p 值分别为 1.9e-4、1.1e-6。更多消融、数据量与错分分析结果见 `results/`。

## 数据与出处

MNIST（LeCun Y., Bottou L., Bengio Y., Haffner P., *Proceedings of the IEEE*, 1998），数据文件取自 Keras 官方托管镜像。归一化使用的均值 0.1307 / 标准差 0.3081 为 MNIST 社区常用取值。全部数值、曲线与图表均由本地脚本真实运行产生，逐轮原始记录保存在 `results/runs.json`，未使用他人实验结果。

技术报告（Word/PDF）按课程要求通过邮件提交，不在本仓库内。
