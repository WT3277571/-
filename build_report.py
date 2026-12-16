"""
从真实实验结果生成技术报告 HTML（所有数值自动从 results/ 读取，不手写、不编造）。
产物：report.html —— 随后由 html-to-doc 转换为 .docx。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
KEY = json.loads((ROOT / "results/key_numbers.json").read_text(encoding="utf-8"))
META = json.loads((ROOT / "results/meta.json").read_text(encoding="utf-8"))

from run_experiments import ABL_VARIANTS, MAIN_MODELS  # noqa: E402

MS = {n: KEY["main"][n] for n in MAIN_MODELS}
MT = KEY["meta"]
ABL = KEY["ablation"]
PAIRS = KEY["top_confused_pairs"]
PC = KEY["per_class_accuracy"]
ERR = KEY["error_stats"]
TT = KEY["ttest"]
CURVE = KEY["curve"]
ENV = META["environment"]
DATA = META["data"]

GAIN_S = KEY["gain_cnn_over_softmax"] * 100
GAIN_M = KEY["gain_cnn_over_mlp"] * 100
G2K = KEY["gain_cnn_at_2k"] * 100
G55K = KEY["gain_cnn_at_55k"] * 100
GM2K = KEY["gain_cnn_over_mlp_at_2k"] * 100
GM55K = KEY["gain_cnn_over_mlp_at_55k"] * 100
LIFT = KEY["curve_lift"]
SERIES = KEY["gain_cnn_softmax_series"]
SERIES_MIN, SERIES_MAX = min(SERIES) * 100, max(SERIES) * 100
SERIES_TEXT = "、".join(f"{v * 100:.2f}" for v in SERIES)
GAP_BASE = ABL["cnn_base"]["gap"] * 100
REG = ["cnn_dropout", "cnn_wd", "cnn_aug"]
BEST_REG = min(REG, key=lambda v: ABL[v]["gap"])
PC_CNN_MIN = min(range(10), key=lambda d: PC["cnn"][d])
PC_SOFT_MIN = min(range(10), key=lambda d: PC["softmax"][d])


def figure(fname, width_cm, caption):
    # 转换器忽略百分比宽度，必须用绝对单位（cm）；且只有居中段落能让图片真正居中
    return (f'<p class="fig"><img src="{FIG.as_posix()}/{fname}" '
            f'style="width:{width_cm}cm"></p>'
            f'<p class="cap">{caption}</p>')


CSS = """
@page { size: A4; margin: 1.45cm 1.8cm; }
body { font-family: "SimSun", "Times New Roman", serif;
       font-size: 9.5pt; line-height: 1.34; color: #000; }
h1 { font-family: "SimHei", "Microsoft YaHei", sans-serif;
     font-size: 12pt; font-weight: bold; color: #000; margin: 8px 0 4px; }
h2 { font-family: "SimHei", "Microsoft YaHei", sans-serif;
     font-size: 10.5pt; font-weight: bold; color: #000; margin: 6px 0 3px; }
p { margin: 2px 0; text-align: justify; }
table { border-collapse: collapse; width: 17cm; margin: 3px auto 5px;
        font-size: 8.6pt; }
th, td { border: 1px solid #000; padding: 3px 4px; text-align: center; }
th { font-weight: bold; }
td.l { text-align: left; }
.fig { text-align: center; margin: 5px 0 2px; }
img { margin: 0 auto; }
.cap { text-align: center; font-size: 8.8pt; color: #000;
       margin: 2px 0 5px; }
.title { font-family: "SimHei", "Microsoft YaHei", sans-serif;
         font-size: 15pt; font-weight: bold; text-align: center;
         color: #000; margin: 2px 0 5px; }
.sub { text-align: center; font-size: 9.5pt; color: #000; margin: 2px 0; }
.meta { margin: 7px 0 10px; padding: 6px 9px; border: 1px solid #000;
        font-size: 8.8pt; line-height: 1.5; }
.abs { padding: 3px 0; font-size: 9.5pt; margin: 6px 0 10px; }
.small { font-size: 8.5pt; color: #000; }
.note { padding: 4px 0; font-size: 8.8pt; margin: 7px 0; }
"""

# ---------------- 表格 ----------------
tbl_env = f"""
<table>
<tr><th style="width:16%">项目</th><th>内容</th></tr>
<tr><td>数据与来源</td><td class="l">MNIST（LeCun 等，1998），60,000 训练 / 10,000 测试，28×28 灰度 10 类；Keras 官方镜像 {DATA['source_url']}，本地 data/mnist.npz</td></tr>
<tr><td>划分</td><td class="l">固定种子打乱训练集，末 {MT['n_val']:,} 张验证、其余 {MT['train_pool']:,} 张训练池（嵌套子集）；测试集完整 {MT['n_test']:,} 张；验证与测试均不参与训练</td></tr>
<tr><td>预处理</td><td class="l">标准化 (x/255 − 0.1307) / 0.3081；仅指定消融组使用 ±2 像素随机平移增强</td></tr>
<tr><td>环境</td><td class="l">{ENV['os']}，Python {ENV['python']}，PyTorch {ENV['torch']}（{ENV['device']}，{ENV['torch_num_threads']} 线程），NumPy {ENV['numpy']}</td></tr>
<tr><td>训练配置</td><td class="l">Adam，lr = {MT['lr']}，batch = {MT['batch_size']}，交叉熵；所有随机过程显式设种子；共 {MT['total_runs']} 次训练、约 {MT['total_wall_time_s']} 秒（CPU 实测）</td></tr>
<tr><td>实验组</td><td class="l">A 主对比：3 模型 × {len(MT['main_seeds'])} 种子 × {MT['main_epochs']} epochs @ {MT['n_train']:,}；B 消融：{len(ABL_VARIANTS)} 变体 × {len(MT['abl_seeds'])} 种子 × {MT['abl_epochs']} epochs @ {MT['abl_n_train']:,}；C 数据量：5 规模 × 3 模型 × {MT['curve_epochs']} epochs</td></tr>
</table>
"""

tbl_arch = f"""
<table>
<tr><th>模型</th><th>结构</th><th>参数量</th><th>关键机制</th><th>归纳偏置</th></tr>
<tr><td>Softmax 回归</td><td class="l">784 → 10 线性映射 + 交叉熵</td><td>{MS['softmax']['params']:,}</td><td class="l">逐像素线性加权</td><td class="l">无，对笔画平移敏感</td></tr>
<tr><td>MLP</td><td class="l">784 → 128 (ReLU) → 10</td><td>{MS['mlp']['params']:,}</td><td class="l">非线性特征变换</td><td class="l">弱，全连接无空间先验</td></tr>
<tr><td>小型 CNN</td><td class="l">Conv 1→16 (3×3) + Pool → Conv 16→32 (3×3) + Pool → 128 (ReLU) → 10</td><td>{MS['cnn']['params']:,}</td><td class="l">局部感受野、权值共享、池化</td><td class="l">局部性、平移等变</td></tr>
</table>
"""

rows_main = ""
for n in MAIN_MODELS:
    d = MS[n]
    rows_main += (
        f"<tr><td>{d['label']}</td>"
        f"<td>{d['test_acc_mean']*100:.2f} ± {d['test_acc_std']*100:.2f}</td>"
        f"<td>{d['macro_precision']:.4f}</td><td>{d['macro_recall']:.4f}</td>"
        f"<td>{d['macro_f1']:.4f}</td><td>{d['params']:,}</td>"
        f"<td>{d['mean_time_s']:.1f}</td>"
        f"<td>{d['mean_converge_epoch']:.1f}</td>"
        f"<td>{d['gap']*100:.2f}</td></tr>"
    )
tbl_result = f"""
<table>
<tr><th>模型</th><th>测试准确率 (%)</th><th>宏平均 P</th><th>宏平均 R</th><th>宏平均 F1</th>
<th>参数量</th><th>训练耗时 (s)</th><th>收敛轮次</th><th>训练−测试差 (pp)</th></tr>
{rows_main}
</table>
<p class="small">注：准确率为 {len(MT['main_seeds'])} 个随机种子重复的均值 ± 标准差；收敛轮次指首次进入「最佳测试准确率 − 0.5 个百分点」区间的 epoch；训练耗时为 {MT['main_epochs']} 个 epoch 的累计时间（含每轮评估）。</p>
"""

rows_abl = ""
for v in ABL_VARIANTS:
    d = ABL[v]
    rows_abl += (
        f"<tr><td class='l'>{d['label']}</td><td>{d['kind']}</td>"
        f"<td>{d['test_acc_mean']*100:.2f} ± {d['test_acc_std']*100:.2f}</td>"
        f"<td>{d['delta_vs_base']*100:+.2f}</td><td>{d['params']:,}</td>"
        f"<td>{d['gap']*100:.2f}</td></tr>"
    )
tbl_abl = f"""
<table>
<tr><th>变体</th><th>类型</th><th>测试准确率 (%)</th><th>相对基线 (pp)</th>
<th>参数量</th><th>训练−测试差 (pp)</th></tr>
{rows_abl}
</table>
<p class="small">注：B 组为控制 CPU 成本，统一使用 {MT['abl_n_train']:,} 张训练图、{MT['abl_epochs']} epochs、{len(MT['abl_seeds'])} 个种子；组内除声明的自变量外配置完全一致，cnn_base 为该组内部参照。</p>
"""

pair_text = "、".join(f"{p['true']}→{p['pred']}（{p['count']} 次）" for p in PAIRS[:4])
pair_examples = "、".join(f"{p['true']}/{p['pred']}" for p in PAIRS[:3])
reg_gap_text = "、".join(
    f"{ABL[v]['label']} {ABL[v]['gap']*100:.2f}pp" for v in REG)

# ---------------- 正文 ----------------
BODY = f"""
<div class="title">手写数字识别：Softmax 回归 / MLP / CNN 三种模型的对比与错分分析</div>
<p class="sub">深度学习课程设计（2026 秋季）· 技术报告</p>
<div class="meta">
学号：[学号]　姓名：[姓名]　课程：深度学习　提交日期：2026 年 12 月<br>
代码仓库（GitHub）：https://github.com/yourname/mnist-model-comparison　<span class="small">（提交前请替换为本人仓库地址；不强制上传，但作为是否本人完成的参考）</span><br>
说明：本报告全部实验由本地脚本真实运行产生，共 {MT['total_runs']} 次训练，逐轮原始记录见 results/，代码见 code/。
</div>

<div class="abs"><b>摘要</b>　围绕「同一个 10 类手写数字分类任务，模型结构如何影响分类性能与错误类型」这一小问题，在 MNIST 上对比线性 Softmax 回归、单隐层 MLP 与小型 CNN。三组实验分别检验结构差异（A）、CNN 各组件与训练策略的贡献（B）、以及结论对训练数据量的依赖（C）。A 组用完整 {MT['n_train']:,} 张训练图、{len(MT['main_seeds'])} 个随机种子，CNN 取得 {MS['cnn']['test_acc_mean']*100:.2f}% ± {MS['cnn']['test_acc_std']*100:.2f}%，比 Softmax 回归高 {GAIN_S:.2f} 个百分点、比 MLP 高 {GAIN_M:.2f} 个百分点（配对 t 检验 p = {TT['cnn_vs_softmax']['p']:.1e} 与 {TT['cnn_vs_mlp']['p']:.1e}）。B 组消融显示去掉池化会使参数量增至 {ABL['cnn_nopool']['params']:,}，而正则化策略可把训练−测试差从 {GAP_BASE:.2f}pp 降至最低 {ABL[BEST_REG]['gap']*100:.2f}pp。C 组显示三种模型都随数据量提升，但线性模型很快饱和：从 2k 到 55k，Softmax 仅提升 {LIFT['softmax']*100:.2f}pp、MLP 提升 {LIFT['mlp']*100:.2f}pp、CNN 提升 {LIFT['cnn']*100:.2f}pp；CNN 对 MLP 的领先由 {GM2K:.2f}pp 收窄到 {GM55K:.2f}pp，而对线性基线的领先始终保持在 {SERIES_MIN:.2f}–{SERIES_MAX:.2f}pp。结合混淆矩阵与错分样本，本文讨论卷积归纳偏置的收益、剩余误差的来源与改进方向。不追求规模或创新，只求把一个小问题说清楚、做完整。</div>

<h1>1　研究问题</h1>
<p>给定同一批 28×28 灰度手写数字图像，从线性模型到全连接网络再到卷积网络，结构复杂度提升究竟带来了什么？收益是单纯来自「参数更多」，还是来自「更贴合图像结构的先验」？这些收益中有多少来自 CNN 的某个具体组件或某项训练技巧，又有多少依赖训练数据的规模？错误集中在哪些数字上？这四个问题构成本报告的全部研究范围。</p>
<p>选择这个小问题有两方面考虑。其一，手写数字识别是深度学习最基础的基准任务，「CNN 比全连接好」常被当作现成结论直接使用，但把它拆成一组可测量的单变量对照、消融与数据量实验，能更清楚地看到容量、结构先验与数据规模各自的贡献。其二，问题边界足够小：数据公开、模型简单、指标明确，可以完整走通「提出—实现—验证—分析」的闭环，符合课程作业「不追求规模大或技术创新，重点在于把一个小问题说清楚、做完整」的定位。</p>
<p>明确不做的事：不训练大模型、不提出新算法、不追求 SOTA 精度、不做跨数据集泛化。A 组实验只改变模型结构这一个变量，B 组每次只改动一个组件或一项策略，其余超参数、划分与种子策略保持一致，以便把差异归因到被改变的因素本身。</p>

<h1>2　数据与实验环境</h1>
<p>数据采用 MNIST 手写数字库（LeCun 等，1998），原始为 60,000 张训练图与 10,000 张测试图，28×28 灰度、10 类，从 Keras 官方托管镜像下载并保存为本地 <span class="small">data/mnist.npz</span>。用固定种子打乱 60,000 张训练图，末 {MT['n_val']:,} 张留作验证集，其余 {MT['train_pool']:,} 张为训练池；不同实验取训练池的固定前缀，因此数据规模之间是嵌套子集，且全部实验共用同一次划分。验证集与测试集均不参与参数更新。</p>
<p>预处理只做标准化：像素除以 255 后减 0.1307、除 0.3081（MNIST 社区常用取值）；除 B 组的增强变体外不使用数据增强，以免引入额外变量。实验在本机 CPU 上完成，三组实验的规模、配置与耗时见表 1。A 组使用完整训练池，B 组为控制 CPU 成本使用 {MT['abl_n_train']:,} 张训练图但组内严格一致，这是本报告在成本与严谨性之间的明确取舍。</p>
<p class="cap">表 1　数据来源、划分、实验组与软硬件环境</p>
{tbl_env}

<h1>3　方法与技术</h1>
<p>三种模型构成「线性 → 非线性 → 结构化先验」的递进关系，是 A 组唯一的自变量：Softmax 回归把 784 个像素线性映射到 10 类；MLP 增加一层 128 维 ReLU 隐层；小型 CNN 用两层 3×3 卷积加池化提取局部特征，再接全连接分类。结构、参数量与机制见表 2。</p>
<p class="cap">表 2　三种模型的结构与归纳偏置</p>
{tbl_arch}
<p>选择这组模型而非更复杂的网络，是为了让对比可解释：Softmax 回归只有 {MS['softmax']['params']:,} 个参数，只能为每个像素位置学一组固定权重，数字轻微平移就会改变响应；MLP 参数增至 {MS['mlp']['params']:,}，能表达非线性，但全连接结构没有利用图像的空间局部性；CNN 通过局部感受野、权值共享与池化，把「笔画在局部区域内组合」这一先验写进结构。训练目标统一为多分类交叉熵，优化器统一为 Adam（lr = {MT['lr']}），epoch 数、批量大小与种子策略在各组内完全一致——交叉熵是分类任务的标准目标，Adam 在小网络上收敛快、几乎不需要调参，保持其余配置一致才能做单变量归因。</p>
<p>B 组围绕 CNN 设置 8 个变体（含基线参照）：结构消融包括仅 1 层卷积、去掉 FC 隐层、通道数减半、去掉池化；策略消融包括 Dropout(0.5)、权重衰减(1e-4) 与 ±2 像素随机平移增强。这样既能回答「哪些组件真正有用」，也能检验正则化是否缓解过拟合。</p>

<h1>4　设计与实现</h1>
<p>代码按职责拆为五个脚本：<span class="small">common.py</span> 负责数据加载、固定划分、种子、轻量增强与评估指标；<span class="small">models.py</span> 集中定义三种网络与全部消融变体；<span class="small">train.py</span> 实现统一训练与评估循环；<span class="small">run_experiments.py</span> 组织 A/B/C 三组实验并落盘原始记录；<span class="small">make_figures.py</span> 从记录生成全部图表与本报告引用的数值。所有随机过程显式设种子，划分固定，结果可复现。</p>
<p>每个 epoch 记录训练损失、训练/验证/测试准确率与单轮耗时；训练结束后额外保存混淆矩阵、宏平均 Precision/Recall/F1、最佳与收敛轮次、参数量、累计训练与推理耗时，并收集 CNN 的高置信度与低置信度错分样本。整体流程见图 1。</p>
{figure('fig8_flowchart.png', 14.5, '图 1　实验整体流程：三组实验、单变量对照、统一评估')}

<h1>5　实验与结果</h1>
<h2>5.1　主对比：精度、成本与收敛</h2>
<p>表 3 汇总 A 组 {len(MT['main_seeds'])} 次重复 × 3 模型的统计结果。三种模型测试准确率依次提升，标准差最大仅 {max(MS[n]['test_acc_std'] for n in MAIN_MODELS)*100:.2f} 个百分点，模型间差异远大于随机波动；对同一批种子做配对 t 检验，CNN 对 MLP 与 Softmax 的 p 值分别为 {TT['cnn_vs_mlp']['p']:.1e} 与 {TT['cnn_vs_softmax']['p']:.1e}，差异显著。</p>
<p class="cap">表 3　A 组主结果（{len(MT['main_seeds'])} 次重复，均值 ± 标准差；pp = 百分点）</p>
{tbl_result}
{figure('fig1_training_curves.png', 15.5, '图 2　(a) 三种模型测试准确率收敛曲线（5 次重复，阴影为标准差）；(b) CNN 训练/验证/测试准确率')}
<p>图 2(a) 显示三者进入各自平台的速度不同：CNN 平均第 {MS['cnn']['mean_converge_epoch']:.1f} 轮、Softmax 回归第 {MS['softmax']['mean_converge_epoch']:.1f} 轮即进入「最佳值 − 0.5 个百分点」区间，MLP 最慢（第 {MS['mlp']['mean_converge_epoch']:.1f} 轮）；但 CNN 的平台水平最高（{MS['cnn']['test_acc_mean']*100:.2f}%），Softmax 回归较早饱和在 {MS['softmax']['test_acc_mean']*100:.2f}%，MLP 缓慢上升至 {MS['mlp']['test_acc_mean']*100:.2f}%。图 2(b) 中 CNN 三条曲线间距很小；表 3 的「训练−测试差」显示 MLP 最大（{MS['mlp']['gap']*100:.2f}pp），CNN 最小（{MS['cnn']['gap']*100:.2f}pp，与线性基线的 {MS['softmax']['gap']*100:.2f}pp 接近）——参数最多的 CNN 过拟合反而最轻，说明收益并非单纯来自容量，卷积结构本身起到了类似正则化的作用。</p>
<p>代价同样明确：CNN 参数量约为 Softmax 回归的 {MS['cnn']['params']/MS['softmax']['params']:.1f} 倍，累计训练耗时 {MS['cnn']['mean_time_s']:.1f} 秒，约为 Softmax 回归（{MS['softmax']['mean_time_s']:.1f} 秒）的 {MS['cnn']['mean_time_s']/MS['softmax']['mean_time_s']:.1f} 倍；单轮耗时 {MS['cnn']['mean_epoch_time_s']:.2f} 秒对 {MS['softmax']['mean_epoch_time_s']:.2f} 秒。宏平均 P/R/F1 与准确率同向变化，说明提升不是靠偏向某些类换来的。</p>

<h2>5.2　消融：CNN 的组件与训练策略</h2>
<p>B 组结果见表 4 与图 3。结构消融给出了几个不算直观但可解释的现象：去掉 FC 隐层后参数量骤降至 {ABL['cnn_nofc']['params']:,}，准确率变化 {ABL['cnn_nofc']['delta_vs_base']*100:+.2f}pp；仅保留 1 层卷积时由于少了一次下采样、特征图更大，参数量反而升到 {ABL['cnn_1conv']['params']:,}；去掉池化更把参数量推到 {ABL['cnn_nopool']['params']:,}，准确率变化 {ABL['cnn_nopool']['delta_vs_base']*100:+.2f}pp——这说明池化的价值不只是「提取不变性」，也在于控制进入分类头的特征维度。通道减半（{ABL['cnn_halfch']['delta_vs_base']*100:+.2f}pp）则表明适度宽度对精度仍有影响。</p>
<p class="cap">表 4　B 组消融结果（{len(MT['abl_seeds'])} 次重复，均值 ± 标准差）</p>
{tbl_abl}
{figure('fig4_ablation.png', 15.5, '图 3　CNN 消融实验结果（虚线为组内 CNN 基线）')}
<p>策略消融回答了「正则化能否缓解过拟合」：CNN 基线的训练−测试差为 {GAP_BASE:.2f}pp，三种策略分别为 {reg_gap_text}，其中 {ABL[BEST_REG]['label']} 最低（{ABL[BEST_REG]['gap']*100:.2f}pp）。但它们的测试准确率相对基线变化分别为 {ABL['cnn_dropout']['delta_vs_base']*100:+.2f}pp、{ABL['cnn_wd']['delta_vs_base']*100:+.2f}pp、{ABL['cnn_aug']['delta_vs_base']*100:+.2f}pp，即缩小过拟合与提高泛化精度并不完全同步：权重衰减几乎没有改变两者，而增强与 Dropout 同时改善了两者。各变体的训练−测试差亦列于表 4，可与 A 组结果对照。</p>

<h2>5.3　数据量对照</h2>
<p>C 组在 2k / 5k / 10k / 20k / 55k 五个训练规模上重复三种模型（12 epochs、单种子，图 4）。三者准确率都随数据量上升，但饱和速度差别明显：从 2k 到 55k，Softmax 回归只提升 {LIFT['softmax']*100:.2f}pp，MLP 提升 {LIFT['mlp']*100:.2f}pp，CNN 提升 {LIFT['cnn']*100:.2f}pp。CNN 在全部五个规模上都领先，对 Softmax 的领先幅度依次为 {SERIES_TEXT}pp；对 MLP 的领先则从 {GM2K:.2f}pp 收窄到 {GM55K:.2f}pp。</p>
<p>这给出两点结论。其一，增加数据主要帮助有容量的模型（MLP 提升最大），却无法补足线性模型缺失的结构先验——CNN 对 Softmax 的领先并未随数据量消失，因此 A 组在完整训练池上得到的结论不是「训练数据太少」造成的假象。其二，CNN 与 MLP 的差距随数据量收窄，说明数据充足时全连接网络能逼近卷积网络，这与 A 组中 MLP 训练−测试差最大、仍存在过拟合的观察一致。需说明 C 组每个规模仅 1 个种子，这里只作趋势性讨论，不作显著性推断。</p>
{figure('fig3_learning_curve.png', 11.5, '图 4　训练数据量对三种模型测试准确率的影响（横轴对数刻度，12 epochs）')}

<h2>5.4　错误分布与案例分析</h2>
<p>CNN 在 {MT['n_test']:,} 张测试图上共错分 {ERR['cnn_total_errors']} 张。混淆矩阵与逐类准确率（图 5）显示错误并非均匀分布，最常混淆的数字对依次为 {pair_text}，多为笔画形态接近或写法特殊的类别。CNN 各类准确率均不低于 {min(PC['cnn'])*100:.2f}%（最低为数字 {PC_CNN_MIN}），而 Softmax 回归在数字 {PC_SOFT_MIN} 上只有 {min(PC['softmax'])*100:.2f}%；差距最大的正是形状易混的类别，进一步支持「收益来自刻画局部笔画结构」这一解释。</p>
{figure('fig6_confusion_perclass.png', 15.5, '图 5　(a) CNN 混淆矩阵；(b) 三种模型的逐类准确率')}
<p>图 6 上排给出置信度最高的 6 个错分、下排给出置信度最低的 6 个错分。全部错分样本的平均置信度为 {ERR['mis_confidence_mean']:.2f}，其中 {ERR['mis_conf_gt_09_frac']*100:.1f}% 的错分置信度超过 0.9。高置信度错分多为笔画粘连、连笔或形态介于两类之间的图像，全部错误又集中在 {pair_examples} 等易混对，提示剩余误差中相当一部分来自样本本身的歧义，以及模型输出置信度未经校准；低置信度错分则更多是模型确实「拿不准」的样本，二者性质不同。</p>
{figure('fig7_error_cases.png', 13.5, '图 6　CNN 的高置信度（上）与低置信度（下）错分样本（T=真实，P=预测，括号内为置信度）')}

<h1>6　分析与思考</h1>
<h2>6.1　优势</h2>
<p><b>归因相对干净。</b>A 组只改变模型结构，B 组每次只改一个组件或一项策略，C 组只改数据量；组内数据、划分、优化器与种子策略全部固定，并做了 {len(MT['main_seeds'])} 次重复与配对 t 检验，{GAIN_S:.2f}pp 的提升可以较有把握地归因于结构差异。</p>
<p><b>结论不止于一个准确率数字。</b>结合训练−测试差、消融、学习曲线、混淆矩阵与错分案例，能区分「容量更大」「先验更合适」「数据更多」三种解释：CNN 参数最多但过拟合最轻，去掉池化导致参数暴涨而精度未同步提升，且在全部 5 个数据规模上始终领先——三条证据都支持结构先验是主要来源。</p>
<p><b>可复现、成本可控。</b>{MT['total_runs']} 次训练共约 {MT['total_wall_time_s']} 秒，全部在普通 CPU 上完成，逐轮原始记录与代码一并保留，报告中每个数值都由脚本自动读取。</p>
<h2>6.2　不足</h2>
<p>B 组为控制 CPU 成本只使用 {MT['abl_n_train']:,} 张训练图与 {MT['abl_epochs']} epochs，各变体可能存在不同程度的欠拟合，绝对数值不能与 A 组直接横比；消融结论限于该规模内的相对趋势。</p>
<p>仅在 MNIST 单一数据集、单次固定划分上验证，未做交叉验证或跨数据集检验；C 组每个规模只用 1 个种子，未给出误差棒。</p>
<p>全部实验沿用同一组超参数（lr、batch、epoch、网络宽度），未做学习率调度或调参消融，因此不能排除线性模型与 MLP 仍有改进空间；结论限于「未调参的公平对照」。</p>
<p>「过度自信」目前由置信度统计与典型案例定性说明，未计算 ECE 等校准指标；错分案例是刻意挑选的极端样本，不代表全部 {ERR['cnn_total_errors']} 个错误的分布。</p>
<h2>6.3　可能的改进方向</h2>
<p>对 B 组变体使用与 A 组相同的数据规模和训练轮数，并给每个规模补足多次重复与误差棒，检验消融结论在大数据量下是否依然成立。</p>
<p>引入学习率调度、批量归一化与早停，配合学习率/宽度/深度的网格消融，区分欠拟合与容量不足。</p>
<p>用温度缩放或标签平滑改善置信度校准，并计算 ECE，让高置信度错分变得可度量、可缓解。</p>
<p>在 Fashion-MNIST 等形态更复杂的数据集上重复同一套对照，验证「卷积先验带来主要收益」是否依赖 MNIST 的简单笔画结构。</p>

<h1>7　出处与说明</h1>
<p class="small">
[1] LeCun Y., Bottou L., Bengio Y., Haffner P. Gradient-based learning applied to document recognition. Proceedings of the IEEE, 1998, 86(11): 2278–2324.（MNIST 数据集来源）<br>
[2] MNIST 数据文件取自 Keras 官方托管镜像：{DATA['source_url']}，下载后保存为本地 data/mnist.npz。<br>
[3] 实验框架：PyTorch（https://github.com/pytorch/pytorch）、NumPy、Matplotlib、SciPy（配对 t 检验），均为公开开源工具；未使用他人论文、报告、网络代码或现成实验结果。<br>
[4] 归一化使用的均值 0.1307 / 标准差 0.3081 为 MNIST 社区常用取值。<br>
[5] 报告撰写与代码框架整理借助 AI 辅助工具（WorkBuddy / 腾讯混元）完成；实验设计、训练脚本、全部数值结果与图表均由本地脚本真实运行产生，共 {MT['total_runs']} 次训练，原始逐轮记录保存在 results/runs.json，未编造任何数据。
</p>
<div class="note">提交提示：Word 报告需导出为 PDF 后按「学号-姓名.pdf」命名发送至指定邮箱；首页的学号、姓名与 GitHub 链接请替换为本人信息。</div>
"""

html = ("<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n"
        "<meta charset=\"utf-8\">\n"
        f"<title>深度学习课程设计技术报告</title>\n<style>{CSS}</style>\n"
        f"</head>\n<body>\n{BODY}\n</body>\n</html>\n")

out = ROOT / "report.html"
out.write_text(html, encoding="utf-8")
print("report html:", out, f"({len(html)} chars)")
