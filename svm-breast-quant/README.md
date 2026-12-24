# 任务 B 实施指南｜在原乳腺肿瘤 SVM 上做量化

**研究问题**　原项目的分类器保留到什么参数精度，既能缩小模型文件，又能维持准确率和恶性识别能力？

[实验报告](report.md) · [测试指标](results/test_metrics.csv) · [文件大小](results/storage.csv) · [测试逐例预测](results/test_predictions.csv)

## 1. 能否沿用原 SVM

**能做量化。** SVM 在推理时读取数值参数，这些参数可以用更短的编码保存。线性 SVM 可量化权重向量。核 SVM 可量化支持向量和带符号的对偶系数。需要针对决策函数实现导出、解码和精度评估。仅把输入数据转成整数，无法说明模型本身压缩了多少。

**题意需单独说明。** B 类正文允许沿用原场景和模型，标题又指定了“神经网络模型量化”。标准 SVM 通过最大间隔优化训练。恰好本仓库复现得到高斯核 SVM，推理可逐项写成单隐层径向基函数网络（RBF 网络），中心和输出系数全部来自原模型。项目实际实现并验证了该网络的前向计算，没有另训分类器。若教师要求的是以神经网络训练算法训练的模型，单靠这种推理等价性无法保证被认可。报告应同时写清训练方法和计算结构。

## 2. 任务目标与执行顺序

| 步骤 | 实施内容 | 检查依据 |
|---|---|---|
| ① 复现旧项目 | 保持原数据源、分层 8∶2 划分、种子 42、训练折内标准化、37 组参数及五折良性 F1 选模 | [原划分及特征顺序](results/split.json)、[搜索结果](results/grid_search.csv) |
| ② 建立 FP32 基线 | 导出原 SVM 的中心、带符号系数、截距、γ 和标准化参数。手写高斯层和线性输出层 | [逐例比对](results/equivalence.csv)要求测试集分类一致，最大决策分数误差 ≤ 0.0001 |
| ③ 降低存储精度 | 每组单独从 FP32 导出 FP16、INT8 到 INT2，按位打包，回读后评分 | [模型目录](models)中的每个 RBQ 文件可独立推理 |
| ④ 预选位宽 | 在 455 条训练样本内部，以固定超参数做五折折外预测，比较各精度 | [验证表](results/oof_metrics.csv)、[预选记录](results/selection.json) |
| ⑤ 统一测试 | 用全部 455 条训练样本拟合的同一份模型，评估各版本在 114 条测试样本上的表现 | 准确率、恶性 Precision/Recall/F1、ROC-AUC、漏判、误报、实际文件大小 |
| ⑥ 解释极限 | 比较验证和测试，逐例检查决策分数跨过 0 的情况，讨论存储与计算开销 | [量化曲线](results/tradeoff.png)、[错例图](results/boundary.png)、[复现记录](results/run.json) |

项目将“相对本阶段 FP32 的准确率下降不超过 1 个百分点，且不新增恶性漏判”设为实验容差。题图没有给出这个阈值。不要看完测试集再修改规则。模型文件大小和存储开销用于满足题目允许的开销比较项，未测芯片速度或能耗。

## 3. 运行

在本目录打开终端，建议新建 Python 3.13 环境。已用 Windows、Python 3.13.9 及 [requirements.txt](requirements.txt) 中的版本跑通。绘图需要中文字体，例如微软雅黑或 Noto Sans CJK SC。

```bash
python -m pip install -r requirements.txt
python run.py
python -m unittest -v test_project
```

第一条安装依赖。第二条调用原始数据脚本和网格搜索，生成数据、模型、CSV、JSON 和两张图。第三条验证量化、推理、指标及选择规则。运行会更新当前项目内的同名结果文件，手写的报告不会随之改写。只重画图时运行 `python plot.py`。不需要下载旧仓库、外部数据或 GPU。

**单独使用量化文件**　下面的例子只需 NumPy、[rbf.py](rbf.py) 和相应模型。输入是原始 30 维特征，按 [split.json](results/split.json) 中的顺序排列，避免重复标准化。

```python
import numpy as np
from rbf import RBFNetwork

model = RBFNetwork.load("models/INT8.rbq")
x = np.loadtxt("datasets/test/X_test.csv", delimiter=",", skiprows=1, max_rows=1, ndmin=2)
score = model.decision_function(x)[0]
print(float(score), "恶性" if score < 0 else "良性")
```

## 4. 与原仓库的关系

基于 [SVM-for-BREAST_CANCER 的提交 38d60fe](https://github.com/loveyanyan4ever/SVM-for-BREAST_CANCER/tree/38d60fe2ff0587efc67d411fb5fc28cebc494e80)。该提交只有训练代码，没有上传训练好的权重。本项目用原流程重新拟合，不声称取得了上一次作业本机保存的模型。

- [original/data.py](original/data.py) 沿用原始数据生成流程。[original/train.py](original/train.py) 只为网格搜索增加可选并行度参数，本次单进程运行。候选集合、评分规则和搜索方法不变。
- [run.py](run.py) 调用原仓库的选模函数，保留 `0=恶性、1=良性`。训练沿用原 `scoring="f1"`，评价时额外以恶性为正类。原先单独演示三个候选和绘制数据样本的环节不影响最终选模，未重复执行。
- [rbf.py](rbf.py) 包含 RBF 前向计算、对称量化和 RBQ 文件读写。[plot.py](plot.py) 读取结果绘图。[test_project.py](test_project.py) 复核实测数据。
- [best_model.joblib](models/best_model.joblib) 保存本次拟合的完整 sklearn 管线。只比较相同推理功能的 RBQ 文件，避免把训练元数据或概率校准器的移除算成量化收益。

## 5. 给后续 AI 的指令

> 以本目录和报告为准，继续沿用原 RBF-SVM。先运行测试并核对结果表，保留原划分、分类阈值、正类约定和实验容差。不要改成 MLP 或 CNN。若进一步研究 INT4 下降的原因，可分别只量化支持向量、只量化输出系数、同时量化两者，用训练集内部验证比较误差来源。扩展实验单列，不能覆盖当前的预选及测试结论。写报告时明确区分 SVM 训练、RBF 网络推理、低位参数存储和 FP32 计算。不编造硬件加速、教师认可或成员贡献。

题图要求 3–4 人一组，邮箱提交。可按原模型复现、量化编码、评估与可视化分工，第四人负责复核与报告整合。按实际贡献填写成员信息。
