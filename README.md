# EDHNet: Edge-Enhanced Shadow Detection Method for Remote Sensing Images

## 📖 项目简介
本项目是论文 **《Edge-Enhanced Shadow Detection Method for Remote Sensing Images》** 的非官方/官方代码实现。

在遥感图像中，复杂的背景和多样的阴影特征给阴影边缘检测带来了巨大挑战。为了解决这些问题并提升检测性能，我们提出了 **EDHNet**（边缘增强阴影检测网络）。该模型专注于高精度地提取和细化阴影边缘，尤其擅长处理不规则的复杂阴影边界。

## ✨ 核心网络模块
* **Sobel Layer (索贝尔层)**：有效提取图像梯度信息，增强边缘特征表示。
* **Edge Refinement (ER, 边缘细化模块)**：专为优化不规则形状边缘的检测而设计，显著提高处理复杂阴影边界的能力。
* **Multi-Scale Feature Enhancement (MSFE, 多尺度特征增强模块)**：聚合不同区域的上下文信息，使网络能够捕获全局和多尺度特征，同时保留关键细节并过滤无关信息。
* **Detail Local Module (DLM, 细节局部模块)**：在编码器的各个阶段将局部位置信息嵌入通道注意力中，在不增加显著计算开销的情况下捕获更广泛的上下文信息。

## 📊 性能表现
在 AISD 测试集上，EDHNet 取得了领先的性能，超越了现有最先进的方法：

| 评估指标 | 分数 |
| :--- | :--- |
| **OA (总体精度)** | 97.41% |
| **F1 Score** | 93.92% |
| **Precision (精确率)** | 93.76% |
| **IOU (交并比)** | 88.60% |
| **BER (平衡错误率)** | 3.76% |

## 📁 目录结构
* `backbones/`：主干网络代码。
* `model2/`：EDHNet 模型核心结构定义（包含 Sobel, ER, MSFE, DLM 模块）。
* `utils/`：工具函数、评估指标和数据加载脚本。
* `make_dataset.py`：数据集预处理与切分脚本。
* `train.py`：模型训练主脚本。
* `predict_single.py`：单张图像推理预测脚本。

## 🚀 快速开始

**1. 数据集准备**
本项目使用 AISD 数据集进行训练和评估。请下载数据集后，使用 `make_dataset.py` 进行数据预处理和图像切块提取。

**2. 模型训练**
配置好环境和数据路径后，运行以下命令开始训练：
`python train.py`

**3. 模型推理**
使用训练好的权重对新图像进行阴影检测：
`python predict_single.py`
