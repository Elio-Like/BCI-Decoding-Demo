# BCI-Decoding-Demo
# EEG Motor Imagery Decoding & Edge Deployment (BCI)

## 项目简介
本项目基于 PhysioNet 真实 64 通道脑电数据集，实现了从原始信号预处理、深度学习特征提取到边缘端部署的完整闭环。适用于脑机接口（BCI）领域的运动想象（左手/右手）解码。

## 核心功能
1. **数据预处理**：使用 MNE 库进行滤波（1-40Hz）、伪迹去除与 Epochs 切片。
2. **深度学习模型**：基于 PyTorch 搭建 2D CNN，将多通道信号转化为空间-时间图，测试集准确率稳定在 **80.0000%**

## 技术栈
- Python, PyTorch, MNE, ONNX



## 📊 实验结果展示
*(在这里插入你截图图片的链接，后面教你传)*

---
*Created by Jiaxuan Xv | Shenzhen University of Advanced Technology*
