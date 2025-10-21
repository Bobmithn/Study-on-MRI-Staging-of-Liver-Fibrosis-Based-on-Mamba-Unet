## 项目概述

本项目是一个基于深度学习的肝纤维化分期模型，专门用于分析MRI医学影像并进行肝纤维化分期诊断。项目采用3D卷积神经网络架构，能够处理NIfTI格式的医学影像数据，实现自动化的肝纤维化分期分类。

## 主要功能

- **医学影像预处理**: 支持NIfTI格式的MRI数据加载、尺寸标准化和内存优化处理
- **3D深度学习模型**: 基于PyTorch的3D CNN架构，适用于体积医学影像分析
- **交叉验证训练**: 支持K折交叉验证，确保模型泛化能力
- **模型性能评估**: 提供详细的验证报告和性能指标
- **结果可视化**: 生成训练过程和预测结果的可视化图表

## 技术栈

### 核心框架
- **PyTorch** ≥ 2.0.0 - 深度学习框架
- **NumPy** ≥ 1.24.0 - 数值计算

### 医学影像处理
- **NiBabel** ≥ 5.0.0 - NIfTI格式医学影像处理
- **scikit-image** ≥ 0.21.0 - 图像处理工具

### 机器学习工具
- **scikit-learn** ≥ 1.3.0 - 机器学习算法和评估工具
- **Matplotlib** ≥ 3.7.0 - 数据可视化

### 工具库
- **pathlib2** ≥ 2.3.0 - 路径操作

## 项目结构

```
src/
├── model/
│   └── mamba_unet.py          # 3D CNN模型架构
├── data_preprocessing.py      # 数据预处理模块
├── train.py                   # 模型训练模块
├── test.py                    # 模型测试模块
├── model_validation.py         # 模型验证模块
├── visualization.py           # 可视化模块
├── requirements.txt           # 依赖包列表
├── model_validation_report.txt # 模型验证报告
└── submission_config.json     # 提交配置
```

## 安装步骤

### 1. 环境要求
- Python 3.8+
- CUDA 11.0+ (GPU训练推荐)
- 至少8GB内存

### 2. 安装依赖
```bash
# 克隆项目
git clone <项目地址>
cd 20251019003923/src

# 安装依赖包
pip install -r requirements.txt
```

### 3. 验证安装
```bash
python model_validation.py
```

如果显示"验证结果: PASS"，则表示环境配置成功。

## 使用方法

### 数据准备
将NIfTI格式的MRI数据文件(.nii, .nii.gz)放置在数据目录中。

### 模型训练
```python
from train import LiverFibrosisTrainer

# 创建训练器实例
trainer = LiverFibrosisTrainer(num_classes=5, device='cuda')

# 开始训练
trainer.train_epoch(data_loader)
```

### 数据预处理
```python
from data_preprocessing import LiverMRIPreprocessor

# 创建预处理器
preprocessor = LiverMRIPreprocessor(target_size=(64, 64, 32))

# 加载和处理图像
image_tensor = preprocessor.load_image('path/to/image.nii.gz')
```

### 模型推理
```python
from model.mamba_unet import SimpleCNN3D

# 加载训练好的模型
model = SimpleCNN3D(num_classes=5)
model.load_state_dict(torch.load('model.pth'))

# 进行预测
with torch.no_grad():
    predictions = model(input_tensor)
```

## 示例代码

### 完整的训练流程
```python
import torch
from torch.utils.data import DataLoader
from data_preprocessing import LiverMRIPreprocessor
from train import LiverFibrosisTrainer

# 数据预处理
preprocessor = LiverMRIPreprocessor()
processed_data = preprocessor.process_dataset('data/')

# 创建数据加载器
dataloader = DataLoader(processed_data, batch_size=4, shuffle=True)

# 训练模型
trainer = LiverFibrosisTrainer()
for epoch in range(100):
    loss = trainer.train_epoch(dataloader)
    print(f'Epoch {epoch+1}, Loss: {loss:.4f}')
```

### 单张图像预测
```python
import torch
from model.mamba_unet import SimpleCNN3D
from data_preprocessing import LiverMRIPreprocessor

# 加载模型和预处理器
model = SimpleCNN3D(num_classes=5)
model.load_state_dict(torch.load('best_model.pth'))
model.eval()

preprocessor = LiverMRIPreprocessor()

# 处理单张图像并进行预测
image_tensor = preprocessor.load_image('patient_mri.nii.gz')
with torch.no_grad():
    output = model(image_tensor.unsqueeze(0))  # 添加batch维度
    predicted_class = torch.argmax(output, dim=1).item()
    
print(f'预测肝纤维化分期: {predicted_class + 1}')
```

## 模型架构

本项目使用3D卷积神经网络架构，具体结构如下：

- **输入层**: 3D医学影像数据 (D×H×W)
- **编码器**: 3层3D卷积 + 批归一化 + ReLU激活 + 最大池化
- **分类头**: 全局平均池化 + 全连接层
- **输出层**: 5个类别的概率分布 (对应肝纤维化5个分期)

## 性能指标

根据验证报告，模型具备以下特性：
- 支持批量处理和多GPU训练
- 内存优化，支持大尺寸医学影像
- 自动尺寸适配和切片数量控制
- 完整的错误处理和日志记录

## 注意事项

1. **内存管理**: 大尺寸MRI图像可能需要调整内存限制参数
2. **数据格式**: 仅支持NIfTI格式的医学影像文件
3. **GPU要求**: 推荐使用GPU进行训练以获得更好的性能
4. **数据隐私**: 处理医疗数据时请遵守相关隐私法规

## 故障排除

### 常见问题
1. **内存不足**: 调整`max_mem_gb`参数或使用图像下采样
2. **依赖冲突**: 使用虚拟环境并严格按照requirements.txt安装
3. **文件格式不支持**: 确保使用标准的NIfTI格式文件

### 获取帮助
如遇问题，请检查`model_validation_report.txt`文件中的详细错误信息。

## 许可证

本项目仅供学习和研究使用。医疗数据的使用请遵守相关法律法规和伦理准则。

## 更新日志

- **2025-10-21**: 项目初始版本发布
- 包含完整的训练、验证和推理流程
- 支持3D医学影像处理和分析
