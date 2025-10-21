import os
import torch
from data_preprocessing import LiverMRIPreprocessor
from model.mamba_unet import SimpleCNN3D as MambaUNet
from visualization import LiverFibrosisVisualizer

class LiverFibrosisTester:
    def __init__(self, model_path=None):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = MambaUNet(num_classes=5).to(self.device)
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path))
        self.model.eval()
        self.preprocessor = LiverMRIPreprocessor()
        self.visualizer = LiverFibrosisVisualizer(self.model)
        
    def test_single_image(self, img_path, mask_path=None):
        """测试单个MRI图像"""
        try:
            print(f"\n测试文件: {img_path}")
            
            # 获取输入张量
            input_tensor = self.preprocessor.preprocess(img_path, mask_path) if mask_path \
                         else self.preprocessor.load_image(img_path)
            
            if input_tensor is None:
                print("错误: 无法加载输入张量")
                return None
                
            print("\n详细维度调试信息:")
            print(f"预处理输出形状: {input_tensor.shape}")
            print(f"数据类型: {input_tensor.dtype}")
            print(f"设备: {input_tensor.device}")
            
            # 强制转换为5D [B,1,D,H,W]
            print(f"原始输入形状: {input_tensor.shape}")
            input_tensor = input_tensor.reshape(1, 1, *input_tensor.shape[-3:])
            print(f"转换后输入形状: {input_tensor.shape}")
            
            # 验证最终维度
            if input_tensor.dim() != 5 or input_tensor.size(1) != 1:
                print(f"错误: 输入必须是5D且单通道, 实际形状: {input_tensor.shape}")
                return None
                
            print(f"最终模型输入形状: {input_tensor.shape}")
                
            # 模型推理
            with torch.no_grad():
                output = self.model(input_tensor.to(self.device))
                stage = torch.argmax(output).item()
            
            # 生成可视化报告
            report_path = self.visualizer.generate_report(
                img_path, 
                f'F{stage}',
                torch.nn.functional.softmax(output, dim=1)[0].max().item(),
                slices=3  # 只显示3个关键切片
            )
            
            return {
                'stage': f'F{stage}',
                'confidence': torch.nn.functional.softmax(output, dim=1)[0].max().item(),
                'heatmap': heatmap
            }
            
        except Exception as e:
            print(f"测试失败: {str(e)}")
            return None

if __name__ == "__main__":
    tester = LiverFibrosisTester()
    test_file = "C:/010.nii.gz"
    
    if os.path.exists(test_file):
        result = tester.test_single_image(test_file)
        print(f"\n测试结果: {result}")
        if result:
            print(f"分期结果: {result['stage']}")
            print(f"置信度: {result['confidence']:.2%}")
    else:
        print(f"文件不存在: {test_file}")