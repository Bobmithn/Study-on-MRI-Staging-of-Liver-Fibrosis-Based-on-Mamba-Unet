import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
import nibabel as nib
from pathlib import Path
import tempfile
import webbrowser
import torch

class LiverFibrosisVisualizer:
    def __init__(self, model):
        self.model = model
        
    def generate_report(self, img_path, pred_stage, confidence, slices=5):
        """生成可视化报告"""
        # 加载原始图像
        img = nib.load(img_path).get_fdata()
        
        # 创建临时HTML文件
        html_path = Path(tempfile.mktemp(suffix='.html'))
        
        # 创建可视化
        fig = plt.figure(figsize=(15, 10))
        gs = gridspec.GridSpec(2, slices+1, width_ratios=[1]*slices + [0.2])
        
        # 显示关键切片
        step = img.shape[2] // (slices+1)
        for i in range(slices):
            ax = fig.add_subplot(gs[0, i])
            slice_idx = (i+1)*step
            ax.imshow(img[:,:,slice_idx], cmap='gray')
            ax.set_title(f"切片 {slice_idx}")
            ax.axis('off')
        
        # 显示预测结果
        ax = fig.add_subplot(gs[1, :slices])
        text_content = f"预测分期: {pred_stage}\n置信度: {confidence:.2%}"
        ax.text(0.5, 0.5, text_content, 
               ha='center', va='center', fontsize=14)
        ax.axis('off')
        
        # 保存为PNG图片
        png_path = Path(tempfile.mktemp(suffix='.png'))
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
        plt.tight_layout()
        plt.savefig(png_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        # 创建HTML包装
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(f'''
            <!DOCTYPE html>
            <html>
            <head>
                <title>肝纤维化分期报告</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 20px; }}
                    h1 {{ color: #333; }}
                    img {{ max-width: 100%; height: auto; }}
                </style>
            </head>
            <body>
                <h1>肝纤维化分期报告</h1>
                <p>预测分期: {pred_stage}</p>
                <p>置信度: {confidence:.2%}</p>
                <img src="{png_path}" alt="可视化报告">
            </body>
            </html>
            ''')
        
        # 打开浏览器显示
        webbrowser.open(f"file://{html_path}")
        return html_path
        
    def visualize_slice(self, volume, slice_idx=32):
        """可视化单个MRI切片"""
        plt.figure(figsize=(10,5))
        plt.imshow(volume[..., slice_idx], cmap='gray')
        plt.title('MRI Slice')
        plt.colorbar()
        plt.show()
        
    def visualize_attention(self, input_tensor):
        """可视化注意力热力图"""
        with torch.no_grad():
            out = self.model(input_tensor.unsqueeze(0))
            features = self.model.encoder3(input_tensor.unsqueeze(0))
            heatmap = features.mean(dim=1).squeeze().cpu().numpy()
            
        plt.figure(figsize=(10,5))
        plt.imshow(heatmap, cmap='jet', alpha=0.5)
        plt.title('Attention Heatmap')
        plt.colorbar()
        plt.show()
        return heatmap
    
    def plot_metrics(self, train_losses, val_accuracies):
        """绘制训练曲线"""
        plt.figure(figsize=(12,4))
        plt.subplot(121)
        plt.plot(train_losses)
        plt.title('Training Loss')
        
        plt.subplot(122)
        plt.plot(val_accuracies)
        plt.title('Validation Accuracy')
        plt.show()