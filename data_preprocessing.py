import numpy as np
import torch
import nibabel as nib
from skimage.transform import resize
from sklearn.preprocessing import MinMaxScaler

class LiverMRIPreprocessor:
    def __init__(self, target_size=(64, 64, 32)):
        self.target_size = target_size
        self.scaler = MinMaxScaler()
        self.max_mem_gb = 4  # 最大内存限制(GB)
        
    def load_image(self, filepath):
        """安全加载图像，返回5D张量[B,C,D,H,W]"""
        try:
            print(f"加载文件: {filepath}")
            
            if filepath.endswith(('.nii', '.nii.gz', '.img', '.hdr')):
                img = nib.load(filepath)
                data = img.get_fdata()
                print(f"原始数据形状: {data.shape}")
                
                # 检查内存需求
                mem_required = data.size * 4 / (1024**3)  # GB
                if mem_required > self.max_mem_gb:
                    raise MemoryError(f"需要 {mem_required:.2f}GB 内存，超过限制 {self.max_mem_gb}GB")
                
                # 分块处理大体积数据
                if data.shape[0] > 128 or data.shape[1] > 128:
                    print("警告: 大尺寸图像，进行下采样")
                    data = data[::4, ::4, :]  # 增大下采样比例
                
                # 限制切片数量
                if data.shape[2] > 32:
                    print("警告: 切片过多，限制为32层")
                    step = data.shape[2] // 32
                    data = data[:, :, ::step]
                
                # 转换为5D张量 [B,C,D,H,W]
                tensor = torch.from_numpy(data.astype(np.float32))
                print(f"转换前形状: {tensor.shape}")
                
                if tensor.dim() == 3:
                    tensor = tensor.unsqueeze(0).unsqueeze(0)  # [1,1,D,H,W]
                elif tensor.dim() == 4:
                    # 如果已经是4D [C,D,H,W]，添加batch维度
                    tensor = tensor.unsqueeze(0)  # [1,C,D,H,W]
                    if tensor.size(1) > 1:  # 限制通道数为1
                        tensor = tensor[:,0:1,:,:,:]
                else:
                    raise ValueError(f"不支持的输入维度: {tensor.dim()}")
                
                print(f"转换后形状: {tensor.shape}")
                assert tensor.dim() == 5, f"输出必须是5D, 实际是{tensor.dim()}D"
                
                print(f"输出张量形状: {tensor.shape}")
                return tensor
                
            else:
                raise ValueError("仅支持NIfTI格式文件")
        except Exception as e:
            print(f"加载失败: {str(e)}")
            return None

    def load_nifti(self, filepath):
        """加载NIfTI格式的MRI图像"""
        return self.load_image(filepath)
    
    def normalize(self, volume):
        """图像归一化到[0,1]范围"""
        return self.scaler.fit_transform(volume.reshape(-1, 1)).reshape(volume.shape)
    
    def extract_roi(self, volume, mask):
        """提取肝脏ROI区域"""
        return volume * mask
    
    def preprocess(self, img_path, mask_path=None):
        """完整预处理流程，返回5D张量[B,C,D,H,W]"""
        try:
            print(f"开始预处理: {img_path}")
            
            # 1. 加载主图像
            img_tensor = self.load_image(img_path)
            if img_tensor is None:
                print("错误: 主图像加载失败")
                return None
                
            # 2. 归一化处理
            img_data = img_tensor.numpy()
            img_norm = self.normalize(img_data)
            
            # 3. 处理mask（如果提供）
            if mask_path:
                print(f"加载mask: {mask_path}")
                mask_tensor = self.load_image(mask_path)
                if mask_tensor is None:
                    print("错误: mask加载失败")
                    return None
                img_norm = img_norm * mask_tensor.numpy()
                
            # 4. 调整尺寸
            if img_norm.ndim == 3:  # 单通道3D
                processed = resize(img_norm, self.target_size, mode='constant', preserve_range=True)
                tensor = torch.from_numpy(processed[None, None, ...].astype(np.float32))  # [B=1,C=1,D,H,W]
            elif img_norm.ndim == 4:  # 多通道3D
                processed = np.stack([
                    resize(img_norm[..., i], self.target_size, mode='constant', preserve_range=True)
                    for i in range(img_norm.shape[-1])
                ], axis=0)
                tensor = torch.from_numpy(processed[None, ...].astype(np.float32))  # [B=1,C,D,H,W]
            else:
                raise ValueError(f"不支持的输入维度: {img_norm.shape}")
                
            print(f"预处理完成. 输出形状: {tensor.shape}")
            return tensor
            
        except Exception as e:
            print(f"预处理错误: {str(e)}")
            return None