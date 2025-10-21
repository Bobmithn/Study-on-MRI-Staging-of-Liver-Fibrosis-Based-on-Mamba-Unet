import os
import sys
import importlib
import torch
from pathlib import Path

class ModelValidator:
    def __init__(self):
        self.results = {}
        
    def check_dependencies(self):
        """检查所有依赖包"""
        dependencies = {
            'torch': 'torch',
            'nibabel': 'nibabel', 
            'sklearn': 'sklearn',
            'skimage': 'skimage',
            'matplotlib': 'matplotlib',
            'numpy': 'numpy'
        }
        
        missing = []
        for name, package in dependencies.items():
            try:
                importlib.import_module(package)
                self.results[f'dep_{name}'] = 'OK'
            except ImportError:
                missing.append(name)
                self.results[f'dep_{name}'] = 'MISSING'
                
        return len(missing) == 0, missing
    
    def check_model_files(self):
        """检查模型相关文件"""
        required_files = [
            'model/mamba_unet.py',
            'train.py',
            'test.py',
            'data_preprocessing.py',
            'visualization.py'
        ]
        
        missing = []
        for file in required_files:
            if os.path.exists(file):
                self.results[f'file_{Path(file).stem}'] = 'OK'
            else:
                missing.append(file)
                self.results[f'file_{Path(file).stem}'] = 'MISSING'
                
        return len(missing) == 0, missing
    
    def validate_model_architecture(self):
        """验证模型架构完整性"""
        try:
            from model.mamba_unet import SimpleCNN3D
            
            # 测试模型实例化
            model = SimpleCNN3D(in_channels=1, num_classes=5)
            
            # 测试前向传播
            test_input = torch.randn(1, 1, 32, 64, 64)
            output = model(test_input)
            
            assert output.shape == (1, 5), f"输出形状错误: {output.shape}"
            
            self.results['model_architecture'] = 'OK'
            return True, None
            
        except Exception as e:
            self.results['model_architecture'] = f'ERROR: {str(e)}'
            return False, str(e)
    
    def run_validation(self):
        """运行完整验证流程"""
        print("开始模型验证...")
        
        # 检查依赖项
        deps_ok, missing_deps = self.check_dependencies()
        print(f"依赖项检查: {'通过' if deps_ok else '失败'}")
        if missing_deps:
            print(f"缺失依赖: {missing_deps}")
        
        # 检查文件
        files_ok, missing_files = self.check_model_files()
        print(f"文件检查: {'通过' if files_ok else '失败'}")
        if missing_files:
            print(f"缺失文件: {missing_files}")
        
        # 验证模型架构
        model_ok, model_error = self.validate_model_architecture()
        print(f"模型架构验证: {'通过' if model_ok else '失败'}")
        if model_error:
            print(f"模型错误: {model_error}")
        
        # 总体结果
        all_ok = deps_ok and files_ok and model_ok
        self.results['overall'] = 'PASS' if all_ok else 'FAIL'
        
        return all_ok, self.results

def generate_validation_report(validator, results):
    """生成验证报告"""
    report = f"""
肝纤维化分期模型验证报告
==========================

验证时间: {importlib.import_module('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
验证结果: {results['overall']}

详细检查结果:
-------------

依赖项检查:
"""
    
    for key, value in results.items():
        if key.startswith('dep_'):
            report += f"- {key[4:]}: {value}\n"
    
    report += "\n文件检查:\n"
    for key, value in results.items():
        if key.startswith('file_'):
            report += f"- {key[5:]}: {value}\n"
    
    report += f"\n模型架构: {results.get('model_architecture', '未检查')}\n"
    
    return report

if __name__ == "__main__":
    validator = ModelValidator()
    success, results = validator.run_validation()
    
    report = generate_validation_report(validator, results)
    print(report)
    
    # 保存报告
    with open('model_validation_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"验证报告已保存至: model_validation_report.txt")
    print(f"总体结果: {'通过' if success else '失败'}")
    
    sys.exit(0 if success else 1)