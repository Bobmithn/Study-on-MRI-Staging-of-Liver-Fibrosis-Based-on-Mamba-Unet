import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.nn import CrossEntropyLoss
from sklearn.model_selection import KFold
from model.mamba_unet import SimpleCNN3D as MambaUNet
from data_preprocessing import LiverMRIPreprocessor
import numpy as np

class LiverFibrosisTrainer:
    def __init__(self, num_classes=5, device='cuda'):
        self.device = device
        self.model = MambaUNet(num_classes=num_classes).to(device)
        self.criterion = CrossEntropyLoss()
        self.optimizer = AdamW(self.model.parameters(), lr=1e-4)
        self.preprocessor = LiverMRIPreprocessor()
        
    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0
        
        for batch in loader:
            inputs, labels = batch
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
        return total_loss / len(loader)
    
    def evaluate(self, loader):
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in loader:
                inputs, labels = batch
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        return correct / total
    
    def cross_validate(self, dataset, n_splits=5, epochs=50):
        kf = KFold(n_splits=n_splits)
        results = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(dataset)):
            print(f"Fold {fold+1}/{n_splits}")
            
            train_set = torch.utils.data.Subset(dataset, train_idx)
            val_set = torch.utils.data.Subset(dataset, val_idx)
            
            train_loader = DataLoader(train_set, batch_size=8, shuffle=True)
            val_loader = DataLoader(val_set, batch_size=8)
            
            for epoch in range(epochs):
                train_loss = self.train_epoch(train_loader)
                val_acc = self.evaluate(val_loader)
                print(f"Epoch {epoch+1}: Loss={train_loss:.4f}, Val Acc={val_acc:.4f}")
                
            results.append(val_acc)
            
        return np.mean(results), np.std(results)