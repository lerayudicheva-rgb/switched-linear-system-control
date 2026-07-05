import torch
import torch.nn as nn

class ModeClassifier(nn.Module):
    def __init__(self, input_size=8, hidden_size=64, output_size=3):
        super().__init__()
        
        # ИСПРАВЛЕНО: увеличили hidden_size с 16 до 64
        # input_size=8 потому что добавили дельты
        
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.BatchNorm1d(hidden_size),  # ДОБАВЛЕНО: BatchNorm
            nn.ReLU(),
            nn.Dropout(0.2),              # ДОБАВЛЕНО: Dropout
            
            nn.Linear(hidden_size, hidden_size),
            nn.BatchNorm1d(hidden_size),  # ДОБАВЛЕНО: BatchNorm
            nn.ReLU(),
            nn.Dropout(0.2),              # ДОБАВЛЕНО: Dropout
            
            nn.Linear(hidden_size, output_size)
        )
    
    def forward(self, x):
        return self.net(x)