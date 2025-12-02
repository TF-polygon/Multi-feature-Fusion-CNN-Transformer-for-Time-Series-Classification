import torch
import torch.nn as nn
import torch.nn.functional as F

class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class CNN2D(nn.Module):
    def __init__(self):
        super(CNN2D, self).__init__()
        
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

        self.dropout = nn.Dropout(0.5)

        self.classifier = nn.Sequential(
            nn.Linear(64 * 8 * 8, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            self.dropout,
            nn.Linear(128, 10)
        )

        
    def forward(self, x):
        x = self.conv_block(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

class CNN1D(nn.Module):
    def __init__(self, input_features: int, seq_len: int, num_classes: int = 2):
        super(CNN1D, self).__init__()

        self.conv_block = nn.Sequential(
            # 입력: (Batch, input_features, seq_len)
            nn.Conv1d(in_channels=input_features, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            Flatten() # 선형 레이어 진입 전 텐서를 1차원으로 펼침
        )
        with torch.no_grad():
            dummy_input = torch.zeros(1, input_features, seq_len)
            self.flatten_size = self.conv_block(dummy_input).numel()
        
        self.classifier = nn.Sequential(
            nn.Linear(self.flatten_size, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv_block(x)
        x = self.classifier(x)
        return x

def cnn():
    return CNN2D()

def cnn1d(input_features, seq_len, num_classes):
    return CNN1D(input_features=input_features, seq_len=seq_len, num_classes=num_classes)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == '__main__':
    img = torch.randn(32, 1, 100)
    model = cnn1d(10, 1, 2)#cnn()
    logits = model(img)

    print(logits.shape)
    print(count_parameters(model)) 
