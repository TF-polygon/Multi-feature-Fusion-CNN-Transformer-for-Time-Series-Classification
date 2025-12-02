import torch
import torch.nn as nn

class CNN_GRU(nn.Module):
    def __init__(self, num_classes=3):
        super(CNN_GRU, self).__init__()
        self.cnn_block = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        gru_input_size = 64 * 12 * 12
        hidden_size = 128
        
        self.gru = nn.GRU(
            input_size=gru_input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )
        
        self.dropout = nn.Dropout(0.5)
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            self.dropout,
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        batch_size = x.size(0)
        x = self.cnn_block(x)
        x = x.view(batch_size, -1)
        x = x.unsqueeze(1) 
        
        gru_out, h_n = self.gru(x)
        
        final_features = h_n.squeeze(0)

        output = self.classifier(final_features)
        return output

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def cnn_gru():
    return CNN_GRU(num_classes=3)

if __name__ == '__main__':
    img = torch.randn(16, 3, 48, 48)
    model = cnn_gru()
    logits = model(img)
    
    print(logits.shape)
    print(count_parameters(model))