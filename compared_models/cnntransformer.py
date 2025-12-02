import torch
import torch.nn as nn

class CNN_Transformer(nn.Module):
    def __init__(self, num_classes=3, embed_dim=256, num_heads=4, num_layers=2):
        super(CNN_Transformer, self).__init__()
        
        self.cnn_block = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), 
            
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # 2. Feature Projection (임베딩 차원으로 맞추기)
        # 64 채널 x 12 x 12 맵을 -> (12 * 12)개의 토큰 시퀀스로 변환
        self.proj = nn.Conv2d(
            in_channels=64,
            out_channels=embed_dim,
            kernel_size=1 # 1x1 Conv로 채널 수를 embed_dim으로 변경
        ) # Output: embed_dim x 12 x 12
        
        # 3. Positional Encoding: Transformer가 순차 정보를 학습할 수 있도록 함
        # 시퀀스 길이: 12 * 12 = 144
        self.positional_encoding = nn.Parameter(
            torch.randn(1, 144, embed_dim) # (1, Sequence Length, Embedding Dim)
        )
        
        # 4. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=embed_dim * 4, 
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 5. Classification Head
        # Transformer 출력은 (Batch, Seq, Embed_dim)이므로, 평균을 취하여 (Batch, Embed_dim)으로 변환
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        batch_size = x.size(0)
        
        # 1. CNN: 특징 추출
        x = self.cnn_block(x)
        
        # 2. Projection: 채널 수를 임베딩 차원으로 맞춤
        x = self.proj(x) # (Batch, embed_dim, 12, 12)
        
        # 3. Flatten & Transpose for Transformer Input
        # (Batch, embed_dim, 12, 12) -> (Batch, embed_dim, 144) -> (Batch, 144, embed_dim)
        x = x.flatten(2) # Flatten spatial dims: (Batch, embed_dim, 144)
        x = x.transpose(1, 2) # (Batch, 144, embed_dim)
        
        # 4. Add Positional Encoding
        x = x + self.positional_encoding 
        
        # 5. Transformer: 순차적/의존성 학습
        transformer_output = self.transformer_encoder(x) # (Batch, 144, embed_dim)
        
        # 6. Global Average Pooling (or mean)
        # 모든 토큰의 평균을 취하여 최종 피처 벡터 생성
        final_features = torch.mean(transformer_output, dim=1) # (Batch, embed_dim)

        # 7. Classifier
        output = self.classifier(final_features)
        return output
    

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def cnn_transformer():
    return CNN_Transformer(num_classes=3)

if __name__ == '__main__':
    img = torch.randn(16, 3, 48, 48)
    model = cnn_transformer()
    logits = model(img)
    
    print(logits.shape)
    print(count_parameters(model))