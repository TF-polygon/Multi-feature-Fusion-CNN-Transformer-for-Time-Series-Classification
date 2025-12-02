import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from train import test_model

import sys

class CryptocurrencyLSTM(nn.Module):
    def __init__(self, input_features: int, hidden_size: int = 128, num_layers: int = 2, num_classes: int = 2):
        super(CryptocurrencyLSTM, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_features, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True, 
            dropout=0.2 if num_layers > 1 else 0
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        
        final_output = h_n[-1] 
        
        output = self.classifier(final_output)
        return output

class ClusterTimeSeriesDataset(Dataset):    
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        
    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        sequence = self.features[idx] 
        sequence = sequence.unsqueeze(0) 
        
        label = self.labels[idx]
        return sequence, label
    
def train_model(model, train_loader, criterion, optimizer, device, num_epochs=10):
    model.train()
    print(f"\n--- Training Started on {device} ---")
    for epoch in range(num_epochs):
        total_loss = 0
        corrects = 0
        total_samples = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            
            _, predicted = torch.max(outputs, 1)
            corrects += (predicted == labels).sum().item()
            total_samples += labels.size(0)

        epoch_loss = total_loss / total_samples
        epoch_acc = corrects / total_samples
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.4f}")

def main(file_path):
    HIDDEN_SIZE = 128
    NUM_LAYERS = 2
    BATCH_SIZE = 32
    NUM_EPOCHS = 30
    LEARNING_RATE = 0.001
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print("\n1. Generating Dummy Data...")
    
    np.random.seed(42)
    data = pd.read_csv(file_path)
    df = pd.DataFrame(data)
    
    df['Cluster_Label'] = df['Cluster_Label'].replace({-1: 1})
    
    print(f"레이블 변환 완료. 고유 레이블: {df['Cluster_Label'].unique()}") 

    below_10 = [f'Time_0{i}' for i in range(1, 10)]
    above_10 = [f'Time_{i}' for i in range(10, 97)]
    features = below_10 + above_10

    X = df[features]
    y = df['Cluster_Label']
    
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, 
        y, 
        test_size=0.2, 
        stratify=y, 
        random_state=123
    )

    y_train_np = y_train.values.astype(np.int64) 
    y_test_np = y_test.values.astype(np.int64)

    train_dataset = ClusterTimeSeriesDataset(X_train, y_train_np)
    test_dataset = ClusterTimeSeriesDataset(X_test, y_test_np)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    print("2. Initializing Model...")
    
    model = CryptocurrencyLSTM(
        input_features=X.values.shape[1], 
        hidden_size=HIDDEN_SIZE, 
        num_layers=NUM_LAYERS, 
        num_classes=2
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    train_model(model, train_loader, criterion, optimizer, device, num_epochs=NUM_EPOCHS)
    test_model(model, test_loader, criterion, device)

    print("\n--- Training Finished Successfully ---")


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print('Usage >> python lstm_train.py [dataset_path]')
    else:
        file_path = str(sys.argv[1])
        main(file_path)
