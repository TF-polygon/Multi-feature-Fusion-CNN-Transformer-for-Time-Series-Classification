import os
import numpy as np
from datetime import datetime

import sys
import torch
import pandas as pd
from tqdm import tqdm

from torch import nn, optim
from torchvision import datasets, transforms

from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.optim.lr_scheduler import CosineAnnealingLR

from model import mfct_net

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_model(model):
    if model == 'mfct_net':
        return mfct_net()

def get_weight(weight):
    if weight == 'latest':
        return 'weights/10-13_22-45.pt'

def main(input_model, weight, batch_size):
    root = os.path.join(os.getcwd(), 'datasets')
    transform = transforms.Compose([
        transforms.Resize(48),
        transforms.RandomResizedCrop(48, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
    ])
    dataset = datasets.ImageFolder(root=os.path.join(root, 'KmeansDataset-MTF'), transform=transform)
    
    total_size = len(dataset)
    train_size = int(total_size * 0.7)
    val_size = int(total_size * 0.15)
    test_size = total_size - train_size - val_size

    generator = torch.Generator().manual_seed(42)
    _, _, test_dataset = random_split(
        dataset, [train_size, val_size, test_size], generator=generator
    )

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(input_model)
    pt = get_weight(weight)
    model.load_state_dict(torch.load(pt, map_location=device))
    model = model.to(device)

    model.eval()
    test_preds, test_labels, test_results = [], [], []
    test_loss = 0.0
    
    criterion = nn.CrossEntropyLoss()

    print("***** Start testing the model")
    test_progress_bar = tqdm(test_loader, desc=f"Testing --> ", leave=True)
    with torch.no_grad():
        for images, labels in test_progress_bar:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            test_preds.extend(preds.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())

    test_acc = accuracy_score(test_labels, test_preds)
    test_prec = precision_score(test_labels, test_preds, average='macro', zero_division=0)
    test_rec = recall_score(test_labels, test_preds, average='macro', zero_division=0)
    test_results.append({
        "Test Accuracy": test_acc,
        "Test Precision": test_prec,
        "Test Recall": test_rec
    })

    print(f"\n🏁 Test Set Evaluation Result:")
    print(f"Loss = {test_loss / len(test_loader):.4f}, Accuracy = {test_acc:.4f}, Precision = {test_prec:.4f}, Recall = {test_rec:.4f} ")

    train_data_path = 'train_data'
    os.makedirs(train_data_path, exist_ok=True)
    weight_name = datetime.now().strftime("%m-%d_%H-%M")
    
    log_testdf = pd.DataFrame(test_results)
    log_testdf.to_csv(weight_name + "test.csv", index=False)

    print("Successfully save testing results!")

if __name__ == '__main__':
    if len(sys.argv) != 4:
        print("Use: python train.py <model> <weight> <batch size>")
        print("Ex: python train.py cnn latest 64")
    else:
        model = str(sys.argv[1])
        weight = str(sys.argv[2])
        batch = int(sys.argv[3])
        main(model, weight, batch)