import os
import numpy as np
from datetime import datetime

import sys
import torch
import argparse
import pandas as pd
from tqdm import tqdm

from torch import nn, optim
from torchvision import datasets, transforms

from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, precision_recall_curve
from torch.optim.lr_scheduler import CosineAnnealingLR

from model import mfct_net, mfct_net_doublefeatures, mfct_net_singlefeature, MultiFeatureNPZdataset, DoubleFeatureNPZdataset

from earlystopping import EarlyStopper

def get_model(model, input_size=48, num_classes=2):
    if model == 'mfct_net':
        return mfct_net(input_size, num_classes=num_classes)
    elif model =='mfct_net_doublefeatures':
        return mfct_net_doublefeatures(input_size, num_classes=num_classes)
    elif model == 'mfct_net_singlefeature':
        return mfct_net_singlefeature(input_size, num_classes=num_classes)
    
def export(model, train_logs, valid_logs, test_results=None):
    train_data_path = 'train_data'
    weight_path = 'weights'
    os.makedirs(train_data_path, exist_ok=True)
    os.makedirs(weight_path, exist_ok=True)
    weight_name = datetime.now().strftime("%m-%d_%H-%M")
    torch.save(model.state_dict(), os.path.join(weight_path, weight_name + ".pt"))
    log_df = pd.DataFrame(train_logs)
    log_valdf = pd.DataFrame(valid_logs)

    log_df.to_csv(os.path.join(train_data_path, weight_name + "_train.csv"), index=False)
    log_valdf.to_csv(os.path.join(train_data_path, weight_name + "_valid.csv"), index=False)    


    if test_results:
        log_testdf = pd.DataFrame(test_results)
        log_testdf.to_csv(os.path.join(train_data_path, weight_name + "_test.csv"), index=False)
        print(f"Successfully save training results! filename: [{weight_name}_train.csv, {weight_name}_valid.csv, {weight_name}_test.csv]")     
        return 
    
    print(f"Successfully save training results! filename: [{weight_name}_train.csv, {weight_name}_valid.csv]") 

def export_txt(model, test_labels, test_preds, test_results, dataset):
    base_fname = os.path.basename(dataset)
    dname = base_fname.rstrip('.npz')

    test_results_fname = 'TestResults_' + dname
    test_data_path = 'test_data'
    os.makedirs(test_data_path, exist_ok=True)
    
    y_true_array = np.array(test_labels)
    y_prob_array = np.array(test_preds)

    labels_file = os.path.join(test_data_path, f'{test_results_fname}_labels.npy')
    preds_file = os.path.join(test_data_path, f'{test_results_fname}_preds.npy')
    perform_file = os.path.join(test_data_path, f'{test_results_fname}_perform.txt')

    np.save(labels_file, y_true_array)
    np.save(preds_file, y_prob_array)
    with open(perform_file, 'w') as f:
        f.write(repr(test_results))

def test_model_multifeatures(model, test_loader, criterion, device):
    test_preds, test_labels, test_results = [], [], []
    test_loss = 0.0
    
    print("***** Start testing the model")
    test_progress_bar = tqdm(test_loader, desc=f"Testing the model", leave=True)
    with torch.no_grad():
        for ch1, ch2, ch3, labels in test_progress_bar:
            ch1 = ch1.to(device)
            ch2 = ch2.to(device)
            ch3 = ch3.to(device)
            labels = labels.to(device)

            outputs = model(ch1, ch2, ch3)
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

    return test_labels, test_preds, test_results

def test_model_doublefeatures(model, test_loader, criterion, device):
    test_preds, test_labels, test_results = [], [], []
    test_loss = 0.0
    
    print("***** Start testing the model")
    test_progress_bar = tqdm(test_loader, desc=f"Testing the model", leave=True)
    with torch.no_grad():
        for ch1, ch2, labels in test_progress_bar:
            ch1 = ch1.to(device)
            ch2 = ch2.to(device)
            labels = labels.to(device)

            outputs = model(ch1, ch2)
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

    return test_labels, test_preds, test_results

def test_model(model, test_loader, criterion, device):
    test_preds, test_labels, test_results = [], [], []
    test_loss = 0.0
    
    print("***** Start testing the model")
    test_progress_bar = tqdm(test_loader, desc=f"Testing the model", leave=True)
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

    return test_labels, test_preds, test_results

def dataloader(num_features, batch_size, path):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomErasing(),
    ])
    if num_features == 3:
        dataset = MultiFeatureNPZdataset(path, transform)
    elif num_features == 2:
        dataset = DoubleFeatureNPZdataset(path, transform)
    else:        
        dataset = datasets.ImageFolder(root=path, transform=transform)

    total_size = len(dataset)
    train_size = int(total_size * 0.7)
    val_size = int(total_size * 0.15)
    test_size = total_size - train_size - val_size
    
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size], generator=generator
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

def train_multifeatures(model, epochs, criterion, optimizer, train_loader, val_loader, early_stopper=None, scheduler=None, device=torch.device("cuda")):
    train_logs, valid_logs = [], []
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        progress_bar = tqdm(train_loader, desc=f"Train Epoch [{epoch + 1}/{epochs}]", leave=True)

        for ch1, ch2, ch3, labels in progress_bar:
            ch1 = ch1.to(device)
            ch2 = ch2.to(device)
            ch3 = ch3.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(ch1, ch2, ch3)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            acc = accuracy_score(all_labels, all_preds)
            prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
            rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)

            progress_bar.set_postfix({
                'Loss': f"{loss.item():.4f}",
                'Acc': f"{acc:.4f}",
                'Prec': f"{prec:.4f}",
                'Rec': f"{rec:.4f}"
            })
        if scheduler != None:
            scheduler.step()

        avg_loss = running_loss / len(train_loader)
        final_acc = accuracy_score(all_labels, all_preds)
        final_prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        final_rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)

        train_logs.append({
            "Epoch": epoch + 1,
            "Train Loss": running_loss / len(train_loader),
            "Train Accuracy": final_acc,
            "Train Precision": final_prec,
            "Train Recall": final_rec
        })

        print(f"\nEpoch {epoch + 1}, Summary: Loss = {avg_loss:.4f}, Accuracy = {final_acc:.4f}, Precision = {final_prec:.4f}, Recall = {final_rec:.4f}\n", flush=True)

        model.eval()
        val_preds, val_labels = [], []
        val_loss = 0.0

        valid_progress_bar = tqdm(val_loader, desc=f"Validation Epoch [{epoch + 1}/epochs]", leave=True)

        with torch.no_grad():
            for ch1, ch2, ch3, labels in valid_progress_bar:
                ch1 = ch1.to(device)
                ch2 = ch2.to(device)
                ch3 = ch3.to(device)
                labels = labels.to(device)

                outputs = model(ch1, ch2, ch3)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

                valid_progress_bar.set_postfix({
                    'Loss': f"{loss.item():.4f}",
                    'Acc': f"{accuracy_score(val_labels, val_preds):.4f}",
                    'Prec': f"{precision_score(val_labels, val_preds, average='macro', zero_division=0):.4f}",
                    'Rec': f"{recall_score(val_labels, val_preds, average='macro', zero_division=0):.4f}"
                })

        val_acc = accuracy_score(val_labels, val_preds)
        val_prec = precision_score(val_labels, val_preds, average='macro', zero_division=0)
        val_rec = recall_score(val_labels, val_preds, average='macro', zero_division=0)
        avg_val_loss = val_loss / len(val_loader)
        print(f"✅ Validation Summary: Loss = {avg_val_loss:.4f}, Acc = {val_acc:.4f}, Prec = {val_prec:.4f}, Rec = {val_rec:.4f}\n")
        
        valid_logs.append({
            "Epoch": epoch + 1,
            "Val Loss": val_loss / len(val_loader),
            "Val Accuracy": val_acc,
            "Val Precision": val_prec,
            "Val Recall": val_rec
        })

        if early_stopper != None:
            if early_stopper.check_stop(avg_val_loss):
                print(f"🛑 Early Stopping: Validation loss did not improve for {early_stopper.patience} epochs.")
                break
    
    return train_logs, valid_logs

def train_doublefeatures(model, epochs, criterion, optimizer, train_loader, val_loader, early_stopper=None, scheduler=None, device=torch.device("cuda")):
    train_logs, valid_logs = [], []
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        progress_bar = tqdm(train_loader, desc=f"Train Epoch [{epoch + 1}/{epochs}]", leave=True)

        for ch1, ch2, labels in progress_bar:
            ch1 = ch1.to(device)
            ch2 = ch2.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(ch1, ch2)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            acc = accuracy_score(all_labels, all_preds)
            prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
            rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)

            progress_bar.set_postfix({
                'Loss': f"{loss.item():.4f}",
                'Acc': f"{acc:.4f}",
                'Prec': f"{prec:.4f}",
                'Rec': f"{rec:.4f}"
            })
        if scheduler != None:
            scheduler.step()

        avg_loss = running_loss / len(train_loader)
        final_acc = accuracy_score(all_labels, all_preds)
        final_prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        final_rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)

        train_logs.append({
            "Epoch": epoch + 1,
            "Train Loss": running_loss / len(train_loader),
            "Train Accuracy": final_acc,
            "Train Precision": final_prec,
            "Train Recall": final_rec
        })

        print(f"\nEpoch {epoch + 1}, Summary: Loss = {avg_loss:.4f}, Accuracy = {final_acc:.4f}, Precision = {final_prec:.4f}, Recall = {final_rec:.4f}\n", flush=True)

        model.eval()
        val_preds, val_labels = [], []
        val_loss = 0.0

        valid_progress_bar = tqdm(val_loader, desc=f"Validation Epoch [{epoch + 1}/epochs]", leave=True)

        with torch.no_grad():
            for ch1, ch2, labels in valid_progress_bar:
                ch1 = ch1.to(device)
                ch2 = ch2.to(device)
                labels = labels.to(device)

                outputs = model(ch1, ch2)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

                valid_progress_bar.set_postfix({
                    'Loss': f"{loss.item():.4f}",
                    'Acc': f"{accuracy_score(val_labels, val_preds):.4f}",
                    'Prec': f"{precision_score(val_labels, val_preds, average='macro', zero_division=0):.4f}",
                    'Rec': f"{recall_score(val_labels, val_preds, average='macro', zero_division=0):.4f}"
                })

        val_acc = accuracy_score(val_labels, val_preds)
        val_prec = precision_score(val_labels, val_preds, average='macro', zero_division=0)
        val_rec = recall_score(val_labels, val_preds, average='macro', zero_division=0)
        avg_val_loss = val_loss / len(val_loader)
        print(f"✅ Validation Summary: Loss = {avg_val_loss:.4f}, Acc = {val_acc:.4f}, Prec = {val_prec:.4f}, Rec = {val_rec:.4f}\n")
        
        valid_logs.append({
            "Epoch": epoch + 1,
            "Val Loss": val_loss / len(val_loader),
            "Val Accuracy": val_acc,
            "Val Precision": val_prec,
            "Val Recall": val_rec
        })

        if early_stopper != None:
            if early_stopper.check_stop(avg_val_loss):
                print(f"🛑 Early Stopping: Validation loss did not improve for {early_stopper.patience} epochs.")
                break
    
    return train_logs, valid_logs

def train(model, epochs, criterion, optimizer, train_loader, val_loader, early_stopper=None, scheduler=None, device=torch.device("cuda")):
    train_logs, valid_logs = [], []
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        progress_bar = tqdm(train_loader, desc=f"Train Epoch [{epoch + 1}/{epochs}]", leave=True)

        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            acc = accuracy_score(all_labels, all_preds)
            prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
            rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)

            progress_bar.set_postfix({
                'Loss': f"{loss.item():.4f}",
                'Acc': f"{acc:.4f}",
                'Prec': f"{prec:.4f}",
                'Rec': f"{rec:.4f}"
            })
        if scheduler != None:
            scheduler.step()

        avg_loss = running_loss / len(train_loader)
        final_acc = accuracy_score(all_labels, all_preds)
        final_prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        final_rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)

        train_logs.append({
            "Epoch": epoch + 1,
            "Train Loss": running_loss / len(train_loader),
            "Train Accuracy": final_acc,
            "Train Precision": final_prec,
            "Train Recall": final_rec
        })

        print(f"\nEpoch {epoch + 1}, Summary: Loss = {avg_loss:.4f}, Accuracy = {final_acc:.4f}, Precision = {final_prec:.4f}, Recall = {final_rec:.4f}\n", flush=True)

        model.eval()
        val_preds, val_labels = [], []
        val_loss = 0.0

        valid_progress_bar = tqdm(val_loader, desc=f"Validation Epoch [{epoch + 1}/epochs]", leave=True)

        with torch.no_grad():
            for images, labels in valid_progress_bar:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

                valid_progress_bar.set_postfix({
                    'Loss': f"{loss.item():.4f}",
                    'Acc': f"{accuracy_score(val_labels, val_preds):.4f}",
                    'Prec': f"{precision_score(val_labels, val_preds, average='macro', zero_division=0):.4f}",
                    'Rec': f"{recall_score(val_labels, val_preds, average='macro', zero_division=0):.4f}"
                })

        val_acc = accuracy_score(val_labels, val_preds)
        val_prec = precision_score(val_labels, val_preds, average='macro', zero_division=0)
        val_rec = recall_score(val_labels, val_preds, average='macro', zero_division=0)
        avg_val_loss = val_loss / len(val_loader)
        print(f"✅ Validation Summary: Loss = {avg_val_loss:.4f}, Acc = {val_acc:.4f}, Prec = {val_prec:.4f}, Rec = {val_rec:.4f}\n")
        
        valid_logs.append({
            "Epoch": epoch + 1,
            "Val Loss": val_loss / len(val_loader),
            "Val Accuracy": val_acc,
            "Val Precision": val_prec,
            "Val Recall": val_rec
        })

        if early_stopper != None:
            if early_stopper.check_stop(avg_val_loss):
                print(f"🛑 Early Stopping: Validation loss did not improve for {early_stopper.patience} epochs.")
                break
    
    return train_logs, valid_logs

def main(args):
    model = get_model(args.model, args.input_size, args.num_classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = None # CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    EARLY_STOP_PATIENCE = 20
    EARLY_STOP_DELTA = 0.001

    if args.early_stopping:
        early_stopper = EarlyStopper(patience=EARLY_STOP_PATIENCE, min_delta=EARLY_STOP_DELTA)
    else:
        early_stopper = None
    
    train_loader, val_loader, test_loader = dataloader(args.num_features, args.batch_size, args.dataset)

    if args.model == 'mfct_net':
        train_logs, valid_logs = train_multifeatures(
            model=model,
            epochs=args.epochs,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            scheduler=scheduler,
            early_stopper=early_stopper,
        )
        model.eval()
        labels, preds, results = test_model_multifeatures(model, test_loader=test_loader, criterion=criterion, device=device)
        
    elif args.model == 'mfct_net_doublefeatures':
        train_logs, valid_logs = train_doublefeatures(
            model=model,
            epochs=args.epochs,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            scheduler=scheduler,
            early_stopper=early_stopper,
        )
        model.eval()
        labels, preds, results = test_model_doublefeatures(model, test_loader=test_loader, criterion=criterion, device=device)
        export_txt(model, labels, preds, results, args.dataset)

    elif args.model == 'mfct_net_singlefeature':
        train_logs, valid_logs = train(
            model=model,
            epochs=args.epochs,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            scheduler=scheduler,
            early_stopper=early_stopper
        )
        model.eval()
        labels, preds, results = test_model(model, test_loader=test_loader, criterion=criterion, device=device)
    
    export(model, train_logs=train_logs, valid_logs=valid_logs, test_results=results)
    
 
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--model', type=str, required=False, default='mfct_net', help='model name')
    parser.add_argument('--dataset', type=str, required=True, help='path to dataset')
    parser.add_argument('--input_size', type=int, required=True, help='input size of model')
    parser.add_argument('--num_classes', type=int, required=True, default=2, help='input number of classes')
    parser.add_argument('--num_features', type=int, required=True, default=3, help='Number of features to input')
    parser.add_argument('--epochs', type=int, required=True, default=10)
    parser.add_argument('--batch_size', type=int, required=True, default=32)
    parser.add_argument('--early_stopping', type=bool, default=False)
    
    args = parser.parse_args()

    main(args)