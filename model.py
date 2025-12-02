import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
import os

from glob import glob
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class MultichannelImageDataset(Dataset):
    CLASS_TO_IDX = { # Configure to match the classes held in the dataset
        'class0': 0,
        'class1': 1,
    }
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.data_list = self._make_data_list()
        
        if not self.data_list:
            raise RuntimeError(f"Error :: Not found a data in Path: {root_dir}. Check the directory structure.")
        
    def _make_data_list(self):
        data_list = []

        classes = list(self.CLASS_TO_IDX.keys())

        for class_name in classes:
            class_idx = self.CLASS_TO_IDX[class_name]
            dir = os.path.join(self.root_dir, 'GASF', class_name)
            files = sorted(glob(os.path.join(dir, '*.png')))

            for path in files:
                filename = os.path.basename(path)

                gadf_path = os.path.join(self.root_dir, 'GADF', class_name, filename)
                rp_path = os.path.join(self.root_dir, 'RP', class_name, filename)

                if os.path.exists(gadf_path) and os.path.exists(rp_path):
                    data_list.append({
                        'gasf': path,
                        'gadf': gadf_path,
                        'rp': rp_path,
                        'label': class_idx
                    })

        return data_list

    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, index):
        item = self.data_list[index]

        img_gasf = Image.open(item['gasf']).convert('RGB') # L
        img_gadf = Image.open(item['gadf']).convert('RGB')
        img_rp = Image.open(item['rp']).convert('RGB')

        label = item['label']

        if self.transform:
            img_gasf = self.transform(img_gasf)
            img_gadf = self.transform(img_gadf)
            img_rp = self.transform(img_rp)

        return img_gasf, img_gadf, img_rp, torch.tensor(label, dtype=torch.long)

class NPZdataset(Dataset):
    def __init__(self, npz_path, transform=None):
        self.transform = transform
        data = np.load(npz_path)

        self.gasf_data = data['gasf']
        self.gadf_data = data['gadf']
        self.rp_data = data['rp']
        self.labels = data['labels']

        self.num_samples = len(self.labels)

        print(f"Loaded NPZ Dataset: {self.num_samples} samples.")

    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, index):
        img_gasf = transforms.ToPILImage()(self.gasf_data[index])
        img_gadf = transforms.ToPILImage()(self.gadf_data[index])
        img_rp = transforms.ToPILImage()(self.rp_data[index])
        
        label = self.labels[index]

        if self.transform:
            img_gasf = self.transform(img_gasf)
            img_gadf = self.transform(img_gadf)
            img_rp = self.transform(img_rp)

        return img_gasf, img_gadf, img_rp, torch.tensor(label, dtype=torch.long)

class Conv(nn.Module):
    def __init__(self, out_channels, init_channels=3, input_size=6):
        super(Conv, self).__init__()

        self.conv1 = nn.Conv2d(init_channels, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv_final = nn.Conv2d(128, out_channels=out_channels, kernel_size=1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout2d(0.3)
        
        self.output_H = input_size // (2 * 2 * 2)
        self.output_W = input_size // (2 * 2 * 2)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool1(x)
        x = self.dropout(x)
        
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool2(x)
        x = self.dropout(x)
        
        x = self.conv3(x)
        x = self.relu(x)
        x = self.pool3(x)
        x = self.dropout(x)

        x = self.conv_final(x)

        return x

class MFCT_Net(nn.Module):
    def __init__(self, input_size, input_dim=48, embed_dim=384, hidden_dim=512, num_heads=8, num_layers=3, num_classes=2):
        super(MFCT_Net, self).__init__()

        self.embed_dim = embed_dim
        channel_per_cnn = embed_dim // 3

        self.cnn_gasf = Conv(input_size=input_size, out_channels=channel_per_cnn)
        self.cnn_gadf = Conv(input_size=input_size, out_channels=channel_per_cnn)
        self.cnn_rp = Conv(input_size=input_size, out_channels=channel_per_cnn)

        self.feature_h = self.cnn_gasf.output_H
        self.feature_w = self.cnn_gasf.output_W
        self.seq_len = self.feature_h * self.feature_w

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4, dropout=0.1, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers
        )

        self.positional_embedding = nn.Parameter(torch.randn(1, self.seq_len, embed_dim))

        self.fc_head = nn.Linear(embed_dim, num_classes)

        self.fc = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, gasf, gadf, rp):
        f_gasf = self.cnn_gasf(gasf)
        f_gadf = self.cnn_gadf(gadf)
        f_rp = self.cnn_rp(rp)

        # Prepare to input into Transformer
        x = torch.cat([f_gasf, f_gadf, f_rp], dim=1)
        x = x.flatten(start_dim=2)
        x = x.transpose(1, 2)
        x = x + self.positional_embedding

        x = self.transformer_encoder(x)

        x = x.mean(dim=1)
        x = self.fc_head(x)
        # x = self.fc(x)a
        return x

class MFCT_Net_SingleFeature(nn.Module):
    def __init__(self, input_size, input_dim=48, embed_dim=256, hidden_dim=512, num_heads=8, num_layers=3, num_classes=2):
        super(MFCT_Net_SingleFeature, self).__init__()
        self.embed_dim = embed_dim
        self.cnn = Conv(input_size=input_size, out_channels=embed_dim)

        self.feature_h = self.cnn.output_H
        self.feature_w = self.cnn.output_W
        self.seq_len = self.feature_h * self.feature_w

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4, dropout=0.1, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers
        )

        self.positional_embedding = nn.Parameter(torch.randn(1, self.seq_len, embed_dim))

        self.fc_head = nn.Linear(embed_dim, num_classes)

        self.fc = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, x):
        x = self.cnn(x)
        x = x.flatten(start_dim=2)
        x = x.transpose(1, 2)
        x = x + self.positional_embedding

        x = self.transformer_encoder(x)

        x = x.mean(dim=1)
        x = self.fc_head(x)
    
        return x
    
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def mfct_net(input_size):
    return MFCT_Net(input_size=input_size, embed_dim=384, num_classes=4)

def mfct_net_singlelayer(input_size):
    return MFCT_Net_SingleFeature(input_size=input_size)

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print('Usage >> python model.py <input_size>')
    else:
        input_size = int(sys.argv[1])

        img1 = torch.randn(6, 3, input_size, input_size)
        img2 = torch.randn(6, 3, input_size, input_size)
        img3 = torch.randn(6, 3, input_size, input_size)

        model = mfct_net(input_size=input_size)
        modela = mfct_net_singlelayer(input_size=input_size)
        
        logtis = model(img1, img2, img3)

        print(logtis.shape)
        print(count_parameters(model))


        logits = modela(img1)

        print(logits.shape)
        print(count_parameters(modela))