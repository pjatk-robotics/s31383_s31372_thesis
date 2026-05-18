import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import os

class PADataset(Dataset):
    def __init__(self, csv_path, imgs_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.imgs_path = imgs_path
        self.transform = transform
        self.attributes = self.df.columns[1:].tolist()

    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        img_name = os.path.join(self.imgs_path, self.df.iloc[idx, 0])
        img = Image.open(img_name).convert('RGB')
        if self.transform:
            img = self.transform(img)
        labels = torch.from_numpy(self.df.iloc[idx, 1:].values.astype('float32'))

        return img, labels
