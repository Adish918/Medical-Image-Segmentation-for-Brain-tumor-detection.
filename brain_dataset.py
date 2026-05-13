import os
import h5py
import torch
from torch.utils.data import Dataset
import numpy as np

class BrainDataset(Dataset):
    def __init__(self, data_path, limit=10000):
        self.files = [
            os.path.join(data_path, f)
            for f in os.listdir(data_path)
            if f.endswith(".h5")
        ]

        self.files = self.files[:limit]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]

        with h5py.File(file_path, "r") as f:
            image = f["image"][:]
            mask = f["mask"][:]

        image = np.transpose(image, (2, 0, 1))
        mask = np.transpose(mask, (2, 0, 1))

        image = torch.tensor(image, dtype=torch.float32)
        mask = torch.tensor(mask, dtype=torch.float32)

        return image, mask