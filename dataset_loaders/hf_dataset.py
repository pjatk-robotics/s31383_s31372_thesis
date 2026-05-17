from torch.utils.data import Dataset
from datasets import load_dataset
import numpy as np

class HFDataset(Dataset):
    def __init__(self, hf_path: str, split: str, record_num: int):
        self.record_num = record_num
        process_data = lambda sample: {
            np.array(sample['image'], dtype=np.float32).transpose(2, 0, 1) / 255.0,
            int(sample['label']),
        }
        self.dataset = load_dataset(hf_path, split=split).take(record_num).map(process_data).with_format('torch')

    def __len__(self):
        return self.record_num

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        return sample['image'], sample['label']