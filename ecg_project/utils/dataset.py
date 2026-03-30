import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from preprocessing.ecg_preprocess import PreprocessConfig, preprocess_ecg


class ECGDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        preprocessing_config: Optional[PreprocessConfig] = None,
        label_mapping: Optional[dict] = None,
        segment_size: int = 500,
    ):
        self.data_dir = Path(data_dir)
        self.config = preprocessing_config or PreprocessConfig()
        self.segment_size = segment_size
        self.label_mapping = label_mapping or {}

        self.samples = []
        self._load_data()

    def _load_data(self):
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        for class_folder in sorted(self.data_dir.iterdir()):
            if not class_folder.is_dir():
                continue

            class_name = class_folder.name
            class_label = self.label_mapping.get(
                class_name, len(self.label_mapping)
            )

            for csv_file in sorted(class_folder.glob("*.csv")):
                self.samples.append((csv_file, class_label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        file_path, label = self.samples[idx]

        df = pd.read_csv(file_path)
        signal = df.iloc[:, 0].values

        result = preprocess_ecg(signal, config=self.config)
        normalized = result["normalized"]

        if len(normalized) < self.segment_size:
            pad_size = self.segment_size - len(normalized)
            normalized = np.pad(normalized, (0, pad_size), mode="constant")
        else:
            normalized = normalized[: self.segment_size]

        signal_tensor = torch.from_numpy(normalized.astype(np.float32)).unsqueeze(0)

        return signal_tensor, label


def create_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    train_split: float = 0.8,
    shuffle: bool = True,
    num_workers: int = 0,
    label_mapping: Optional[dict] = None,
) -> Tuple[DataLoader, DataLoader]:
    dataset = ECGDataset(data_dir, label_mapping=label_mapping)

    train_size = int(len(dataset) * train_split)
    test_size = len(dataset) - train_size

    from torch.utils.data import random_split

    train_dataset, test_dataset = random_split(
        dataset, [train_size, test_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, test_loader
