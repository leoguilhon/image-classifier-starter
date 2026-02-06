"""Dataset based on splits.csv."""
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class ImageSplitDataset(Dataset):
    """Image dataset reading from a splits CSV."""

    def __init__(
        self,
        df: pd.DataFrame,
        split: str,
        transform: Optional[Callable] = None,
    ) -> None:
        self.df = df[df["split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"Split vazio: {split}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = Path(row["path"])
        label = int(row["label"])
        if not path.exists():
            raise FileNotFoundError(f"Imagem nao encontrada: {path}")
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)
