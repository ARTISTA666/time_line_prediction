"""
Simple sliding-window time series dataset.
No heavy dependencies beyond pandas + numpy + torch.
"""
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

class TimeSeriesDataset(Dataset):
    """Sliding-window dataset for time series forecasting."""
    def __init__(self, csv_path, seq_len=336, pred_len=96, stride=8,
                 feature_cols=None, scale=True):
        df = pd.read_csv(csv_path)
        # Drop date column if present
        if "date" in df.columns:
            df = df.drop(columns=["date"])
        # Select feature columns if specified
        if feature_cols is not None:
            df = df[feature_cols]
        data = df.values.astype(np.float32)
        if scale:
            self.scaler = StandardScaler()
            data = self.scaler.fit_transform(data)
        self.data = torch.from_numpy(data).float()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.stride = stride

    def __len__(self):
        return max(0, (len(self.data) - self.seq_len - self.pred_len) // self.stride + 1)

    def __getitem__(self, idx):
        i = idx * self.stride
        x = self.data[i:i+self.seq_len]
        y = self.data[i+self.seq_len:i+self.seq_len+self.pred_len]
        return x, y

    def inverse_transform(self, data):
        """Convert normalized predictions back to original scale."""
        if hasattr(self, "scaler"):
            return self.scaler.inverse_transform(data)
        return data

def create_dataloader(csv_path, seq_len=336, pred_len=96, stride=8,
                     batch_size=16, shuffle=True, **kwargs):
    from torch.utils.data import DataLoader
    ds = TimeSeriesDataset(csv_path, seq_len, pred_len, stride, **kwargs)
    return ds, DataLoader(ds, batch_size=batch_size, shuffle=shuffle)
