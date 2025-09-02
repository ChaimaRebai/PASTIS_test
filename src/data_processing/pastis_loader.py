import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
import json
import warnings

class PASTISDataset(Dataset):
    """
    Loader simplified for PASTIS (.npy version).
    Returns (s2_data, mask) for segmentation task.
    s2_data shape: [C*T, H, W] (flattened channels for time)
    """

    def __init__(self, root_dir: str, task: str = "segmentation",
                 split: str = "train", transform=None, num_dates: int = 5,
                 bands=None):
        self.root_dir = Path(root_dir)
        self.task = task
        self.split = split
        self.transform = transform
        self.num_dates = num_dates
        self.bands = bands or ["B2", "B3", "B4", "B8"]
        self.s2_dir = self.root_dir / "DATA_S2"
        self.ann_dir = self.root_dir / "ANNOTATIONS"
        self.meta_dir = self.root_dir / "metadata"
        self.samples = self._load_samples()

    def _load_samples(self):
        samples = []
        # Try to read split file if exists
        split_file = self.root_dir / "splits" / f"{self.split}.txt"
        if split_file.exists():
            with open(split_file, "r") as f:
                ids = [l.strip() for l in f if l.strip()]
        else:
            # fallback: find npy files in DATA_S2
            ids = [p.stem for p in self.s2_dir.glob("*.npy")]
            if len(ids) == 0:
                warnings.warn(f"No S2 .npy files found in {self.s2_dir}. Check dataset path.")
        for sid in ids:
            s2_path = self.s2_dir / f"{sid}.npy"
            mask_path = self.ann_dir / f"{sid}.npy"
            meta_path = self.meta_dir / f"{sid}.json"
            samples.append({"id": sid, "s2_path": s2_path, "mask_path": mask_path, "meta": meta_path})
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]

        # Load S2 data (.npy expected as [T, C, H, W] or [C, T, H, W])
        data = np.load(s["s2_path"])  # numpy array

        # If data is [T, C, H, W] → transpose to [C, T, H, W]
        if data.shape[0] != len(self.bands):  
            # assume first dim is time
            data = np.transpose(data, (1, 0, 2, 3))  

        # Preprocess S2
        s2 = self._preprocess_s2(data)

        if self.task == "segmentation":
            if not s["mask_path"].exists():
                mask = np.zeros((s2.shape[2], s2.shape[3]), dtype=np.uint8)
            else:
                mask = np.load(s["mask_path"])  # mask stored as npy
            if self.transform:
                s2, mask = self.transform(s2, mask)
            # Flatten channels*time → [C*T, H, W]
            C, T, h, w = s2.shape
            s2_flat = s2.reshape((C * T, h, w)).astype(np.float32)
            return s2_flat, mask.astype(np.uint8)
        else:
            return s2

    def _preprocess_s2(self, data):
        # data: [C, T, H, W]
        data = data.astype(np.float32)
        data = np.clip(data, 0, 10000) / 10000.0  # normalize
        C, T, H, W = data.shape
        if T > self.num_dates:
            data = data[:, :self.num_dates, :, :]
        if T < self.num_dates:
            pad = np.zeros((C, self.num_dates - T, H, W), dtype=np.float32)
            data = np.concatenate([data, pad], axis=1)
        return data
