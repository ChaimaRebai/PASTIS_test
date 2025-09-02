import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
import rasterio
import json
import warnings

class PASTISDataset(Dataset):
    """
    Loader simplified for PASTIS.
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
        self.s2_dir = self.root_dir / "S2"
        self.s1_dir = self.root_dir / "S1"
        self.ann_dir = self.root_dir / "annotations"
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
            # fallback: find tif files in S2
            ids = [p.stem for p in self.s2_dir.glob("*.tif")]
            if len(ids) == 0:
                warnings.warn(f"No S2 files found in {self.s2_dir}. Check dataset path.")
        for sid in ids:
            s2_path = self.s2_dir / f"{sid}.tif"
            mask_path = self.ann_dir / f"{sid}.tif"
            meta_path = self.meta_dir / f"{sid}.json"
            samples.append({"id": sid, "s2_path": s2_path, "mask_path": mask_path, "meta": meta_path})
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        # Load S2 raster (assuming stored as [bands, times, h, w] or similar)
        # We'll attempt to read with rasterio; adjust depending on actual file layout.
        with rasterio.open(s["s2_path"]) as src:
            data = src.read()  # rasterio reads as [bands, height, width] by default
            # If time is encoded as bands stacked, user may need to reshape externally.
        # For simplicity, here we assume bands correspond to time*channels:
        # We'll try to split channels into (C, T, H, W) when possible.
        C_whole, H, W = data.shape
        # Attempt to infer time dimension
        # If C_whole % len(self.bands) == 0, then T = C_whole / nb_bands
        nb_bands = len(self.bands)
        if nb_bands > 0 and C_whole % nb_bands == 0:
            T = C_whole // nb_bands
            data = data.reshape((T, nb_bands, H, W))  # [T, C, H, W]
            data = np.transpose(data, (1,0,2,3))     # [C, T, H, W]
        else:
            # fallback: treat as [C, H, W] and add time dim =1
            data = data[np.newaxis, :, :, :]  # [1, C, H, W]
            data = np.transpose(data, (1,0,2,3)) # [C, T, H, W]

        # Preprocess S2
        s2 = self._preprocess_s2(data)

        if self.task == "segmentation":
            if not s["mask_path"].exists():
                # create empty mask if missing
                mask = np.zeros((H, W), dtype=np.uint8)
            else:
                with rasterio.open(s["mask_path"]) as msrc:
                    mask = msrc.read(1)
            # Optional transform
            if self.transform:
                s2, mask = self.transform(s2, mask)
            # Flatten channels timewise: [C, T, H, W] -> [C*T, H, W]
            C, T, h, w = s2.shape
            s2_flat = s2.reshape((C*T, h, w)).astype(np.float32)
            return s2_flat, mask.astype(np.uint8)
        else:
            return s2

    def _preprocess_s2(self, data):
        # data: [C, T, H, W]
        data = data.astype(np.float32)
        # Clip and normalize (Sentinel: reflectance *10000)
        data = np.clip(data, 0, 10000) / 10000.0
        C, T, H, W = data.shape
        if T > self.num_dates:
            data = data[:, :self.num_dates, :, :]
        # If T < num_dates, pad with zeros
        if data.shape[1] < self.num_dates:
            pad = np.zeros((C, self.num_dates - data.shape[1], H, W), dtype=np.float32)
            data = np.concatenate([data, pad], axis=1)
        return data
