# Notebook style script: Data exploration
from src.data_processing.pastis_loader import PASTISDataset
from src.utils.visualization import show_image, overlay_mask
cfg_path = "config/default.yaml"
import yaml
with open(cfg_path) as f:
    cfg = yaml.safe_load(f)

ds = PASTISDataset(cfg['data']['pastis_path'], task='segmentation', split='train', num_dates=cfg['data']['num_dates'], bands=cfg['data']['bands'])
print("Dataset size:", len(ds))
s2, mask = ds[0]
# s2: [C*T, H, W]
print("s2 shape:", s2.shape, "mask shape:", mask.shape)
# show first 3 channels
import numpy as np
Ctot, H, W = s2.shape
C = Ctot // cfg['data']['num_dates']
# reshape to [C, T, H, W]
s2r = s2.reshape(C, cfg['data']['num_dates'], H, W)
img = s2r[:3, 0]  # first date, first 3 bands
show_image(img)
overlay_mask(img.transpose(1,2,0), mask)
