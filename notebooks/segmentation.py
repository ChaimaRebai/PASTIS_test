# Quick segmentation training demo using the classes
from src.data_processing.pastis_loader import PASTISDataset
from src.models.segmentation.unet_improved import ImprovedUNet
from src.training.segmentation_trainer import SegmentationTrainer
import yaml, torch
with open("config/default.yaml") as f:
    cfg = yaml.safe_load(f)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ds = PASTISDataset(cfg['data']['pastis_path'], task='segmentation', split='train', num_dates=cfg['data']['num_dates'], bands=cfg['data']['bands'])
from torch.utils.data import DataLoader
def collate(batch):
    data = [b[0] for b in batch]
    masks = [b[1] for b in batch]
    import numpy as np
    data = torch.FloatTensor(np.stack(data)).to(device)
    masks = torch.FloatTensor(np.stack(masks)).to(device)
    return data, masks
loader = DataLoader(ds, batch_size=cfg['segmentation']['batch_size'], shuffle=True, collate_fn=collate)
model = ImprovedUNet(in_channels=len(cfg['data']['bands'])*cfg['data']['num_dates'], out_channels=1).to(device)
trainer = SegmentationTrainer(model, device, cfg['segmentation'])
trainer.train(loader, loader, cfg['segmentation']['epochs'])
