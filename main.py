import yaml
from pathlib import Path
import torch
import os
from src.data_processing.pastis_loader import PASTISDataset
from src.models.segmentation.unet_improved import ImprovedUNet
from src.models.classification.cnn_models import CropClassifier
from src.models.anomaly.isolation_forest import AnomalyDetector
from src.training.segmentation_trainer import SegmentationTrainer
from src.training.classification_trainer import ClassificationTrainer
from src.data_processing.parcel_extractor import ParcelExtractor
import numpy as np

def load_config(path="config/default.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def ensure_dirs(cfg):
    Path(cfg['data']['output_path']).mkdir(parents=True, exist_ok=True)
    Path("results/segmentation").mkdir(parents=True, exist_ok=True)
    Path("results/classification").mkdir(parents=True, exist_ok=True)
    Path("results/anomalies").mkdir(parents=True, exist_ok=True)

def run_segmentation(cfg, device):
    print("-> Loading segmentation dataset")
    ds = PASTISDataset(cfg['data']['pastis_path'], task='segmentation',
                       split='train', num_dates=cfg['data']['num_dates'],
                       bands=cfg['data']['bands'])
    #model = ImprovedUNet(in_channels=len(cfg['data']['bands'])*cfg['data']['num_dates'],
                        # out_channels=1)
    model = ImprovedUNet(in_channels=50, out_channels=1)

    trainer = SegmentationTrainer(model, device, cfg['segmentation'])
    # quick dataloader with few samples for demonstration
    from torch.utils.data import DataLoader
    def collate_fn(batch):
        # dataset returns (s2_data, mask)
        data = [b[0] for b in batch]
        masks = [b[1] for b in batch]
        data = torch.FloatTensor(np.stack([d for d in data]))
        masks = torch.FloatTensor(np.stack([m for m in masks]))
        return data, masks
    loader = DataLoader(ds, batch_size=cfg['segmentation']['batch_size'], shuffle=True, collate_fn=collate_fn)
    print("-> Start training segmentation (demo small run)")
    trainer.train(loader, loader, cfg['segmentation']['epochs'])
    print("-> Segmentation done")

def run_classification(cfg, device):
    print("-> Classification demo (requires parcels)")
    # This demo only builds the model and shows trainer initialization
    model = CropClassifier(model_name="resnet18", num_classes=cfg['classification']['num_classes'])
    trainer = ClassificationTrainer(model, device, cfg['classification'])
    print("-> Classification ready (train using notebooks/03_classification.ipynb)")

def run_anomaly(cfg):
    print("-> Anomaly demo")
    # random features demo
    feats = np.random.rand(200, 32)
    det = AnomalyDetector(contamination=cfg['anomaly']['contamination'],
                          n_estimators=cfg['anomaly']['n_estimators'])
    det.fit(feats)
    preds, scores, _ = det.predict(feats)
    print("Anomalies detected (demo):", (preds == -1).sum())

def main():
    cfg = load_config()
    ensure_dirs(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #run_segmentation(cfg, device)
    run_classification(cfg, device)
    run_anomaly(cfg)

if __name__ == "__main__":
    main()