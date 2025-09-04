import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
import yaml
from src.data_processing.pastis_loader import PASTISDataset
from models.segmentation.unet_improved import ImprovedUNet

from src.models.classification.cnn_models import CropClassifier
from src.models.anomaly.isolation_forest import  AnomalyDetector
import torch
import numpy as np



# Charger config   
with open("config/default.yaml", "r") as f:
    cfg = yaml.safe_load(f)

print("✅ Config chargée")

# --- 1) Test dataset ---
print("\n--- Test Data ---")
ds = PASTISDataset(  
    cfg['data']['pastis_path'],
    task='segmentation',
    split='train',
    num_dates=cfg['data']['num_dates'],
    bands=cfg['data']['bands']
)
print(f"Nombre d’échantillons dans le train: {len(ds)}")

if len(ds) > 0:
    x, y = ds[0]
    print("Shape X (images):", x.shape)
    print("Shape Y (mask):", y.shape)



# --- 2) Test segmentation model ---
print("\n--- Test Segmentation Model ---")

num_bands = len(cfg['data']['bands'])
num_dates = cfg['data']['num_dates']

model_seg = ImprovedUNet(
    in_channels=num_bands * num_dates,
    out_channels=21   # nombre de classes
)

# Vérification avec un dummy input
dummy = torch.randn(1, num_bands * num_dates, 128, 128)
out = model_seg(dummy)   # <-- correction ici
print("Output shape:", out.shape)



# --- 3) Test classification model ---
print("\n--- Test Classification Model ---")
model_cls = CropClassifier(in_channels=cfg['data']['bands'] * cfg['data']['num_dates'])
dummy_cls = torch.randn(1, cfg['data']['bands'] * cfg['data']['num_dates'], 32, 32)
out_cls = model_cls(dummy_cls)
print("Output classification:", out_cls.shape)

# --- 4) Test anomaly detection ---
print("\n--- Test Anomaly Detection ---")
model_ano = AnomalyDetector(input_dim=32)
dummy_features = np.random.rand(10, 32)
scores = model_ano.predict(dummy_features)
print("Anomaly scores:", scores[:5])
