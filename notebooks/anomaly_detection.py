# Demo anomaly detection
import yaml
from src.models.anomaly.isolation_forest import AnomalyDetector
from src.data_processing.pastis_loader import PASTISDataset
from src.data_processing.parcel_extractor import ParcelExtractor
import numpy as np
with open("config/default.yaml") as f:
    cfg = yaml.safe_load(f)

ds = PASTISDataset(cfg['data']['pastis_path'], task='segmentation', split='train', num_dates=cfg['data']['num_dates'], bands=cfg['data']['bands'])
extractor = ParcelExtractor(parcel_size=cfg['data']['parcel_size'])
parcels = []
for i in range(min(30, len(ds))):
    s2, mask = ds[i]
    Ctot, H, W = s2.shape
    C = len(cfg['data']['bands'])
    T = cfg['data']['num_dates']
    s2r = s2.reshape(C, T, H, W)
    p, l = extractor.extract_parcels_from_mask(s2r, mask, crop_labels=None)
    for pp in p:
        parcels.append(pp)
if len(parcels) == 0:
    print("No parcels found for anomaly demo")
else:
    det = AnomalyDetector(contamination=cfg['anomaly']['contamination'], n_estimators=cfg['anomaly']['n_estimators'])
    det.fit(parcels)
    preds, scores, _ = det.predict(parcels)
    print("Detected anomalies:", (preds == -1).sum())
