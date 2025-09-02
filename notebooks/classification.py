# Extract parcels (using parcel_extractor) and demo training of classifier
import yaml, torch, numpy as np
from src.data_processing.pastis_loader import PASTISDataset
from src.data_processing.parcel_extractor import ParcelExtractor
from src.models.classification.cnn_models import CropClassifier
from src.training.classification_trainer import ClassificationTrainer

with open("config/default.yaml") as f:
    cfg = yaml.safe_load(f)

ds = PASTISDataset(cfg['data']['pastis_path'], task='segmentation', split='train', num_dates=cfg['data']['num_dates'], bands=cfg['data']['bands'])
extractor = ParcelExtractor(parcel_size=cfg['data']['parcel_size'])
parcels = []
labels = []
n = min(50, len(ds))
for i in range(n):
    s2, mask = ds[i]
    # reshape s2 to [C, T, H, W]
    Ctot, H, W = s2.shape
    C = len(cfg['data']['bands'])
    T = cfg['data']['num_dates']
    s2r = s2.reshape(C, T, H, W)
    p, l = extractor.extract_parcels_from_mask(s2r, mask, crop_labels=None)
    for pp in p:
        # take middle time and standardize to 3 channel
        mid = pp[:, pp.shape[1]//2, :, :]
        # If needed convert to 3 channels by selecting bands
        if mid.shape[0] >= 3:
            im = np.stack([mid[0], mid[1], mid[2]], axis=0)
        else:
            im = np.repeat(mid[0:1, :, :], 3, axis=0)
        parcels.append(im)
        labels.append(0)
if len(parcels) == 0:
    print("No parcels extracted - run segmentation first or reduce area thresholds")
else:
    X = np.stack(parcels)
    y = np.array(labels)
    import torch.utils.data as data
    ds_t = data.TensorDataset(torch.FloatTensor(X), torch.LongTensor(y))
    train_size = int(0.8*len(ds_t))
    val_size = len(ds_t)-train_size
    train_ds, val_ds = data.random_split(ds_t, [train_size, val_size])
    train_loader = data.DataLoader(train_ds, batch_size=cfg['classification']['batch_size'], shuffle=True)
    val_loader = data.DataLoader(val_ds, batch_size=cfg['classification']['batch_size'], shuffle=False)
    model = CropClassifier(model_name='resnet18', num_classes=cfg['classification']['num_classes'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = ClassificationTrainer(model, device, cfg['classification'])
    trainer.train(train_loader, val_loader, cfg['classification']['epochs'])
