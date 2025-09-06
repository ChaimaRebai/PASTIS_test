import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
from ..evaluation.segmentation_metrics import calculate_segmentation_metrics

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)
        inter = (pred_flat * target_flat).sum(1)
        dice = (2. * inter + self.smooth) / (pred_flat.sum(1) + target_flat.sum(1) + self.smooth)
        return 1 - dice.mean()

class MultiTaskLoss(nn.Module):
    def __init__(self, losses, weights):
        super().__init__()
        self.losses = losses
        self.weights = weights

    def forward(self, pred, target):
        total = 0
        for w, loss in zip(self.weights, self.losses):
            total = total + w * loss(pred, target)
        return total

class SegmentationTrainer:
    def __init__(self, model, device, config):
        self.model = model.to(device)
        self.device = device
        self.config = config
        self.optimizer = torch.optim.Adam(self.model.parameters(),lr=float(config['learning_rate']),weight_decay=float(config.get('weight_decay', 1e-5)))
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='max', patience=3, factor=0.5)
        # prepare loss
        losses = []
        weights = []
        if config.get('use_bce', True):
            losses.append(nn.BCEWithLogitsLoss())
            weights.append(0.5)
        if config.get('use_dice', True):
            losses.append(DiceLoss())
            weights.append(0.5)
        self.criterion = MultiTaskLoss(losses, weights)

    def train_epoch(self, loader):
        self.model.train()
        total = 0
        for data, target in tqdm(loader):
            data = data.to(self.device)
            target = target.to(self.device).unsqueeze(1).float()
            self.optimizer.zero_grad()
            out = self.model(data)
            loss = self.criterion(out, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total += loss.item()
        return total / len(loader)

    def validate(self, loader):
        self.model.eval()
        total = 0.0
        metrics = {'iou': 0.0, 'dice': 0.0}
        with torch.no_grad():
            for data, target in loader:
                data = data.to(self.device)
                target = target.to(self.device).unsqueeze(1).float()
                out = self.model(data)
                total += self.criterion(out, target).item()
                pred = (torch.sigmoid(out) > 0.5).float()
                m = calculate_segmentation_metrics(pred.squeeze(1), target.squeeze(1))
                metrics['iou'] += m['iou']
                metrics['dice'] += m['dice']
        metrics = {k: v / len(loader) for k, v in metrics.items()}
        return total / len(loader), metrics

    def train(self, train_loader, val_loader, epochs):
        best_iou = 0
        history = {'train_loss': [], 'val_loss': [], 'val_iou': []}
        for e in range(epochs):
            print(f"Epoch {e+1}/{epochs}")
            tr = self.train_epoch(train_loader)
            vl, vm = self.validate(val_loader)
            self.scheduler.step(vm['iou'])
            history['train_loss'].append(tr)
            history['val_loss'].append(vl)
            history['val_iou'].append(vm['iou'])
            print(f"Train loss {tr:.4f} | Val loss {vl:.4f} | Val IoU {vm['iou']:.4f}")
            if vm['iou'] > best_iou:
                best_iou = vm['iou']
                torch.save(self.model.state_dict(), "results/segmentation/best_segmentation.pth")
        return history
