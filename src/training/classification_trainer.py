import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

class ClassificationTrainer:
    def __init__(self, model, device, config):
        self.model = model.to(device)
        self.device = device
        self.config = config
        self.optimizer = torch.optim.AdamW(
        self.model.parameters(),lr=float(config['learning_rate']) )  # <-- ajout du cast)

        self.criterion = nn.CrossEntropyLoss()
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config['epochs'])

    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0
        preds_all = []
        targets_all = []
        for x, y in loader:
            x = x.to(self.device)
            y = y.to(self.device)
            self.optimizer.zero_grad()
            out = self.model(x)
            loss = self.criterion(out, y)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            preds_all.extend(out.argmax(dim=1).cpu().numpy())
            targets_all.extend(y.cpu().numpy())
        acc = accuracy_score(targets_all, preds_all) if len(targets_all) else 0
        f1 = f1_score(targets_all, preds_all, average='macro') if len(targets_all) else 0
        return total_loss / len(loader), acc, f1

    def validate(self, loader):
        self.model.eval()
        total_loss = 0
        preds_all = []
        targets_all = []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.device)
                y = y.to(self.device)
                out = self.model(x)
                total_loss += self.criterion(out, y).item()
                preds_all.extend(out.argmax(dim=1).cpu().numpy())
                targets_all.extend(y.cpu().numpy())
        acc = accuracy_score(targets_all, preds_all) if len(targets_all) else 0
        f1 = f1_score(targets_all, preds_all, average='macro') if len(targets_all) else 0
        return total_loss / len(loader), acc, f1

    def train(self, train_loader, val_loader, epochs):
        best_acc = 0
        history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'train_f1': [], 'val_f1': []}
        for e in range(epochs):
            tr_loss, tr_acc, tr_f1 = self.train_epoch(train_loader)
            val_loss, val_acc, val_f1 = self.validate(val_loader)
            self.scheduler.step()
            history['train_loss'].append(tr_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(tr_acc)
            history['val_acc'].append(val_acc)
            history['train_f1'].append(tr_f1)
            history['val_f1'].append(val_f1)
            print(f"Epoch {e+1}/{epochs} - Train loss {tr_loss:.4f}, acc {tr_acc:.4f}, f1 {tr_f1:.4f} | Val acc {val_acc:.4f}, f1 {val_f1:.4f}")
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(self.model.state_dict(), f"results/classification/best_{self.model.model_name}.pth")
        return history
