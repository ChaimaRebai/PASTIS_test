import torch
import numpy as np
import torch.nn.functional as F

def calculate_iou(pred, target):
    # pred and target: torch tensors [B, H, W] binary
    pred = pred.bool()
    target = target.bool()
    inter = (pred & target).float().sum((1,2))
    union = (pred | target).float().sum((1,2))
    iou = (inter + 1e-6) / (union + 1e-6)
    return iou.mean().item()

def calculate_dice(pred, target):
    pred = pred.bool()
    target = target.bool()
    inter = (pred & target).float().sum((1,2))
    dice = (2*inter + 1e-6) / (pred.float().sum((1,2)) + target.float().sum((1,2)) + 1e-6)
    return dice.mean().item()

def calculate_boundary_f1(pred, target):
    # Simplified: returns dice as placeholder
    return calculate_dice(pred, target)

def calculate_segmentation_metrics(pred, target):
    return {
        'iou': calculate_iou(pred, target),
        'dice': calculate_dice(pred, target),
        'boundary_f1': calculate_boundary_f1(pred, target)
    }
