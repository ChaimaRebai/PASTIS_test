import numpy as np

def compute_ndvi(s2_patch, red_idx=2, nir_idx=3):
    """
    s2_patch: [C, T, H, W] where red and nir indices correspond to band positions in C
    returns ndvi: [T, H, W]
    """
    red = s2_patch[red_idx].astype(np.float32)
    nir = s2_patch[nir_idx].astype(np.float32)
    ndvi = (nir - red) / (nir + red + 1e-8)
    return ndvi

def aggregate_time_statistics(s2_patch):
    """Compute mean/std per band across time"""
    # s2_patch: [C, T, H, W]
    mean = s2_patch.mean(axis=1)  # [C, H, W]
    std = s2_patch.std(axis=1)
    return mean, std
