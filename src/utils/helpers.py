import numpy as np
import torch

def to_tensor(x):
    return torch.FloatTensor(x)

def ensure_dir(path):
    from pathlib import Path
    Path(path).mkdir(parents=True, exist_ok=True)
