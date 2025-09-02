import numpy as np
import cv2

def resize_image(img, size):
    """img: numpy array [C, H, W] or [H, W]"""
    if img.ndim == 3:
        C, H, W = img.shape
        out = np.zeros((C, size[0], size[1]), dtype=img.dtype)
        for c in range(C):
            out[c] = cv2.resize(img[c], (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
        return out
    else:
        return cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_NEAREST)

def normalize(img):
    return (img - img.mean()) / (img.std() + 1e-8)
