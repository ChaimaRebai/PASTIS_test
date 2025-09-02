import matplotlib.pyplot as plt
import numpy as np

def show_image(img, title=None):
    # img: [C, H, W] or [H, W]
    if img.ndim == 3:
        # use first 3 channels as RGB if possible
        C, H, W = img.shape
        if C >= 3:
            rgb = np.stack([img[0], img[1], img[2]], axis=-1)
        else:
            rgb = np.repeat(img[0][..., None], 3, axis=2)
    else:
        rgb = img
    plt.figure(figsize=(4,4))
    plt.imshow(rgb)
    if title:
        plt.title(title)
    plt.axis('off')
    plt.show()

def overlay_mask(img, mask, alpha=0.4):
    plt.figure(figsize=(4,4))
    plt.imshow(img)
    plt.imshow(mask, cmap='jet', alpha=alpha)
    plt.axis('off')
    plt.show()
