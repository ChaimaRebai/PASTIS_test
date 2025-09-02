import numpy as np
from skimage.measure import label, regionprops

class ParcelExtractor:
    def __init__(self, parcel_size=64, min_area=20):
        self.parcel_size = parcel_size
        self.min_area = min_area

    def extract_parcels_from_mask(self, s2_data, segmentation_mask, crop_labels=None):
        """
        s2_data: [C, T, H, W]
        segmentation_mask: [H, W] with integer instance ids (or binary)
        returns: list of patches [C, T, ps, ps], labels list
        """
        parcels = []
        labels = []
        labeled = label(segmentation_mask)
        for region in regionprops(labeled):
            if region.area < self.min_area:
                continue
            y, x = map(int, region.centroid)
            patch = self._extract_patch(s2_data, x, y)
            if patch is None:
                continue
            parcels.append(patch)
            if crop_labels is None:
                labels.append(0)
            else:
                labels.append(int(crop_labels[y, x]))
        return parcels, labels

    def _extract_patch(self, data, x, y):
        # data: [C, T, H, W]
        C, T, H, W = data.shape
        half = self.parcel_size // 2
        if (x-half < 0) or (x+half >= W) or (y-half < 0) or (y+half >= H):
            return None
        patch = data[:, :, y-half:y+half, x-half:x+half]
        return patch
