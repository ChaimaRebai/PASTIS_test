import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

class AnomalyDetector:
    def __init__(self, contamination=0.03, n_estimators=200, use_pca=True, pca_variance=0.95):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.scaler = StandardScaler()
        self.use_pca = use_pca
        self.pca_variance = pca_variance
        self.pca = None
        self.model = IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=42)

    def extract_temporal_features(self, parcel_data):
        # parcel_data: [C, T] or [C, T, H, W] (we accept both)
        if parcel_data.ndim == 3:
            # [C, T, H, W] -> collapse spatial
            C, T, H, W = parcel_data.shape
            parcel_data = parcel_data.reshape(C, T, -1).mean(axis=2)  # [C, T]
        # compute simple stats per band
        feats = []
        for b in range(parcel_data.shape[0]):
            series = parcel_data[b]
            feats.extend([
                series.mean(), series.std(), series.min(), series.max(),
                np.percentile(series, 25), np.percentile(series, 75),
                np.median(series), np.ptp(series)
            ])
        # additional indices if enough bands
        if parcel_data.shape[0] >= 4:
            red = parcel_data[2]
            nir = parcel_data[3]
            ndvi = (nir - red) / (nir + red + 1e-8)
            feats.append(np.mean(ndvi))
        return np.array(feats)

    def fit(self, parcels_data_list):
        feats = [self.extract_temporal_features(p) for p in parcels_data_list]
        X = np.vstack(feats)
        Xs = self.scaler.fit_transform(X)
        if self.use_pca:
            self.pca = PCA(n_components=self.pca_variance)
            Xr = self.pca.fit_transform(Xs)
        else:
            Xr = Xs
        self.model.fit(Xr)
        return Xr

    def predict(self, parcels_data_list):
        feats = [self.extract_temporal_features(p) for p in parcels_data_list]
        X = np.vstack(feats)
        Xs = self.scaler.transform(X)
        if self.use_pca and self.pca is not None:
            Xr = self.pca.transform(Xs)
        else:
            Xr = Xs
        preds = self.model.predict(Xr)  # -1 anomaly, 1 normal
        scores = self.model.decision_function(Xr)
        return preds, scores, Xr
