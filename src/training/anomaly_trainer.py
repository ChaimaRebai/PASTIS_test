# Optional trainer wrapper for anomaly detector - simple fit/predict
class AnomalyTrainer:
    def __init__(self, detector):
        self.detector = detector

    def fit(self, parcels):
        return self.detector.fit(parcels)

    def predict(self, parcels):
        return self.detector.predict(parcels)
