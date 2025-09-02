import numpy as np

def analyze_anomalies(scores, preds):
    # preds: -1 anomaly, 1 normal
    n_anom = int((preds == -1).sum())
    total = len(preds)
    return {
        'total': total,
        'n_anomalies': n_anom,
        'anomaly_pct': n_anom / total,
        'scores_mean': float(np.mean(scores)),
        'scores_std': float(np.std(scores))
    }
