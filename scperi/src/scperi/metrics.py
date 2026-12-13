"""Cell-wise PCC and KMeans ARI, matching the manuscript evaluation convention."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
from .data import dense

def pcc_score(truth, prediction):
    """Correlation across biological proteins within each test cell, then mean."""
    y, p = dense(truth).astype(np.float64), dense(prediction).astype(np.float64)
    if y.shape != p.shape or y.ndim != 2 or y.shape[1] < 2 or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Need matching finite cell-by-protein arrays, with at least two proteins")
    y -= y.mean(1, keepdims=True)
    p -= p.mean(1, keepdims=True)
    denominator = np.sqrt((y*y).sum(1)*(p*p).sum(1))
    scores = np.full(len(y), np.nan)
    np.divide((y*p).sum(1), denominator, out=scores, where=denominator>0)
    return float(np.nanmean(np.clip(scores, -1, 1)))

def ari_score(train_adt, predicted_test_adt, test_labels):
    """Training-derived protein scaling, followed by KMeans on labeled test cells."""
    train = dense(train_adt).astype(np.float64)
    prediction = dense(predicted_test_adt).astype(np.float64)
    labels = np.asarray(test_labels)
    if train.ndim!=2 or prediction.ndim!=2 or train.shape[1]!=prediction.shape[1] or len(labels)!=len(prediction):
        raise ValueError("Clustering axes do not match")
    if not np.isfinite(train).all() or not np.isfinite(prediction).all():
        raise ValueError("Clustering inputs must be finite")
    known = pd.notna(labels) & (labels.astype(str) != "")
    labels = labels[known].astype(str)
    k = len(np.unique(labels))
    if not 1 < k < len(labels):
        raise ValueError("ARI needs at least two annotated types and more cells than types")
    scale = train.std(0)
    scale[scale < 1e-12] = 1.
    normalized = (prediction-train.mean(0))/scale
    with threadpool_limits(limits=2):
        groups = KMeans(n_clusters=k, random_state=19193, n_init=20,
            max_iter=300, tol=1e-4, algorithm="lloyd").fit_predict(normalized[known])
    return float(adjusted_rand_score(labels, groups))
