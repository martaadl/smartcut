"""Cluster the strongest candidates after removing linear colour directions."""

import numpy as np
from sklearn.cluster import AgglomerativeClustering


def robust_z(scores):
    """Use the whole catalogue as the reference distribution, even for a small pool."""
    median = np.median(scores)
    mad = np.median(np.abs(scores - median))
    return (scores - median) / max(1.4826 * mad, 1e-9)


def decide_keep(labels, z):
    """Inputs are in descending cosine order. Score each cluster by its best three."""
    if len(labels) == 0:
        return np.zeros(0, dtype=bool)
    scores = {label: z[labels == label][:3].mean() for label in np.unique(labels)}
    threshold = max(4.5, max(scores.values()) - 2.0)
    keep = np.isin(labels, [label for label, score in scores.items() if score >= threshold])
    if not keep.any() and z[0] >= 4.5:
        keep[0] = True
    return keep


def cluster_keep(embeddings, z, directions):
    n = len(embeddings)
    if n < 3:
        return np.ones(n, dtype=bool)
    if n < 5:
        labels = np.zeros(n, dtype=int)
    else:
        projected = embeddings - (embeddings @ directions) @ directions.T
        projected /= np.clip(np.linalg.norm(projected, axis=1, keepdims=True), 1e-9, None)
        distances = 1 - projected @ projected.T
        threshold = float(np.percentile(distances[np.triu_indices(n, 1)], 50))
        distances = np.clip(distances, 0, 2).astype(np.float64)
        np.fill_diagonal(distances, 0)
        labels = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=max(0.0, threshold),
            metric="precomputed",
            linkage="average",
        ).fit_predict(distances)
    return decide_keep(labels, z)
