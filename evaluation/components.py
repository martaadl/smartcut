"""The spaCy ablation, starting from cached phrase-to-photo cosine scores."""

import numpy as np

from smartcut.retrieval import positions


def normalize(scores):
    """Put each column on a comparable scale within this query's pool."""
    q1, median, q3 = np.quantile(scores, [0.25, 0.50, 0.75])
    if q3 - q1 <= 1e-12:
        # Equal observations share their average rank. A constant column is neutral.
        if len(scores) == 1:
            return np.array([0.5])
        _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
        midrank = np.cumsum(counts) - (counts + 1) / 2
        return midrank[inverse] / (len(scores) - 1)
    scale = (q3 - q1) / 1.3489795003921634
    return 0.5 + 0.5 * np.tanh((scores - median) / (2 * scale))


def component_ranks(photo, phrases, head_index):
    """Rank using the full query and its phrases. An absent head has index -1."""
    scores = np.column_stack([photo, phrases]).astype(np.float64)
    n = scores.shape[1] - 1
    if n == 0:
        return positions(np.argsort(-scores[:, 0], kind="stable"))
    if head_index < -1 or head_index >= n or not np.isfinite(scores).all():
        raise ValueError("Invalid phrase scores or head index")
    weights = np.full(n + 1, 1 / (n + 1))
    if head_index >= 0:
        weights[0] = 0.5
        if n > 1:
            weights[1:] = 0.2 / (n - 1)
            weights[head_index + 1] = 0.3
    normalized = np.column_stack([normalize(values) for values in scores.T])
    combined = normalized @ weights
    return positions(np.argsort(-combined, kind="stable"))
