"""Fit colour, family and attribute classifiers from product metadata alone."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from .attributes import VALUES, product_rule
from .labels import COLOURS, FIT, LENGTH, MATERIAL, colour_masks, product_labels

ATTRS = {"length": LENGTH, "fit": FIT, "material": MATERIAL}


@dataclass
class Probes:
    product_colour: np.ndarray
    query_colour: np.ndarray
    directions: np.ndarray
    levels: dict


def project(x, queries):
    """Project the centred catalogue onto its first 256 principal components."""
    mean = x.mean(0)
    centered = (x - mean).astype(np.float64)
    _, vectors = np.linalg.eigh(centered.T @ centered / len(x))
    axes = vectors[:, ::-1][:, :256].astype(np.float32)
    return axes, (x - mean) @ axes, (queries - queries.mean(0)) @ axes


def crossfit(features, labels, classes, queries=None, balanced=False):
    """Each product is predicted by a model trained on the opposite catalogue half."""
    n = len(features)
    split = np.random.default_rng(0).permutation(n)
    halves = [np.sort(split[: n // 2]), np.sort(split[n // 2 :])]
    products = np.zeros((n, classes), np.float32)
    predictions = np.zeros((len(queries), classes)) if queries is not None else None
    first = None
    for train, test in (halves, halves[::-1]):
        indices = train[labels[train] >= 0]
        model = LogisticRegression(
            C=1.0, max_iter=500, class_weight="balanced" if balanced else None
        )
        model.fit(features[indices], labels[indices])
        products[np.ix_(test, model.classes_)] = model.predict_proba(features[test])
        if queries is not None:
            predictions[:, model.classes_] += 0.5 * model.predict_proba(queries)
        if first is None:
            first = model.coef_
    return products, predictions, first


def fit(store, parsed):
    products = store.products
    colors = [p["color"] for p in products]
    labels = np.full(len(products), -1)
    for index, name in enumerate(COLOURS):
        matches, known = colour_masks(colors, name)
        labels[(labels == -1) & matches & known] = index
    spaces = {}
    for mode in ["image", "mixed"]:
        axes, z, zq = project(store.vectors[mode], store.query_vectors)
        p, pq, coef = crossfit(z, labels, len(COLOURS), zq)
        basis, _ = np.linalg.qr((coef @ axes.T).T.astype(np.float64))
        spaces[mode] = Probes(p, pq, basis.astype(np.float32), {})
        if mode == "image":
            image_features = z

    # The family and material / length / fit probes use the joint space.
    families = np.array([p["family"] for p in products])
    names, counts = np.unique(families, return_counts=True)
    index = {name: j for j, name in enumerate(names[counts >= 30])}
    y = np.array([index.get(name, -1) for name in families])
    family, query_family, _ = crossfit(z, y, len(index), zq)
    attributes = [product_labels(p) for p in products]
    prob, query_prob = {}, {}
    for attr, values in ATTRS.items():
        known = np.array([bool(labels[attr]) for labels in attributes])
        for v in values:
            y = np.where(
                known, np.array([v in labels[attr] for labels in attributes]).astype(int), -1
            )
            p, pq, _ = crossfit(z, y, 2, zq, balanced=True)
            prob[attr, v], query_prob[attr, v] = p[:, 1], pq[:, 1]
    needed = {v for levels in parsed.values() for values in levels.values() for v in values}
    for v in sorted(needed):
        y = product_rule(VALUES[v][1], products, attributes, colors)
        if y.sum() < 10:
            continue
        for mode, features in [("mixed", z), ("image", image_features)]:
            p, _, _ = crossfit(features, y.astype(int), 2, balanced=True)
            spaces[mode].levels[v] = p[:, 1]
    return spaces, family, query_family, prob, query_prob
