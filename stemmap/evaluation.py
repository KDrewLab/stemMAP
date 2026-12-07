"""Pair-level evaluation: precision-recall on the complete test set (design v2 section 5.2, DECISIONS 1.4).

Follows protein_complex_maps ``evaluation/plots/prcurve.py`` (master) with ``--complete_benchmark --add_tiny_noise``:
every scored test pair gets ``score + U(0, 1) / 1e6``; test pairs that were not scored (not in the feature matrix) get
``0 + U(0, 1) / 1e6``; curve and average precision from scikit-learn; for each precision marker, the recall and threshold
at the closest precision on the curve. Seeded here (unseeded upstream).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PRECISION_MARKERS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)


def complete_test_scores(scores_in_matrix: np.ndarray, labels_in_matrix: np.ndarray, n_pos_missing: int, n_neg_missing: int,
                         rng: np.random.Generator, tiny_noise: bool = True):
    """Labels (1 / -1) and scores for the complete benchmark: matrix pairs + missing test pairs scored 0 (+ tiny noise)."""
    s = np.asarray(scores_in_matrix, dtype=np.float64)
    y = np.asarray(labels_in_matrix)
    miss_y = np.r_[np.ones(n_pos_missing, int), -np.ones(n_neg_missing, int)]
    miss_s = np.zeros(len(miss_y))
    if tiny_noise:
        s = s + rng.random(len(s)) / 1e6
        miss_s = miss_s + rng.random(len(miss_s)) / 1e6
    return np.r_[y, miss_y], np.r_[s, miss_s]


def pr_curve(labels, scores, precision_markers=PRECISION_MARKERS) -> dict:
    """Precision-recall curve, average precision, area under the curve and recall at the precision markers."""
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(labels, scores, pos_label=1)
    ap = average_precision_score(labels, scores, pos_label=1)
    rows = []
    for x in precision_markers:
        idx = int(np.argmin(np.abs(precision - float(x))))          # first index of the closest precision (as prcurve.py)
        rows.append({"precision_marker": x, "closest_precision": float(precision[idx]), "recall": float(recall[idx]),
                     "threshold": float(thresholds[idx]) if idx < len(thresholds) else np.nan})
    return {"precision": precision, "recall": recall, "thresholds": thresholds, "average_precision": float(ap),
            "auc": float(auc(recall, precision)), "markers": pd.DataFrame(rows),
            "n_pos": int((np.asarray(labels) == 1).sum()), "n_neg": int((np.asarray(labels) != 1).sum())}


def plot_pr(curves: dict, ax=None, markers: bool = True):
    """Plot one or more curves ``{label: pr_curve(...)}``."""
    import matplotlib.pyplot as plt

    ax = ax or plt.subplots(figsize=(5, 4))[1]
    for name, c in curves.items():
        line, = ax.plot(c["recall"], c["precision"], label=f"{name} (AP {c['average_precision']:.3f})")
        if markers:
            m = c["markers"].dropna()
            ax.scatter(m.recall, m.closest_precision, s=10, color=line.get_color())
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="upper right")
    return ax
