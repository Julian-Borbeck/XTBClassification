import numpy as np


def enrichment_at_fraction(scores, labels, frac=0.05):
    scores = np.asarray(scores)
    labels = np.asarray(labels).astype(int)

    N = len(scores)
    K = max(1, int(frac * N))

    idx = np.argsort(scores)[::-1][:K]

    P_K = labels[idx].sum()
    P_total = labels.sum()

    return (P_K / K) / (P_total / N)

def enrichment_scorer(y_true, y_score):
    return enrichment_at_fraction(y_score, y_true, frac=0.05)