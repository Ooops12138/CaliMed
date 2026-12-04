"""Diagnosis-only history features; the target medication channel is never read."""

import numpy as np


def history_features(records, num_drugs):
    """Return per-drug weighted history E and maximum diagnosis Jaccard S."""
    evidence = np.zeros((len(records), num_drugs), dtype=np.float32)
    maximum = np.zeros(len(records), dtype=np.float32)
    for row, visits in enumerate(records):
        if not visits:
            raise ValueError("Every patient needs a target visit")
        prior = visits[:-1]
        if not prior:
            continue
        current = {int(code) for code in visits[-1][0] if int(code) > 1}
        similarities = []
        for visit in prior:
            previous = {int(code) for code in visit[0] if int(code) > 1}
            similarities.append(len(current & previous) / max(1, len(current | previous)))
        similarities = np.asarray(similarities, dtype=np.float64)
        weights = np.exp(similarities - similarities.max())
        weights /= weights.sum()
        for weight, visit in zip(weights, prior):
            drugs = np.asarray(sorted({int(drug) for drug in visit[2]}), dtype=np.int64)
            if ((drugs < 0) | (drugs >= num_drugs)).any():
                raise ValueError("Historical medication index is outside the drug axis")
            evidence[row, drugs] = (evidence[row, drugs].astype(np.float64) + weight).astype(
                np.float32
            )
        maximum[row] = similarities.max()
    return evidence, maximum
