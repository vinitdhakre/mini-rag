"""Maximal Marginal Relevance selection over candidate embeddings."""
from __future__ import annotations

import numpy as np


def mmr(query_vec, doc_vecs, k: int, lambda_mult: float = 0.7) -> list[int]:
    """Return indices of up to ``k`` docs, ordered by selection.

    score(d) = lambda * sim(q, d) - (1 - lambda) * max_{s in selected} sim(d, s)
    lambda=1 is plain top-k by similarity; lower values trade relevance for diversity.
    """
    if not 0.0 <= lambda_mult <= 1.0:
        raise ValueError("lambda_mult must be in [0, 1]")
    docs = np.asarray(doc_vecs, dtype=float)
    if docs.size == 0 or k <= 0:
        return []
    q = np.asarray(query_vec, dtype=float)
    docs = docs / np.clip(np.linalg.norm(docs, axis=1, keepdims=True), 1e-12, None)
    q = q / max(float(np.linalg.norm(q)), 1e-12)

    relevance = docs @ q
    pairwise = docs @ docs.T
    selected = [int(np.argmax(relevance))]
    remaining = [i for i in range(len(docs)) if i != selected[0]]

    while remaining and len(selected) < min(k, len(docs)):
        best_i, best_score = remaining[0], -np.inf
        for i in remaining:
            redundancy = max(pairwise[i, j] for j in selected)
            score = lambda_mult * relevance[i] - (1.0 - lambda_mult) * redundancy
            if score > best_score:
                best_i, best_score = i, score
        selected.append(best_i)
        remaining.remove(best_i)
    return selected
