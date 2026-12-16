"""Pure divergence metrics over token IDs, text, and embeddings.

This module must stay free of model-loading dependencies so it can be unit-tested
in isolation.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sacrebleu import sentence_bleu


def normalized_hamming_distance(a_ids: Sequence[int], b_ids: Sequence[int], pad: int = -1) -> float:
    """Fraction of differing positions, padding the shorter sequence with ``pad``.

    Comparing token IDs of different lengths naively would bias the distance by
    length differences; padding both to the common length keeps it symmetric.
    """
    n = max(len(a_ids), len(b_ids))
    if n == 0:
        return 0.0
    a = list(a_ids) + [pad] * (n - len(a_ids))
    b = list(b_ids) + [pad] * (n - len(b_ids))
    return sum(x != y for x, y in zip(a, b, strict=True)) / n


def jaccard_distance(a: str, b: str) -> float:
    """One minus the Jaccard similarity of the lowercased word sets."""
    x = set(a.lower().split())
    y = set(b.lower().split())
    union = x | y
    if not union:
        return 0.0
    return 1.0 - len(x & y) / len(union)


def bleu_score(reference: str, candidate: str) -> float:
    """Sentence BLEU of ``candidate`` against ``reference``, in [0, 100].

    Measures how well a variant reproduces the unwatermarked baseline answer.
    """
    if not reference.strip() or not candidate.strip():
        return 0.0
    return sentence_bleu(candidate, [reference]).score


def pairwise_cosine_similarity(
    a: NDArray[np.floating], b: NDArray[np.floating]
) -> NDArray[np.floating]:
    """Row-wise cosine similarity between two ``(n, d)`` embedding matrices.

    Rows with zero norm (e.g. embeddings of empty strings) yield a similarity
    of 0 instead of NaN.
    """
    if a.shape != b.shape:
        msg = f"Embedding matrices must have the same shape, got {a.shape} and {b.shape}"
        raise ValueError(msg)

    def normalize(matrix: NDArray[np.floating]) -> NDArray[np.floating]:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0.0, 1.0, norms)

    return np.sum(normalize(a) * normalize(b), axis=1)
