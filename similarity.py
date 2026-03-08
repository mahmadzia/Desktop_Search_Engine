"""
similarity.py - Compute similarity between document and query vectors.

Supports:
    1. Inner Product (Dot Product): score = Σ w(t,d) × w(t,q)
    2. Cosine Similarity:           score = dot(d,q) / (||d|| × ||q||)

Usage:
    from similarity import dot_product, cosine_similarity
"""

import math


def dot_product(doc_weights, query_vector):
    """
    Compute the Inner Product (Dot Product) between a document and a query.

    Formula: score(d,q) = Σ w(t,d) × w(t,q)
                          (summed over all terms t that appear in BOTH d and q)

    Args:
        doc_weights (dict): term → weight for the document.
        query_vector (dict): term → weight for the query.

    Returns:
        float: The dot product score.
    """
    score = 0.0

    # Only iterate over terms in the query (usually smaller)
    for term, q_weight in query_vector.items():
        if term in doc_weights:
            score += doc_weights[term] * q_weight

    return score


def cosine_similarity(doc_weights, query_vector, doc_norm=None):
    """
    Compute the Cosine Similarity between a document and a query.

    Formula: score(d,q) = dot(d,q) / (||d|| × ||q||)

    Cosine similarity normalizes by vector lengths, so longer documents
    don't automatically get higher scores.

    Args:
        doc_weights (dict):  term → weight for the document.
        query_vector (dict): term → weight for the query.
        doc_norm (float):    Pre-computed norm of the document vector (optional).
                             If None, it will be computed on the fly.

    Returns:
        float: Cosine similarity score (between 0 and 1 for non-negative weights).
    """
    # Compute the dot product
    dot = dot_product(doc_weights, query_vector)

    if dot == 0:
        return 0.0

    # Compute document norm (||d||) if not pre-computed
    if doc_norm is None:
        doc_norm = math.sqrt(sum(w ** 2 for w in doc_weights.values()))

    # Compute query norm (||q||)
    query_norm = math.sqrt(sum(w ** 2 for w in query_vector.values()))

    # Avoid division by zero
    if doc_norm == 0 or query_norm == 0:
        return 0.0

    return dot / (doc_norm * query_norm)


def compute_similarity(doc_weights, query_vector, mode="cosine", doc_norm=None):
    """
    Compute similarity using the selected measure.

    Args:
        doc_weights (dict):  term → weight for the document.
        query_vector (dict): term → weight for the query.
        mode (str):          "dot_product" or "cosine".
        doc_norm (float):    Pre-computed document vector norm (for cosine).

    Returns:
        float: The similarity score.
    """
    if mode == "dot_product":
        return dot_product(doc_weights, query_vector)
    elif mode == "cosine":
        return cosine_similarity(doc_weights, query_vector, doc_norm)
    else:
        raise ValueError(f"Unknown similarity mode: {mode}. Use 'dot_product' or 'cosine'.")
