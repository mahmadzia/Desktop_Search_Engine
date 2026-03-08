"""
vector_models.py - Compute document/query weights using 3 vector variants.

Supports:
    1. Boolean / Binary: weight = 1 if term in doc, else 0
    2. Count / Frequency: weight = raw term frequency
    3. TF-IDF: weight = tf(t,d) × idf(t)
       where idf(t) = log((N + 1) / (df(t) + 1)) + 1

Usage:
    from vector_models import compute_doc_weight, compute_query_vector
"""

import math


# ──────────────── WEIGHT FUNCTIONS ────────────────────────────

def boolean_weight(tf):
    """
    Boolean / Binary weighting.
    Returns 1 if the term appears at all, 0 otherwise.

    Args:
        tf (int): Term frequency in the document.

    Returns:
        float: 1.0 or 0.0
    """
    return 1.0 if tf > 0 else 0.0


def count_weight(tf):
    """
    Count / Frequency weighting.
    Returns the raw term frequency.

    Args:
        tf (int): Term frequency in the document.

    Returns:
        float: The raw count.
    """
    return float(tf)


def tfidf_weight(tf, df, total_docs):
    """
    TF-IDF weighting.
    Formula: w(t,d) = tf(t,d) × idf(t)
    where:  idf(t) = log((N + 1) / (df(t) + 1)) + 1

    Args:
        tf (int):         Term frequency in the document.
        df (int):         Document frequency (how many docs contain this term).
        total_docs (int): Total number of documents (N).

    Returns:
        float: The TF-IDF weight.
    """
    idf = math.log((total_docs + 1) / (df + 1)) + 1
    return tf * idf


# ──────────────── COMPUTE WEIGHTS ─────────────────────────────

def get_weight(tf, df, total_docs, mode="tfidf"):
    """
    Compute the weight for a term based on the selected weighting mode.

    Args:
        tf (int):         Term frequency.
        df (int):         Document frequency.
        total_docs (int): Total documents in the collection.
        mode (str):       One of "boolean", "count", "tfidf".

    Returns:
        float: The computed weight.
    """
    if mode == "boolean":
        return boolean_weight(tf)
    elif mode == "count":
        return count_weight(tf)
    elif mode == "tfidf":
        return tfidf_weight(tf, df, total_docs)
    else:
        raise ValueError(f"Unknown weighting mode: {mode}. Use 'boolean', 'count', or 'tfidf'.")


def compute_query_vector(query_tokens, inverted_index, total_docs, mode="tfidf"):
    """
    Compute the weight vector for a query.

    The query is treated like a small document:
    - Count how many times each term appears in the query
    - Apply the selected weighting scheme

    Args:
        query_tokens (list[str]): Preprocessed query tokens.
        inverted_index (dict):    The inverted index.
        total_docs (int):         Total documents in the collection.
        mode (str):               Weighting mode: "boolean", "count", "tfidf".

    Returns:
        dict: term → weight mapping for the query.
              Example: {"algorithm": 2.45, "neural": 1.87}
    """
    # Count term frequencies in the query
    query_tf = {}
    for token in query_tokens:
        query_tf[token] = query_tf.get(token, 0) + 1

    # Compute weights
    query_vector = {}
    for term, tf in query_tf.items():
        # Get document frequency from the index (0 if term not in index)
        df = inverted_index.get(term, {}).get("df", 0)
        weight = get_weight(tf, df, total_docs, mode)
        if weight > 0:
            query_vector[term] = weight

    return query_vector
