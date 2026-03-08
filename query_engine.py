"""
query_engine.py - Search, rank, and return results.

Handles:
    1. Standard keyword queries → ranked by similarity
    2. Phrase queries (bonus) → "exact phrase" in quotes
    3. Proximity queries (bonus) → word1 word2 ^k (within k positions)

The query is preprocessed using the SAME settings that were used
to build the index (stopwords, stemming, lemmatization).

Usage:
    from query_engine import search
"""

import math
import os
import re

from preprocessor import preprocess_text
from vector_models import get_weight, compute_query_vector
from similarity import compute_similarity
from config import TOP_K


# ──────────────── PHRASE QUERY CHECK ──────────────────────────

def check_phrase(positions_list):
    """
    Check if terms appear consecutively in a document (phrase query).

    For a phrase like "Punjab University", we check if "punjab" appears
    at position X and "univers" (stemmed) appears at position X+1.

    Args:
        positions_list (list[list[int]]): List of position lists, one per query term.

    Returns:
        bool: True if the phrase exists in the document.
    """
    if not positions_list or len(positions_list) < 2:
        return True  # Single term always matches

    # Start with positions of the first term
    current_positions = set(positions_list[0])

    # For each subsequent term, check if it appears at current_pos + 1
    for i in range(1, len(positions_list)):
        next_positions = set(positions_list[i])
        current_positions = {p + 1 for p in current_positions if (p + 1) in next_positions}

        if not current_positions:
            return False  # No consecutive match found

    return True


def check_proximity(positions_a, positions_b, max_distance):
    """
    Check if two terms appear within max_distance positions of each other.

    Args:
        positions_a (list[int]): Positions of term A in the document.
        positions_b (list[int]): Positions of term B in the document.
        max_distance (int):      Maximum allowed distance between terms.

    Returns:
        bool: True if any pair of positions is within max_distance.
    """
    for pos_a in positions_a:
        for pos_b in positions_b:
            if abs(pos_a - pos_b) <= max_distance:
                return True
    return False


# ──────────────── PARSE QUERY TYPE ────────────────────────────

def parse_query(query_text, use_stopwords=True, use_stemming=True,
                use_lemmatization=False):
    """
    Determine the type of query and extract its components.
    Uses the SAME preprocessing settings as the index.

    Query types:
        1. Phrase query:    "Punjab University" → terms must be consecutive
        2. Proximity query: Pakistan cricket ^5  → terms within 5 positions
        3. Standard query:  search engine algorithm → normal keyword search

    Args:
        query_text (str):         Raw query string from the user.
        use_stopwords (bool):     Whether stopwords were removed in the index.
        use_stemming (bool):      Whether stemming was applied in the index.
        use_lemmatization (bool): Whether lemmatization was applied in the index.

    Returns:
        dict with keys:
            - "type": "phrase", "proximity", or "standard"
            - "tokens": preprocessed query tokens
            - "raw_terms": original terms before preprocessing
            - "distance": max distance (only for proximity queries)
    """
    query_text = query_text.strip()

    # Check for phrase query: "some phrase"
    phrase_match = re.match(r'^"(.+)"$', query_text)
    if phrase_match:
        phrase_text = phrase_match.group(1)
        tokens = preprocess_text(phrase_text, use_stopwords, use_stemming, use_lemmatization)
        return {"type": "phrase", "tokens": tokens, "raw_terms": phrase_text.split()}

    # Check for proximity query: word1 word2 ^k
    proximity_match = re.match(r'^(.+?)\s*\^(\d+)$', query_text)
    if proximity_match:
        terms_text = proximity_match.group(1)
        distance = int(proximity_match.group(2))
        tokens = preprocess_text(terms_text, use_stopwords, use_stemming, use_lemmatization)
        return {
            "type": "proximity",
            "tokens": tokens,
            "raw_terms": terms_text.split(),
            "distance": distance,
        }

    # Standard keyword query
    tokens = preprocess_text(query_text, use_stopwords, use_stemming, use_lemmatization)
    return {"type": "standard", "tokens": tokens, "raw_terms": query_text.split()}


# ──────────────── MAIN SEARCH FUNCTION ────────────────────────

def search(query_text, inverted_index, doc_id_map, total_docs,
           weight_mode="tfidf", sim_mode="cosine", top_k=TOP_K,
           use_stopwords=True, use_stemming=True, use_lemmatization=False):
    """
    Search the index and return top-k ranked documents.

    IMPORTANT: The query is preprocessed using the same settings
    (stopwords, stemming, lemmatization) that were used to build the index.

    Args:
        query_text (str):         Raw query string from the user.
        inverted_index (dict):    The inverted index.
        doc_id_map (dict):        docID → file path mapping.
        total_docs (int):         Total number of documents.
        weight_mode (str):        "boolean", "count", or "tfidf".
        sim_mode (str):           "dot_product" or "cosine".
        top_k (int):              Number of top results to return.
        use_stopwords (bool):     Whether stopwords were removed in the index.
        use_stemming (bool):      Whether stemming was applied in the index.
        use_lemmatization (bool): Whether lemmatization was applied in the index.

    Returns:
        list[dict]: List of results, each with:
            - "rank": Position in results (1-based)
            - "doc_id": Document ID
            - "filepath": Path to the file
            - "score": Similarity score
            - "filename": Just the filename
    """
    # Step 1: Parse the query (using same preprocessing as the index)
    parsed = parse_query(query_text, use_stopwords, use_stemming, use_lemmatization)
    query_tokens = parsed["tokens"]

    if not query_tokens:
        return []

    # Step 2: Compute query vector
    query_vector = compute_query_vector(query_tokens, inverted_index, total_docs, weight_mode)

    if not query_vector:
        return []

    # Step 3: Find candidate documents (docs that contain at least one query term)
    candidate_docs = set()
    for term in query_tokens:
        if term in inverted_index:
            for posting in inverted_index[term]["postings"]:
                candidate_docs.add(posting[0])  # posting[0] = docID

    # Step 4: Score each candidate document
    scores = []
    for doc_id in candidate_docs:
        # Build the document weight vector (only for query terms)
        doc_weights = {}
        term_positions = {}  # For phrase/proximity queries

        for term in query_tokens:
            if term not in inverted_index:
                continue

            # Find this document's posting for this term
            for posting in inverted_index[term]["postings"]:
                if posting[0] == doc_id:
                    tf = posting[1]           # term frequency
                    positions = posting[2]     # word positions
                    df = inverted_index[term]["df"]

                    doc_weights[term] = get_weight(tf, df, total_docs, weight_mode)
                    term_positions[term] = positions
                    break

        # Step 4a: For phrase queries, check if terms appear consecutively
        if parsed["type"] == "phrase":
            positions_list = [term_positions.get(t, []) for t in query_tokens]
            if not check_phrase(positions_list):
                continue  # Skip this doc — phrase not found

        # Step 4b: For proximity queries, check distance constraint
        if parsed["type"] == "proximity" and len(query_tokens) >= 2:
            distance = parsed["distance"]
            proximity_ok = True
            for i in range(len(query_tokens) - 1):
                pos_a = term_positions.get(query_tokens[i], [])
                pos_b = term_positions.get(query_tokens[i + 1], [])
                if not pos_a or not pos_b or not check_proximity(pos_a, pos_b, distance):
                    proximity_ok = False
                    break
            if not proximity_ok:
                continue  # Skip this doc — proximity constraint not met

        # Compute document norm for cosine similarity
        doc_norm = math.sqrt(sum(w ** 2 for w in doc_weights.values())) if doc_weights else 0

        # Compute similarity score
        score = compute_similarity(doc_weights, query_vector, sim_mode, doc_norm)

        if score > 0:
            scores.append((doc_id, score))

    # Step 5: Sort by score (highest first) and take top-k
    scores.sort(key=lambda x: x[1], reverse=True)
    top_results = scores[:top_k]

    # Step 6: Format results
    results = []
    for rank, (doc_id, score) in enumerate(top_results, start=1):
        filepath = doc_id_map.get(doc_id, "Unknown")
        filename = os.path.basename(filepath)
        results.append({
            "rank": rank,
            "doc_id": doc_id,
            "filepath": filepath,
            "filename": filename,
            "score": round(score, 6),
        })

    return results
