"""
indexer.py - Build, save, and load the Inverted Index.

The inverted index maps each term to:
    - df: Document Frequency (how many documents contain this term)
    - postings: List of (docID, tf, positions) tuples
        - tf: Term Frequency (how many times the term appears in that doc)
        - positions: List of word positions (for phrase/proximity queries)

The index also stores:
    - doc_id_map: docID → file path mapping
    - total_docs: Total number of documents (N)

Usage:
    from indexer import build_index, save_index, load_index
"""

import os
import json
import time

from config import INDEX_DIR, STOPWORDS_ENABLED, STEMMING_ENABLED, LEMMATIZATION_ENABLED
from preprocessor import discover_files, read_file, preprocess_text_with_positions


# ──────────────── BUILD THE INDEX ─────────────────────────────

def build_index(data_dir=None, use_stopwords=STOPWORDS_ENABLED,
                use_stemming=STEMMING_ENABLED,
                use_lemmatization=LEMMATIZATION_ENABLED):
    """
    Build the inverted index from all .txt files in data_dir.

    Args:
        data_dir (str):           Directory containing .txt files. Uses config default if None.
        use_stopwords (bool):     Whether to remove stopwords during preprocessing.
        use_stemming (bool):      Whether to apply stemming during preprocessing.
        use_lemmatization (bool): Whether to apply lemmatization during preprocessing.

    Returns:
        tuple: (inverted_index, doc_id_map, total_docs)
            - inverted_index (dict): term → {"df": int, "postings": [[docID, tf, [positions]], ...]}
            - doc_id_map (dict): docID → file_path
            - total_docs (int): Total number of documents indexed
    """
    # Step 1: Discover all .txt files
    if data_dir:
        doc_id_map = discover_files(data_dir)
    else:
        doc_id_map = discover_files()

    total_docs = len(doc_id_map)

    if total_docs == 0:
        print("No .txt files found! Please generate data first.")
        return {}, {}, 0

    # Log which preprocessing options are active
    print(f"  Preprocessing: stopwords={'ON' if use_stopwords else 'OFF'}, "
          f"stemming={'ON' if use_stemming else 'OFF'}, "
          f"lemmatization={'ON' if use_lemmatization else 'OFF'}")

    # Step 2: Build the inverted index
    inverted_index = {}
    start_time = time.time()

    for doc_id, filepath in doc_id_map.items():
        # Read the file
        text = read_file(filepath)
        if not text:
            continue

        # Preprocess with positions, passing the toggle settings
        token_positions = preprocess_text_with_positions(
            text,
            use_stopwords=use_stopwords,
            use_stemming=use_stemming,
            use_lemmatization=use_lemmatization,
        )

        # Count term frequencies and collect positions for this document
        term_data = {}  # term → {"tf": count, "positions": [pos1, pos2, ...]}
        for token, position in token_positions:
            if token not in term_data:
                term_data[token] = {"tf": 0, "positions": []}
            term_data[token]["tf"] += 1
            term_data[token]["positions"].append(position)

        # Add to inverted index
        for term, data in term_data.items():
            if term not in inverted_index:
                inverted_index[term] = {"df": 0, "postings": []}

            inverted_index[term]["df"] += 1
            inverted_index[term]["postings"].append(
                [doc_id, data["tf"], data["positions"]]
            )

        # Print progress every 10,000 documents
        if (doc_id + 1) % 10000 == 0:
            elapsed = time.time() - start_time
            print(f"  Indexed {doc_id + 1:,} / {total_docs:,} docs ({elapsed:.1f}s)")

    elapsed = time.time() - start_time
    print(f"Index built! {len(inverted_index):,} unique terms from {total_docs:,} docs in {elapsed:.1f}s")

    return inverted_index, doc_id_map, total_docs


# ──────────────── SAVE INDEX TO DISK ──────────────────────────

def save_index(inverted_index, doc_id_map, total_docs,
               use_stopwords=True, use_stemming=True, use_lemmatization=False,
               index_dir=INDEX_DIR):
    """
    Save the inverted index and metadata to disk as JSON files.
    Also saves which preprocessing settings were used, so the query
    engine can use the same settings when searching.

    Args:
        inverted_index (dict): The inverted index.
        doc_id_map (dict): docID → file path mapping.
        total_docs (int): Total number of documents.
        use_stopwords (bool): Whether stopwords were removed.
        use_stemming (bool): Whether stemming was applied.
        use_lemmatization (bool): Whether lemmatization was applied.
        index_dir (str): Directory to save files in.
    """
    os.makedirs(index_dir, exist_ok=True)

    # Save inverted index
    index_path = os.path.join(index_dir, "inverted_index.json")
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(inverted_index, f)
    print(f"Saved inverted index to: {index_path}")

    # Save document ID mapping (convert int keys to strings for JSON)
    map_path = os.path.join(index_dir, "doc_id_map.json")
    str_map = {str(k): v for k, v in doc_id_map.items()}
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(str_map, f)
    print(f"Saved doc ID map to: {map_path}")

    # Save metadata (including preprocessing settings)
    meta_path = os.path.join(index_dir, "metadata.json")
    metadata = {
        "total_docs": total_docs,
        "vocab_size": len(inverted_index),
        "preprocessing": {
            "stopwords": use_stopwords,
            "stemming": use_stemming,
            "lemmatization": use_lemmatization,
        },
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to: {meta_path}")


# ──────────────── LOAD INDEX FROM DISK ────────────────────────

def load_index(index_dir=INDEX_DIR):
    """
    Load a previously saved inverted index from disk.

    Args:
        index_dir (str): Directory containing the saved index files.

    Returns:
        tuple: (inverted_index, doc_id_map, total_docs, preprocessing_settings)
               preprocessing_settings is a dict with keys: stopwords, stemming, lemmatization
               Returns (None, None, None, None) if files not found.
    """
    index_path = os.path.join(index_dir, "inverted_index.json")
    map_path = os.path.join(index_dir, "doc_id_map.json")
    meta_path = os.path.join(index_dir, "metadata.json")

    # Check if all files exist
    if not all(os.path.exists(p) for p in [index_path, map_path, meta_path]):
        print("Index files not found. Please build the index first.")
        return None, None, None, None

    print("Loading index from disk...")
    start_time = time.time()

    # Load inverted index
    with open(index_path, "r", encoding="utf-8") as f:
        inverted_index = json.load(f)

    # Load doc ID map (convert string keys back to integers)
    with open(map_path, "r", encoding="utf-8") as f:
        str_map = json.load(f)
        doc_id_map = {int(k): v for k, v in str_map.items()}

    # Load metadata
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
        total_docs = metadata["total_docs"]
        # Load preprocessing settings (with defaults for backward compatibility)
        preprocessing = metadata.get("preprocessing", {
            "stopwords": True, "stemming": True, "lemmatization": False,
        })

    elapsed = time.time() - start_time
    print(f"Index loaded! {len(inverted_index):,} terms, {total_docs:,} docs in {elapsed:.1f}s")
    print(f"  Preprocessing used: stopwords={'ON' if preprocessing['stopwords'] else 'OFF'}, "
          f"stemming={'ON' if preprocessing['stemming'] else 'OFF'}, "
          f"lemmatization={'ON' if preprocessing['lemmatization'] else 'OFF'}")

    return inverted_index, doc_id_map, total_docs, preprocessing


# ──────────────── MAIN (for standalone testing) ───────────────

if __name__ == "__main__":
    # Build, save, and test reload
    index, doc_map, n_docs = build_index()

    if n_docs > 0:
        save_index(index, doc_map, n_docs)

        # Test reloading
        index2, doc_map2, n_docs2, preproc = load_index()
        print(f"\nReload test: {n_docs2} docs, {len(index2)} terms")
        print(f"Preprocessing: {preproc}")
        print("Reload successful!" if n_docs == n_docs2 else "ERROR: Mismatch!")
