"""
preprocessor.py - Text preprocessing pipeline for the search engine.

Handles:
    1. Recursive file discovery (find all .txt files)
    2. Text extraction (read file contents)
    3. Tokenization (split text into words)
    4. Normalization (lowercase, remove punctuation)
    5. Optional stopword removal, stemming, and lemmatization

All preprocessing toggles (stopwords, stemming, lemmatization) can be
controlled dynamically via function parameters. This allows the GUI
to let the teacher turn each one on/off independently.

Usage:
    from preprocessor import discover_files, preprocess_text
"""

import os
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

from config import (
    DATA_DIR, STOPWORDS_ENABLED, STEMMING_ENABLED, LEMMATIZATION_ENABLED,
)

# ──────────────── INITIALIZE NLP TOOLS ────────────────────────
# These are loaded once at startup to avoid reloading on every call.

# English stopwords list (common words like "the", "is", "at")
STOP_WORDS = set(stopwords.words("english"))

# Porter Stemmer: reduces words to root form (running → run)
stemmer = PorterStemmer()

# WordNet Lemmatizer: reduces words to dictionary form (better → good)
lemmatizer = WordNetLemmatizer()


# ──────────────── FILE DISCOVERY ──────────────────────────────

def discover_files(data_dir=DATA_DIR):
    """
    Recursively find all .txt files in the given directory.

    Args:
        data_dir (str): Root directory to search in.

    Returns:
        dict: Mapping of docID (int) → file_path (str).
              Example: {0: "C:/data/doc_00001.txt", 1: "C:/data/doc_00002.txt", ...}
    """
    doc_id_map = {}
    doc_id = 0

    for root, dirs, files in os.walk(data_dir):
        for filename in sorted(files):
            if filename.lower().endswith(".txt"):
                filepath = os.path.join(root, filename)
                doc_id_map[doc_id] = filepath
                doc_id += 1

    print(f"Discovered {len(doc_id_map):,} .txt files in: {data_dir}")
    return doc_id_map


# ──────────────── TEXT EXTRACTION ─────────────────────────────

def read_file(filepath):
    """
    Read and return the text content of a file.

    Args:
        filepath (str): Path to the .txt file.

    Returns:
        str: File content, or empty string if file can't be read.
    """
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as e:
        print(f"Warning: Could not read {filepath}: {e}")
        return ""


# ──────────────── TOKENIZATION & NORMALIZATION ────────────────

def preprocess_text(text, use_stopwords=STOPWORDS_ENABLED,
                    use_stemming=STEMMING_ENABLED,
                    use_lemmatization=LEMMATIZATION_ENABLED):
    """
    Convert raw text into a list of clean tokens.

    Steps:
        1. Convert to lowercase
        2. Remove punctuation
        3. Split into individual words (tokens)
        4. Remove stopwords (if use_stopwords=True)
        5. Apply stemming (if use_stemming=True)
        6. Apply lemmatization (if use_lemmatization=True)

    Note: Stemming and lemmatization can both be on at the same time.
          In that case, stemming is applied first, then lemmatization.

    Args:
        text (str):               Raw text string.
        use_stopwords (bool):     Whether to remove stopwords.
        use_stemming (bool):      Whether to apply Porter Stemming.
        use_lemmatization (bool): Whether to apply WordNet Lemmatization.

    Returns:
        list[str]: List of cleaned tokens.
    """
    # Step 1: Lowercase
    text = text.lower()

    # Step 2: Remove punctuation (replace with spaces)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))

    # Step 3: Tokenize (split on whitespace)
    tokens = text.split()

    # Step 4: Remove stopwords (if enabled)
    if use_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]

    # Step 5: Apply stemming (if enabled)
    if use_stemming:
        tokens = [stemmer.stem(t) for t in tokens]

    # Step 6: Apply lemmatization (if enabled)
    if use_lemmatization:
        tokens = [lemmatizer.lemmatize(t) for t in tokens]

    return tokens


def preprocess_text_with_positions(text, use_stopwords=STOPWORDS_ENABLED,
                                   use_stemming=STEMMING_ENABLED,
                                   use_lemmatization=LEMMATIZATION_ENABLED):
    """
    Same as preprocess_text, but also returns the original position
    of each token in the document. Needed for phrase/proximity queries.

    Args:
        text (str):               Raw text string.
        use_stopwords (bool):     Whether to remove stopwords.
        use_stemming (bool):      Whether to apply Porter Stemming.
        use_lemmatization (bool): Whether to apply WordNet Lemmatization.

    Returns:
        list[tuple]: List of (token, position) tuples.
                     Position is the word's index in the original text.
    """
    # Step 1: Lowercase
    text = text.lower()

    # Step 2: Remove punctuation
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))

    # Step 3: Tokenize
    raw_tokens = text.split()

    # Step 4, 5, 6: Filter and transform, tracking original positions
    result = []
    for position, token in enumerate(raw_tokens):
        # Skip stopwords (if enabled)
        if use_stopwords and token in STOP_WORDS:
            continue

        # Apply stemming (if enabled)
        if use_stemming:
            token = stemmer.stem(token)

        # Apply lemmatization (if enabled)
        if use_lemmatization:
            token = lemmatizer.lemmatize(token)

        result.append((token, position))

    return result
