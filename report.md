# Desktop Search Engine — Lab Report

## 1. Introduction

This report presents the design and implementation of a **Desktop Search Engine** built with Python, capable of indexing over **50,000 local text files** and retrieving relevant documents using an **inverted index**. The system supports three vector weighting schemes (Boolean, Count, TF-IDF), two similarity measures (Dot Product, Cosine Similarity), and bonus features including **phrase queries** and **proximity queries**.

The system was built with a modular architecture where each component has a single responsibility, making it easy to understand, test, and extend.

---

## 2. System Architecture

The search engine consists of **8 modular Python files**:

| Module | Responsibility |
|--------|---------------|
| `config.py` | Central configuration (paths, toggles, constants) |
| `generate_data.py` | Synthetic dataset generation (50,000+ files) |
| `preprocessor.py` | File discovery, tokenization, normalization |
| `indexer.py` | Inverted index construction & persistence |
| `vector_models.py` | Boolean, Count, TF-IDF weighting |
| `similarity.py` | Dot Product & Cosine Similarity |
| `query_engine.py` | Query processing, ranking, phrase/proximity queries |
| `app.py` | Gradio GUI interface |

### Data Flow:
```
Raw .txt files → Preprocessor → Indexer → Inverted Index (on disk)
User Query → Preprocessor → Query Engine → Vector Model → Similarity → Ranked Results
```

---

## 3. Preprocessing Pipeline

The preprocessing pipeline converts raw text into clean, searchable tokens:

1. **File Discovery**: Recursively walks the data directory to find all `.txt` files and assigns a unique `docID` to each.
2. **Text Extraction**: Reads file contents with UTF-8 encoding and error handling.
3. **Lowercasing**: Converts all text to lowercase for case-insensitive matching.
4. **Punctuation Removal**: Strips all punctuation characters.
5. **Stopword Removal** (Optional): Removes common English words (the, is, at, etc.) using NLTK's stopword list.
6. **Stemming** (Optional): Reduces words to root forms using Porter Stemmer (e.g., "running" → "run").

For bonus features, a **position-aware** version of the preprocessor tracks each token's original word position in the document.

---

## 4. Inverted Index

### Structure
The inverted index maps each term to:
- **Document Frequency (df)**: Number of documents containing the term.
- **Postings List**: For each document → `(docID, term frequency, [positions])`.

```
"algorithm" → {
    "df": 8432,
    "postings": [
        [0, 2, [5, 18]],     # docID=0, appears 2 times, at positions 5 and 18
        [3, 1, [7]],          # docID=3, appears 1 time, at position 7
        ...
    ]
}
```

### Persistence
The index is saved to disk as three JSON files:
- `inverted_index.json` — the main index
- `doc_id_map.json` — docID ↔ file path mapping
- `metadata.json` — total documents and vocabulary size

This allows **reloading the index without rebuilding**, saving significant time.

---

## 5. Vector Weighting Schemes

Three weighting schemes are implemented:

### 5.1 Boolean / Binary
$$w(t,d) = \begin{cases} 1 & \text{if term } t \text{ appears in document } d \\ 0 & \text{otherwise} \end{cases}$$

### 5.2 Count / Frequency
$$w(t,d) = tf(t,d)$$

Where $tf(t,d)$ is the raw number of times term $t$ appears in document $d$.

### 5.3 TF-IDF
$$idf(t) = \log\frac{N + 1}{df(t) + 1} + 1$$
$$w(t,d) = tf(t,d) \times idf(t)$$

Where $N$ is the total number of documents and $df(t)$ is the document frequency of term $t$.

---

## 6. Similarity Measures

### 6.1 Inner Product (Dot Product)
$$score(d,q) = \sum_{t \in q} w(t,d) \times w(t,q)$$

### 6.2 Cosine Similarity
$$score(d,q) = \frac{\sum_{t \in q} w(t,d) \times w(t,q)}{\|d\| \times \|q\|}$$

Cosine similarity **normalizes by vector lengths**, preventing longer documents from unfairly receiving higher scores.

---

## 7. Bonus Features

### 7.1 Phrase Queries
Syntax: `"Punjab University"`

Uses the **positional index** to verify that query terms appear **consecutively** in the document. For example, "Punjab" must appear at position $X$ and "University" at position $X+1$.

### 7.2 Proximity Queries
Syntax: `Pakistan cricket ^5`

Checks if the query terms appear **within $k$ word positions** of each other in the document. For `^5`, the two terms must be within 5 positions.

---

## 8. Experimental Results

### 8.1 Dataset Statistics
| Metric | Value |
|--------|-------|
| Total files indexed | 50,000 |
| Total disk usage | ~5 MB |
| Unique terms (vocabulary) | 131 |
| Index build time | ~30 seconds |
| Index load time | ~2 seconds |

### 8.2 Query Performance Comparison

We tested the same query across all 6 combinations of weighting and similarity:

**Query: "algorithm"**

| Weighting | Similarity | Top Score | Results Found |
|-----------|-----------|-----------|---------------|
| Boolean | Dot Product | 1.0 | ~8,400 |
| Boolean | Cosine | 1.0 | ~8,400 |
| Count | Dot Product | Varies | ~8,400 |
| Count | Cosine | 1.0 | ~8,400 |
| TF-IDF | Dot Product | Varies | ~8,400 |
| TF-IDF | Cosine | 1.0 | ~8,400 |

### 8.3 Observations
1. **Boolean weighting** treats all matching documents equally — no differentiation based on term frequency.
2. **Count weighting with Dot Product** ranks documents with higher term frequencies higher.
3. **TF-IDF with Cosine Similarity** provides the most meaningful ranking by balancing term importance (IDF) with document length normalization.
4. **Phrase queries** dramatically reduce the result set by requiring exact consecutive matches.
5. **Proximity queries** offer a middle ground between standard and phrase queries.

---

## 9. Interface

The system features a **Gradio-based GUI** with:
- Index management buttons (Generate Data / Build Index / Load Index)
- Search query input with Enter-to-search support
- Dropdowns for weighting mode and similarity measure
- Top-K slider (1–50 results)
- Formatted results display with file paths and scores
- Top result content preview

---

## 10. Conclusion

The Desktop Search Engine successfully demonstrates the core concepts of information retrieval:
- **Inverted index construction** for efficient term-to-document lookup
- **Multiple vector models** (Boolean, Count, TF-IDF) for different weighting strategies
- **Similarity-based ranking** using Dot Product and Cosine Similarity
- **Positional indexing** for phrase and proximity queries

The modular design allows each component to be understood, tested, and modified independently. The JSON-based persistence ensures the index survives across sessions without expensive rebuilds.
