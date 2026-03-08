# 🔍 Desktop Search Engine

A desktop keyword search engine built with Python that indexes **50,000+ local .txt files** using an **inverted index** and retrieves documents with ranked relevance scoring.

## Features

- **3 Vector Weighting Schemes**: Boolean/Binary, Count/Frequency, TF-IDF
- **2 Similarity Measures**: Dot Product, Cosine Similarity
- **Phrase Queries**: `"Punjab University"` — find exact phrases
- **Proximity Queries**: `Pakistan cricket ^5` — terms within 5 words
- **Gradio GUI**: Modern web-based interface
- **Persistent Index**: Save/load without rebuilding

## Project Structure

```
├── config.py           # Configuration constants
├── preprocessor.py     # File discovery & text preprocessing
├── indexer.py          # Inverted index build/save/load
├── vector_models.py    # Boolean, Count, TF-IDF weighting
├── similarity.py       # Dot product & cosine similarity
├── query_engine.py     # Query processing & ranking
├── app.py              # Gradio GUI
├── generate_data.py    # Synthetic data generator
└── README.md           # This file
```

## Quick Start

### 1. Install Dependencies
```bash
pip install nltk gradio
```

### 2. Launch the App
```bash
python app.py
```

### 3. In the GUI:
1. Click **"Generate Data"** to create 50,000 test files (~5 MB)
2. Click **"Build Index"** to build the inverted index
3. Type a query and click **"Search"**

## Query Examples

| Query | Type | Description |
|-------|------|-------------|
| `algorithm` | Standard | Find docs mentioning "algorithm" |
| `neural networks` | Standard | Find docs with either term |
| `"Punjab University"` | Phrase | Exact phrase match only |
| `Pakistan cricket ^5` | Proximity | Terms within 5 words |

## Technical Details

- **Preprocessing**: lowercase → punctuation removal → stopword removal → Porter stemming
- **TF-IDF Formula**: `w(t,d) = tf(t,d) × (log((N+1)/(df(t)+1)) + 1)`
- **Index Persistence**: JSON format (human-readable)
- **Positional Index**: Stores word positions for phrase/proximity queries
