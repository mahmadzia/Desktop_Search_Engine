"""
config.py - Central configuration for the Desktop Search Engine.
All paths, toggles, and constants are defined here for easy modification.
"""

import os

# ─────────────────────────── PATHS ───────────────────────────
# Base directory of this project
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Directory where the 50,000+ .txt files are stored
DATA_DIR = os.path.join(BASE_DIR, "data")

# Directory where the inverted index and mappings are saved
INDEX_DIR = os.path.join(BASE_DIR, "index")

# ─────────────────────────── SEARCH ──────────────────────────
# Default number of top results to return
TOP_K = 10

# ─────────────────────────── PREPROCESSING DEFAULTS ──────────
# These are the DEFAULT values. The GUI allows turning each on/off.
STOPWORDS_ENABLED = True
STEMMING_ENABLED = True
LEMMATIZATION_ENABLED = False  # Off by default (use stemming OR lemmatization)

# ─────────────────────────── DATA GENERATION ─────────────────
# Number of synthetic .txt files to generate
NUM_FILES = 50000

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)
