"""
generate_data.py - Generate 50,000+ lightweight synthetic .txt files.
Each file contains 2-5 short sentences using varied vocabulary pools.
Total disk usage: ~5 MB.

Usage:
    python generate_data.py
"""

import os
import random
from config import DATA_DIR, NUM_FILES

# ──────────────────── VOCABULARY POOLS ────────────────────────
# Each pool represents a topic. Files randomly mix topics for variety.

SUBJECTS = [
    "the student", "the teacher", "the researcher", "the engineer",
    "the doctor", "the scientist", "the athlete", "the programmer",
    "the artist", "the manager", "the journalist", "the musician",
    "the professor", "the chef", "the pilot", "the farmer",
    "Pakistan", "Punjab University", "the cricket team", "the hospital",
    "the government", "the company", "the university", "the school",
    "artificial intelligence", "machine learning", "deep learning",
    "natural language processing", "computer vision", "data science",
]

VERBS = [
    "studies", "analyzes", "develops", "creates", "designs",
    "implements", "researches", "explores", "discovers", "builds",
    "teaches", "explains", "writes", "presents", "manages",
    "improves", "tests", "evaluates", "compares", "processes",
    "trains", "deploys", "optimizes", "monitors", "supports",
]

OBJECTS = [
    "algorithms", "neural networks", "datasets", "models",
    "applications", "systems", "frameworks", "solutions",
    "documents", "reports", "experiments", "projects",
    "software", "databases", "networks", "protocols",
    "text data", "search engines", "web pages", "information",
    "the results", "the performance", "the accuracy", "the data",
    "cricket matches", "medical records", "financial reports",
    "student records", "research papers", "news articles",
]

LOCATIONS = [
    "in Lahore", "in Islamabad", "in Karachi", "in the lab",
    "at the university", "at the hospital", "at the office",
    "in the classroom", "on the field", "in the library",
    "at the conference", "in the workshop", "at the seminar",
    "in Pakistan", "around the world", "in the department",
]

ADJECTIVES = [
    "efficient", "modern", "advanced", "simple", "complex",
    "innovative", "reliable", "scalable", "robust", "accurate",
    "fast", "intelligent", "automated", "interactive", "powerful",
]

TIME_PHRASES = [
    "every day", "last week", "this semester", "recently",
    "in 2024", "during the project", "after the meeting",
    "before the deadline", "throughout the year", "next month",
]


def generate_sentence():
    """Generate one random sentence by combining vocabulary pools."""
    pattern = random.choice([1, 2, 3, 4])

    if pattern == 1:
        # Subject + verb + object + location
        return f"{random.choice(SUBJECTS)} {random.choice(VERBS)} {random.choice(OBJECTS)} {random.choice(LOCATIONS)}."

    elif pattern == 2:
        # Subject + verb + adjective + object
        return f"{random.choice(SUBJECTS)} {random.choice(VERBS)} {random.choice(ADJECTIVES)} {random.choice(OBJECTS)}."

    elif pattern == 3:
        # Subject + verb + object + time
        return f"{random.choice(SUBJECTS)} {random.choice(VERBS)} {random.choice(OBJECTS)} {random.choice(TIME_PHRASES)}."

    else:
        # Subject + verb + object
        return f"{random.choice(SUBJECTS)} {random.choice(VERBS)} {random.choice(OBJECTS)}."


def generate_document():
    """Generate a short document with 2-5 sentences."""
    num_sentences = random.randint(2, 5)
    sentences = [generate_sentence() for _ in range(num_sentences)]
    return " ".join(sentences)


def generate_files():
    """Generate NUM_FILES synthetic .txt files in DATA_DIR."""
    print(f"Generating {NUM_FILES} files in: {DATA_DIR}")
    print("This may take a minute...")

    for i in range(NUM_FILES):
        # Create filename like doc_00001.txt
        filename = f"doc_{i + 1:05d}.txt"
        filepath = os.path.join(DATA_DIR, filename)

        # Write the document
        content = generate_document()
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        # Print progress every 10,000 files
        if (i + 1) % 10000 == 0:
            print(f"  Created {i + 1:,} / {NUM_FILES:,} files...")

    print(f"Done! Generated {NUM_FILES:,} files.")

    # Show total size
    total_size = sum(
        os.path.getsize(os.path.join(DATA_DIR, f))
        for f in os.listdir(DATA_DIR)
        if f.endswith(".txt")
    )
    print(f"Total size: {total_size / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    generate_files()
