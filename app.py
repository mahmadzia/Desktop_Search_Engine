"""
app.py - Gradio GUI for the Desktop Search Engine.

Provides a modern, user-friendly interface with:
    - Query input textbox
    - Dropdowns for weighting mode and similarity measure
    - Slider for top-k results
    - Checkboxes for stopwords, stemming, and lemmatization
    - Results displayed in a formatted table
    - Buttons to build/load the index

Usage:
    python app.py
"""

import os
import time
import gradio as gr

from config import DATA_DIR, INDEX_DIR, TOP_K
from indexer import build_index, save_index, load_index
from query_engine import search


# ──────────────── GLOBAL STATE ────────────────────────────────
# Store the loaded index in memory so we don't reload on every query
engine_state = {
    "inverted_index": None,
    "doc_id_map": None,
    "total_docs": 0,
    "status": "No index loaded. Click 'Build Index' or 'Load Index' to start.",
    # Track which preprocessing settings were used to build the current index
    "preprocessing": {
        "stopwords": True,
        "stemming": True,
        "lemmatization": False,
    },
}


# ──────────────── INDEX MANAGEMENT FUNCTIONS ──────────────────

def generate_data_action():
    """Generate 50,000+ synthetic .txt files."""
    try:
        from generate_data import generate_files
        generate_files()
        file_count = len([f for f in os.listdir(DATA_DIR) if f.endswith(".txt")])
        return f"✅ Data generated! {file_count:,} .txt files in: {DATA_DIR}"
    except Exception as e:
        return f"❌ Error generating data: {e}"


def build_index_action(use_stopwords, use_stemming, use_lemmatization):
    """Build the inverted index with the selected preprocessing options."""
    try:
        start = time.time()
        index, doc_map, n_docs = build_index(
            use_stopwords=use_stopwords,
            use_stemming=use_stemming,
            use_lemmatization=use_lemmatization,
        )

        if n_docs == 0:
            return "❌ No files found! Generate data first."

        # Save to disk (include preprocessing settings)
        save_index(index, doc_map, n_docs,
                   use_stopwords=use_stopwords,
                   use_stemming=use_stemming,
                   use_lemmatization=use_lemmatization)

        # Store in memory
        engine_state["inverted_index"] = index
        engine_state["doc_id_map"] = doc_map
        engine_state["total_docs"] = n_docs
        engine_state["preprocessing"] = {
            "stopwords": use_stopwords,
            "stemming": use_stemming,
            "lemmatization": use_lemmatization,
        }

        elapsed = time.time() - start
        preproc_info = []
        if use_stopwords: preproc_info.append("Stopwords ✅")
        else: preproc_info.append("Stopwords ❌")
        if use_stemming: preproc_info.append("Stemming ✅")
        else: preproc_info.append("Stemming ❌")
        if use_lemmatization: preproc_info.append("Lemmatization ✅")
        else: preproc_info.append("Lemmatization ❌")

        msg = (
            f"✅ Index built and saved!\n"
            f"📊 {n_docs:,} documents | {len(index):,} unique terms | {elapsed:.1f}s\n"
            f"🔧 Preprocessing: {' | '.join(preproc_info)}"
        )
        engine_state["status"] = msg
        return msg
    except Exception as e:
        return f"❌ Error building index: {e}"


def load_index_action():
    """Load a previously saved index from disk."""
    try:
        start = time.time()
        result = load_index()

        if result[0] is None:
            return "❌ No saved index found. Build the index first."

        index, doc_map, n_docs, preprocessing = result

        engine_state["inverted_index"] = index
        engine_state["doc_id_map"] = doc_map
        engine_state["total_docs"] = n_docs
        engine_state["preprocessing"] = preprocessing

        elapsed = time.time() - start
        preproc_info = []
        if preprocessing["stopwords"]: preproc_info.append("Stopwords ✅")
        else: preproc_info.append("Stopwords ❌")
        if preprocessing["stemming"]: preproc_info.append("Stemming ✅")
        else: preproc_info.append("Stemming ❌")
        if preprocessing["lemmatization"]: preproc_info.append("Lemmatization ✅")
        else: preproc_info.append("Lemmatization ❌")

        msg = (
            f"✅ Index loaded from disk!\n"
            f"📊 {n_docs:,} documents | {len(index):,} unique terms | {elapsed:.1f}s\n"
            f"🔧 Preprocessing: {' | '.join(preproc_info)}"
        )
        engine_state["status"] = msg
        return msg
    except Exception as e:
        return f"❌ Error loading index: {e}"


# ──────────────── SEARCH FUNCTION ─────────────────────────────

def search_action(query, weight_mode, sim_mode, top_k):
    """Process a search query and return formatted results."""
    # Check if index is loaded
    if engine_state["inverted_index"] is None:
        return "⚠️ No index loaded! Please build or load the index first.", ""

    if not query.strip():
        return "⚠️ Please enter a search query.", ""

    # Map display names to internal values
    weight_map = {
        "Boolean / Binary": "boolean",
        "Count / Frequency": "count",
        "TF-IDF": "tfidf",
    }
    sim_map = {
        "Dot Product": "dot_product",
        "Cosine Similarity": "cosine",
    }

    w_mode = weight_map.get(weight_mode, "tfidf")
    s_mode = sim_map.get(sim_mode, "cosine")

    # Use the SAME preprocessing settings that were used to build the index
    preproc = engine_state["preprocessing"]

    # Run the search
    start = time.time()
    results = search(
        query_text=query,
        inverted_index=engine_state["inverted_index"],
        doc_id_map=engine_state["doc_id_map"],
        total_docs=engine_state["total_docs"],
        weight_mode=w_mode,
        sim_mode=s_mode,
        top_k=int(top_k),
        use_stopwords=preproc["stopwords"],
        use_stemming=preproc["stemming"],
        use_lemmatization=preproc["lemmatization"],
    )
    elapsed = time.time() - start

    if not results:
        return f"🔍 No results found for: \"{query}\" ({elapsed:.3f}s)", ""

    # Format results as a readable table
    header = f"🔍 Found {len(results)} results for: \"{query}\" ({elapsed:.3f}s)\n"
    header += f"⚙️ Weighting: {weight_mode} | Similarity: {sim_mode}\n"
    header += "─" * 80 + "\n"

    rows = []
    for r in results:
        rows.append(
            f"  #{r['rank']:>2}  │  Score: {r['score']:.6f}  │  {r['filename']}  │  {r['filepath']}"
        )

    table = header + "\n".join(rows)

    # Also return a preview of the top result's content
    preview = ""
    if results:
        top_path = results[0]["filepath"]
        try:
            with open(top_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()[:500]
            preview = f"📄 Top result preview ({results[0]['filename']}):\n{content}"
        except:
            preview = ""

    return table, preview


# ──────────────── BUILD THE GUI ───────────────────────────────

def create_app():
    """Create and return the Gradio interface."""

    with gr.Blocks(
        title="🔍 Desktop Search Engine",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
        ),
    ) as app:

        # ── Header ──
        gr.Markdown(
            """
            # 🔍 Desktop Search Engine
            ### Inverted Index with Boolean, Count & TF-IDF Weighting
            Search through **50,000+ documents** using different vector models and similarity measures.

            **Query Syntax:**
            - `algorithm` → Standard keyword search
            - `"Punjab University"` → Phrase query (exact match)
            - `Pakistan cricket ^5` → Proximity query (within 5 words)
            """
        )

        # ── Index Management ──
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ Index Management")

                # Preprocessing toggles
                gr.Markdown("**Preprocessing Options** (select before building index):")
                with gr.Row():
                    chk_stopwords = gr.Checkbox(
                        label="🛑 Remove Stopwords",
                        value=True,
                        info="Remove common words (the, is, at, ...)",
                    )
                    chk_stemming = gr.Checkbox(
                        label="🌱 Apply Stemming",
                        value=True,
                        info="Porter Stemmer (running → run)",
                    )
                    chk_lemmatization = gr.Checkbox(
                        label="📖 Apply Lemmatization",
                        value=False,
                        info="WordNet Lemmatizer (better → good)",
                    )

                with gr.Row():
                    btn_generate = gr.Button("📁 Generate Data", variant="secondary")
                    btn_build = gr.Button("🔨 Build Index", variant="primary")
                    btn_load = gr.Button("📂 Load Index", variant="secondary")
                status_box = gr.Textbox(
                    label="Status",
                    value=engine_state["status"],
                    interactive=False,
                    lines=3,
                )

        gr.Markdown("---")

        # ── Search Controls ──
        with gr.Row():
            with gr.Column(scale=3):
                query_input = gr.Textbox(
                    label="🔎 Search Query",
                    placeholder='Enter your query... (e.g., "neural networks" or algorithm ^3)',
                    lines=1,
                )
            with gr.Column(scale=1):
                btn_search = gr.Button("🔍 Search", variant="primary", size="lg")

        with gr.Row():
            weight_dropdown = gr.Dropdown(
                choices=["Boolean / Binary", "Count / Frequency", "TF-IDF"],
                value="TF-IDF",
                label="📊 Weighting Mode",
            )
            sim_dropdown = gr.Dropdown(
                choices=["Dot Product", "Cosine Similarity"],
                value="Cosine Similarity",
                label="📐 Similarity Measure",
            )
            topk_slider = gr.Slider(
                minimum=1,
                maximum=50,
                value=TOP_K,
                step=1,
                label="📋 Top-K Results",
            )

        # ── Results ──
        gr.Markdown("### 📋 Search Results")
        results_output = gr.Textbox(
            label="Results",
            lines=15,
            interactive=False,
        )
        preview_output = gr.Textbox(
            label="📄 Top Result Preview",
            lines=5,
            interactive=False,
        )

        # ── Wire up buttons ──
        btn_generate.click(
            fn=generate_data_action,
            inputs=[],
            outputs=[status_box],
        )
        # Build index uses the 3 preprocessing checkboxes
        btn_build.click(
            fn=build_index_action,
            inputs=[chk_stopwords, chk_stemming, chk_lemmatization],
            outputs=[status_box],
        )
        btn_load.click(
            fn=load_index_action,
            inputs=[],
            outputs=[status_box],
        )
        btn_search.click(
            fn=search_action,
            inputs=[query_input, weight_dropdown, sim_dropdown, topk_slider],
            outputs=[results_output, preview_output],
        )
        # Also allow pressing Enter to search
        query_input.submit(
            fn=search_action,
            inputs=[query_input, weight_dropdown, sim_dropdown, topk_slider],
            outputs=[results_output, preview_output],
        )

    return app


# ──────────────── LAUNCH ──────────────────────────────────────

if __name__ == "__main__":
    app = create_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7870,
        share=False,
        inbrowser=True,
    )
