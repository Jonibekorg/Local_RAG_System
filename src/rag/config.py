"""Settings shared by the CLI (src/main.py) and the Colab notebook. Edit values here, or override
them at runtime (e.g. CONFIG["TOP_K"] = 8) before building the RAG object."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root

CONFIG = {
    # ── Models (all downloaded from Hugging Face, run locally) ──
    "EMBED_MODEL":    "BAAI/bge-m3",
    "EMBED_FALLBACK": "intfloat/multilingual-e5-base",
    "RERANK_MODEL":   "BAAI/bge-reranker-v2-m3",
    "LLM_MODEL":      "Qwen/Qwen2.5-7B-Instruct",
    "LLM_FALLBACK":   "Qwen/Qwen2.5-3B-Instruct",
    "MIN_FREE_VRAM_FOR_MAIN_LLM_GB": 7.0,   # below this, skip straight to the fallback LLM

    # ── Chunking (measured in LLM tokens) ──
    "CHUNK_TOKENS":  500,
    "CHUNK_OVERLAP": 80,

    # ── Retrieval ──
    "TOP_K":             5,
    "USE_RERANKER":      False,   # default state of the UI checkbox
    "RERANK_CANDIDATES": 20,      # cosine candidates passed to the reranker
    "MIN_SCORE":         0.20,    # best cosine below this → "not found" without calling the LLM

    # ── Generation (temperature 0 ⇒ greedy, do_sample=False) ──
    "MAX_NEW_TOKENS":     512,
    "REPETITION_PENALTY": 1.1,
    "CONTEXT_WINDOW_CAP": 8192,   # prompt + answer never exceed min(this, model max)

    # ── Storage ──
    "INDEX_DIR":             os.path.join(ROOT, "index_store"),   # saved FAISS index (git-ignored)
    "DOCS_DIR":              os.path.join(ROOT, "docs"),          # your .docx files (git-ignored)
    "AUTO_LOAD_SAVED_INDEX": True,
}

NOT_FOUND = "I couldn't find this in the documents."
