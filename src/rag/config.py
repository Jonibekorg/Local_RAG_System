"""Settings shared by the CLI (src/main.py) and the Colab notebook. Edit values here, or override
them at runtime (e.g. CONFIG["TOP_K"] = 8) before building the RAG object."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root

CONFIG = {
    # ── Models (downloaded from Hugging Face; the LLM can also run through an API, see below) ──
    "EMBED_MODEL":    "BAAI/bge-m3",
    "EMBED_FALLBACK": "intfloat/multilingual-e5-base",
    "RERANK_MODEL":   "BAAI/bge-reranker-v2-m3",
    "LLM_MODEL":      "Qwen/Qwen2.5-7B-Instruct",
    "LLM_FALLBACK":   "Qwen/Qwen2.5-3B-Instruct",
    "MIN_FREE_VRAM_FOR_MAIN_LLM_GB": 7.0,   # below this, skip straight to the fallback LLM

    # ── LLM backend ──
    # "local": Qwen weights on your GPU (Colab / NVIDIA, 4-bit).
    # "api":   hosted Qwen via any OpenAI-compatible API — for deploying on a server without a GPU.
    #          Only the Qwen *tokenizer* of LLM_MODEL is downloaded (a few MB), so chunking and saved
    #          indexes stay identical. The key is read from the LLM_API_KEY environment variable only.
    "LLM_BACKEND":   os.getenv("LLM_BACKEND", "local"),
    "LLM_BASE_URL":  os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
    "LLM_API_MODEL": os.getenv("LLM_API_MODEL", "qwen/qwen3-next-80b-a3b-instruct:free"),
    "API_TIMEOUT_S":   60,
    "API_MAX_RETRIES": 3,         # retries on rate limits (429) / server errors, with backoff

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
