"""Local RAG over .docx files: bge-m3 → FAISS → optional reranker → Qwen2.5 (4-bit) → Gradio.

Modules: config (settings), loader (.docx → blocks), chunker, store (FAISS), models (torch-only
wrappers), pipeline (the RAG object), evaluate (self-test), ui (Gradio). Only `models` imports torch.
"""
from .config import CONFIG, NOT_FOUND, ROOT
from .pipeline import RAG

__all__ = ["CONFIG", "NOT_FOUND", "ROOT", "RAG"]
