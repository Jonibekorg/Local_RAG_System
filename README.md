# Local RAG over `.docx` files

Ask questions about your Word documents — **100% local, no hosted APIs**.

`BAAI/bge-m3` embeddings → FAISS (cosine) → optional `bge-reranker-v2-m3` → `Qwen2.5-7B-Instruct` (4-bit NF4) → Gradio UI.
Answers come only from the retrieved passages, with `[n]` citations; if the answer isn't in the documents, it says so.
Works with English, Russian and Uzbek questions.

## Project structure

```
local_rag_docx/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── main.py              # full pipeline + CLI + Gradio UI
├── notebooks/
│   └── experiments.ipynb    # Google Colab version (free T4 GPU) with tuning guide
└── results/
    └── evaluation.png       # produced by `--evaluate`
```

## Option A — Google Colab (no local GPU needed)

1. Open `notebooks/experiments.ipynb` in Colab.
2. Runtime → Change runtime type → **T4 GPU**.
3. Runtime → Run all, upload your `.docx` files when asked, open the `gradio.live` link.

The notebook's first markdown cell explains how to tune chunk size, top-k, reranker, models and `MIN_SCORE`.

## Option B — Run locally (NVIDIA GPU, ~8 GB VRAM or more)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/macOS: source .venv/bin/activate)
# install torch with CUDA first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt

mkdir docs                      # put your .docx files here (git-ignored)
python src/main.py --docs docs/             # index + launch the UI
python src/main.py --ask "How many vacation days do employees get?"
python src/main.py --demo --evaluate        # self-test on a built-in demo doc -> results/evaluation.png
```

Useful flags: `--reranker`, `--share` (public link), `--no-ui`.
Settings (chunk size, top-k, models, `MIN_SCORE`, …) are in the `CONFIG` dict at the top of `src/main.py`.

## Notes

- First run downloads ~17 GB of models from Hugging Face.
- Your documents and the saved index (`docs/`, `index_store/`) are git-ignored so private data is not pushed.
- Changing the embedder or chunk size requires re-indexing.
