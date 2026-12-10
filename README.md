# Local RAG over `.docx` files

Ask questions about your Word documents — **100% local, no hosted APIs**.

`BAAI/bge-m3` embeddings → FAISS (cosine) → optional `bge-reranker-v2-m3` → `Qwen2.5-7B-Instruct` (4-bit NF4) → Gradio UI.
Answers come only from the retrieved passages, with `[n]` citations; if the answer isn't in the documents, it says so.
Works with English, Russian and Uzbek questions.

## Project structure

```
Local_RAG_System/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── main.py              # command-line entry point (index, ask, evaluate, launch the UI)
│   └── rag/                 # the pipeline, shared by the CLI and the notebook
│       ├── config.py        # all settings (CONFIG)
│       ├── loader.py        # .docx → text blocks (paragraphs, tables, text boxes, notes, headers)
│       ├── chunker.py       # token-budgeted chunks with heading context
│       ├── store.py         # FAISS vector store + save/load
│       ├── models.py        # LLM / embedder / reranker wrappers (the only torch code)
│       ├── pipeline.py      # the RAG object: ingest → retrieve → prompt → answer
│       ├── evaluate.py      # self-test + results/evaluation.png
│       └── ui.py            # Gradio UI
├── tests/                   # CPU-only tests with fake models (no GPU needed)
├── notebooks/
│   └── experiments.ipynb    # Google Colab driver (free T4 GPU): clones this repo, uses src/rag
└── results/
    └── evaluation.png       # produced by `--evaluate`
```

## Option A — Google Colab (no local GPU needed)

1. Open `notebooks/experiments.ipynb` in Colab (it clones this repository, so the code is always the same as `src/`).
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

Useful flags: `--reranker`, `--share` (public link), `--auth user:password` (UI login, or set `RAG_AUTH`), `--no-ui`.
`--share` makes your documents reachable by anyone with the link — always combine it with `--auth`.
Settings (chunk size, top-k, models, `MIN_SCORE`, …) are in the `CONFIG` dict in `src/rag/config.py`.

## Notes

- First run downloads ~17 GB of models from Hugging Face.
- Your documents and the saved index (`docs/`, `index_store/`) are git-ignored so private data is not pushed.
- Changing the embedder or chunk size requires re-indexing.
- Re-running on `docs/` keeps the index in sync: edited files replace their old version, deleted files are removed.
- `--demo` runs on a temporary in-memory index; it never touches `docs/` or your saved index.

## Tests

The tests use fake models, so they run on any machine without a GPU or torch:

```bash
pip install numpy faiss-cpu==1.12.0 python-docx==1.2.0   # + gradio / matplotlib to run the UI and chart tests
cd tests && python -m unittest
```
