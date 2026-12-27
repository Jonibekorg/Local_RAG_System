# Local RAG over `.docx` files

Ask questions about your Word documents — **100% local on a GPU**, or **deployable without a GPU** using a hosted Qwen API.

`BAAI/bge-m3` embeddings → FAISS (cosine) → optional `bge-reranker-v2-m3` → Qwen → Gradio UI.

| LLM backend | Where Qwen runs | Needs | Privacy |
|---|---|---|---|
| `local` (default) | `Qwen2.5-7B-Instruct`, 4-bit NF4, on your GPU | NVIDIA GPU or Colab T4 | nothing leaves the machine |
| `api` | hosted Qwen via any OpenAI-compatible API (OpenRouter, DashScope, …) | an API key, CPU only | retrieved passages are sent to the API provider |

Answers come only from the retrieved passages, with `[n]` citations; if the answer isn't in the documents, it says so.
Works with English, Russian and Uzbek questions.

## Online demo

**[Try it: ask-word-document.vercel.app](https://ask-word-document.vercel.app)**

`api/` and `public/` are a small web version for Vercel: upload a `.docx`, ask in English, Russian or Uzbek, and see the
cited passages highlighted in the document. It runs the same `src/rag` pipeline with lighter parts, so it fits a free server:

| Part | Full project | Online demo |
|---|---|---|
| Embeddings | `bge-m3` (GPU or CPU) | `multilingual-e5-base`, int8 ONNX, on the server's CPU |
| Answers | Qwen2.5-7B on your GPU, or any API | Qwen3.8 27B through Groq's API |
| Reranker | optional | not included |
| Index | saved on disk | kept in the visitor's browser, nothing stored on the server |

Deploy your own: import the repository in Vercel and add the environment variable `LLM_API_KEY` (a free
[Groq key](https://console.groq.com/keys)). `python scripts/build_web_demo.py https://your-app.vercel.app` rebuilds the
saved sample document, index and answers.

## Project structure

```
Local_RAG_System/
├── README.md
├── requirements.txt         # GPU / Colab install (local backend)
├── requirements-api.txt     # no-GPU install (api backend, deployment)
├── .env.example             # API settings template — copy to .env
├── .gitignore
├── src/
│   ├── main.py              # command-line entry point (index, ask, evaluate, launch the UI)
│   └── rag/                 # the pipeline, shared by the CLI and the notebook
│       ├── config.py        # all settings (CONFIG)
│       ├── loader.py        # .docx → text blocks (paragraphs, tables, text boxes, notes, headers)
│       ├── chunker.py       # token-budgeted chunks with heading context
│       ├── store.py         # FAISS vector store + save/load
│       ├── models.py        # local LLM / embedder / reranker wrappers (the only torch code)
│       ├── api_llm.py       # hosted LLM backend (OpenAI-compatible API), same interface as LocalLLM
│       ├── pipeline.py      # the RAG object: ingest → retrieve → prompt → answer
│       ├── evaluate.py      # self-test + results/evaluation.png
│       └── ui.py            # Gradio UI
├── api/                     # web API for the online demo (Vercel function)
├── public/                  # web page for the online demo
├── scripts/build_web_demo.py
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

## Option C — No GPU / deployment (API backend)

The embedder (and optional reranker) run on CPU; only answer generation goes to a hosted Qwen.
Only the Qwen **tokenizer** is downloaded (a few MB), so chunking — and indexes built with the local backend — stay identical.

```bash
pip install -r requirements-api.txt
cp .env.example .env            # then put your key in LLM_API_KEY (free key: https://openrouter.ai/keys)
python src/main.py --backend api --docs docs/
```

Settings (environment variables, or `.env`): `LLM_BACKEND`, `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_API_MODEL`, `RAG_AUTH`.
Any OpenAI-compatible provider works — change `LLM_BASE_URL` and `LLM_API_MODEL`.

- **Hugging Face Spaces (Gradio, free CPU):** use `requirements-api.txt` as the Space's `requirements.txt` and set
  `LLM_BACKEND=api`, `LLM_API_KEY` and `RAG_AUTH` in the Space's **Secrets** — never commit the key.
- **Free tiers are rate-limited.** Questions below `MIN_SCORE` never call the API, but `--evaluate` and evaluation
  tools (e.g. EvalForge) send many requests — keep test sets small and cache answers.
- **Privacy:** with `api`, the passages retrieved for each question are sent to the provider, and free tiers may log prompts.
  Use the `local` backend for confidential documents.

## Notes

- First run of the local backend downloads ~17 GB of models from Hugging Face (the API backend only ~2 GB: embedder + tokenizer).
- Your documents and the saved index (`docs/`, `index_store/`) are git-ignored so private data is not pushed.
- Changing the embedder or chunk size requires re-indexing.
- Re-running on `docs/` keeps the index in sync: edited files replace their old version, deleted files are removed.
- `--demo` runs on a temporary in-memory index; it never touches `docs/` or your saved index.

## Tests

The tests use fake models, so they run on any machine without a GPU or torch:

```bash
pip install numpy faiss-cpu==1.12.0 python-docx==1.2.0 openai   # + gradio / matplotlib to run the UI and chart tests
cd tests && python -m unittest
```
