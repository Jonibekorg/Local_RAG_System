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

## Measured accuracy

**36 of 39 test questions answered correctly**, with all 8 unanswerable questions refused.

The questions (13 English, 13 Russian, 13 Uzbek) are asked over five fictional English company policies in
`eval/corpus`, so the model cannot know the answers in advance. Many are deliberate traps: outdated and current rules,
similar numbers, calculations, and plausible questions the documents do not answer.

Setup: `bge-m3`, top 5 of 26 chunks, no reranker, `qwen/qwen3.8-27b` through Groq's API.

| Check | Result |
|---|---|
| Correct, all questions | 36/39 |
| Correct answer, answerable questions | 28/31 |
| Correct refusal, unanswerable questions | 8/8 |
| Evidence retrieved | 31/31 |
| Evidence cited, when an answer was given | 28/28 |

| By language | Correct | | By question type | Correct |
|---|---|---|---|---|
| English | 12/13 | | Calculation | **4/7** |
| Russian | 13/13 | | Outdated vs current rule | 6/6 |
| Uzbek | 11/13 | | Similar numbers or rules | 7/7 |
| | | | Several passages combined | 7/7 |
| | | | Single fact or table row | 4/4 |
| | | | Unanswerable | 8/8 |

### What the measurement changed

| Version | Script score | After reading the answers |
|---|---|---|
| Baseline | 35/39 | 34/39 |
| Section titles kept in merged chunks | 36/39 | 35/39 |
| Prompt rule for calculations | 36/39 | 36/39 |

- **Lost dates.** When short sections were merged into one chunk, their titles were dropped. "Updates effective 1 March 2026"
  existed only as a title, so the model never saw the date, although retrieval scored 31/31. Titles now stay in the text.
- **Calculations.** The three remaining errors are all calculations: the right passage is retrieved, but the model says it
  cannot find the answer. Adding a prompt rule that allows calculations did not fix them. The cause is still open.

### Limitations

- The set is small, so a difference of one question is not proof of an improvement.
- The fixes were developed on these same questions. Expect a lower score on new questions and real documents.
- With 26 chunks, finding the right passage is easy; 31/31 says little about large collections.
- Grading is string matching and can misjudge an answer, so the saved answers were also read. An answer counts as correct
  if its main fact is right; two Uzbek answers give the right amount but a wrong start date in the explanation.
- The reranker, the local Qwen2.5-7B backend and the online demo (a different embedding model) were not measured.

Reproduce it (needs an API key; replies are cached in `eval/cache`):

```bash
python eval/run_accuracy.py --backend api      # writes results/accuracy_reranker_off.json
```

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
│       ├── accuracy.py      # grading for the measured accuracy
│       └── ui.py            # Gradio UI
├── api/                     # web API for the online demo (Vercel function)
├── public/                  # web page for the online demo
├── scripts/build_web_demo.py
├── eval/                    # labelled questions, fictional corpus, run_accuracy.py
├── tests/                   # CPU-only tests with fake models (no GPU needed)
├── notebooks/
│   └── experiments.ipynb    # Google Colab driver (free T4 GPU): clones this repo, uses src/rag
└── results/
    ├── accuracy_*.json      # every question, answer and grade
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
