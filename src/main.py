"""
Local RAG over .docx files — command-line entry point.

BAAI/bge-m3 embeddings -> FAISS (cosine) -> optional bge-reranker-v2-m3 -> Qwen -> Gradio UI.
Two LLM backends:
  local (default): Qwen2.5-7B-Instruct (4-bit NF4) on your GPU — 100% local, no hosted APIs.
  api:             hosted Qwen through an OpenAI-compatible API — no GPU needed (for deployment).

Usage (from the project root):
    python src/main.py --docs docs/                 # index docs, then launch the UI
    python src/main.py --docs docs/ --evaluate      # index docs, run self-test, save results/evaluation.png
    python src/main.py --ask "Your question?"       # one-off question using the saved index
    python src/main.py --demo --evaluate            # built-in demo document (no files needed)
    python src/main.py --backend api --docs docs/   # no GPU: LLM via API (needs LLM_API_KEY, see .env.example)

The local backend needs an NVIDIA GPU (>= 8 GB VRAM). No GPU? Use --backend api, or the Colab notebook.
The pipeline lives in the `rag` package next to this file; settings are in rag/config.py.
"""
import os, sys, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:                                       # optional: read LLM_API_KEY etc. from a .env file
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
except ImportError:
    pass

from rag.config import CONFIG
from rag.loader import collect_docs


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Local RAG over .docx files")
    ap.add_argument("--docs", help="folder (or single .docx) to index; default: ./docs if it has .docx files")
    ap.add_argument("--demo", action="store_true",
                    help="use only a small built-in demo document (in memory; your saved index is not touched)")
    ap.add_argument("--evaluate", action="store_true", help="run the self-test and save results/evaluation.png")
    ap.add_argument("--ask", help="ask one question and exit")
    ap.add_argument("--no-ui", action="store_true", help="do not launch the Gradio UI")
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    ap.add_argument("--reranker", action="store_true", help="enable the cross-encoder reranker")
    ap.add_argument("--backend", choices=["local", "api"], default=None,
                    help="LLM backend: local GPU or hosted API (default: $LLM_BACKEND, else local)")
    ap.add_argument("--auth", default=os.environ.get("RAG_AUTH"),
                    help="UI login as user:password (default: $RAG_AUTH); recommended with --share")
    args = ap.parse_args(argv)
    if args.docs and not os.path.exists(args.docs):
        ap.error(f"--docs: {args.docs} does not exist")
    if args.docs and not args.docs.lower().endswith(".docx") and not os.path.isdir(args.docs):
        ap.error(f"--docs: {args.docs} is neither a folder nor a .docx file")
    try:
        from rag.ui import parse_auth
        args.auth = parse_auth(args.auth)
    except ValueError as e:
        ap.error(f"--auth: {e}")
    return args


def main(argv=None):
    args = parse_args(argv)
    CONFIG["USE_RERANKER"] = args.reranker or CONFIG["USE_RERANKER"]
    if args.backend:
        CONFIG["LLM_BACKEND"] = args.backend

    from rag.pipeline import RAG
    rag = RAG.load(CONFIG)

    paths, folder = [], None
    if args.demo:
        pass                                   # demo only: do not touch docs/ or the saved index
    elif args.docs and args.docs.lower().endswith(".docx"):
        paths = [args.docs]
    elif args.docs:
        folder = args.docs
    elif os.path.isdir(CONFIG["DOCS_DIR"]):
        folder = CONFIG["DOCS_DIR"]
    if folder:
        paths = collect_docs(folder)           # files deleted from the folder are pruned from the index
    print(rag.build_index(paths, demo=args.evaluate, force_demo=args.demo, prune_dir=folder))

    if args.evaluate:
        from rag.evaluate import run_evaluation
        run_evaluation(rag)
    if args.ask:
        res = rag.answer(args.ask)
        print(res["answer"], "\n", res["meta"])
    if not (args.no_ui or args.evaluate or args.ask):
        from rag.ui import launch_ui
        launch_ui(rag, share=args.share, auth=args.auth)


if __name__ == "__main__":
    main()
