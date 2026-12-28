"""Measure answer accuracy on the labelled questions. From the project root:

    python eval/run_accuracy.py --backend api               # reranker off
    python eval/run_accuracy.py --backend api --reranker    # reranker on

Builds a fresh in-memory index of eval/corpus (your saved index is not touched) and writes
results/accuracy_reranker_<on|off>.json. LLM replies are cached in eval/cache.
"""
import argparse, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except ImportError:
    pass

from rag.accuracy import CachedLLM, load_questions, run_accuracy, summarize
from rag.config import CONFIG
from rag.loader import collect_docs
from rag.pipeline import RAG


def mark(value):
    return "-" if value is None else "ok" if value else "FAIL"


def main():
    ap = argparse.ArgumentParser(description="Measure RAG accuracy on labelled questions")
    ap.add_argument("--backend", choices=["local", "api"], default=CONFIG["LLM_BACKEND"])
    ap.add_argument("--reranker", action="store_true")
    ap.add_argument("--pause", type=float, default=7, help="seconds before each API call (free tiers limit calls per minute)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")          # Windows consoles cannot print Uzbek/Russian otherwise
    CONFIG["LLM_BACKEND"] = args.backend

    questions = load_questions(os.path.join(ROOT, "eval", "questions.jsonl"))
    rag = RAG.load(CONFIG, index_dir=None)                # None: never read or write the user's saved index
    pause = (lambda: time.sleep(args.pause)) if args.backend == "api" else None
    rag.llm = CachedLLM(rag.llm, os.path.join(ROOT, "eval", "cache"), pause)
    print(rag.ingest_files(collect_docs(os.path.join(ROOT, "eval", "corpus")), save=False))

    rows = run_accuracy(rag, questions, args.reranker)
    summary = summarize(rows)
    for r in rows:
        print(f"\n{r['id']} ({r['type']})  retrieval {mark(r['retrieval'])} · answer {mark(r['answer'])} "
              f"· citation {mark(r['citation'])}\n  Q: {r['question']}\n  expected: {r['reference']}\n  got: {r['got']}")
    print()
    for name, (ok, n) in summary.items():
        print(f"{name:<34} {ok}/{n}")

    out = os.path.join(ROOT, "results", f"accuracy_reranker_{'on' if args.reranker else 'off'}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"llm": rag.llm.name, "embedder": rag.embedder.name, "reranker": args.reranker,
                   "top_k": CONFIG["TOP_K"], "chunk_tokens": CONFIG["CHUNK_TOKENS"], "chunks": rag.store.size,
                   "summary": summary, "questions": rows}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
