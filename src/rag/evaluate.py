"""Self-test: retrieval checks, a refusal check and a determinism check, optionally saved as a chart."""
import os
import numpy as np

from .config import ROOT, NOT_FOUND
from .loader import EXTRA_LABELS

OFF_TOPIC_Q = "What is the recommended tyre pressure for a Boeing 747?"


def _short(t, n=160):
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n] + "…"


def auto_tests(rag):
    """Demo: fixed questions with known answers. Your docs: 'what do the documents say about <section>'
    for two sections spread over the index, plus one off-topic question that must be refused."""
    if rag.using_demo:
        return [
            {"q": "How many days per week can employees work remotely?", "expect_text": "two days"},
            {"q": "Сколько дней ежегодного отпуска положено сотруднику?", "expect_text": "28"},
            {"q": OFF_TOPIC_Q, "expect_not_found": True},
        ]
    chunks = rag.store.chunks
    tests, seen = [], set()
    for i in np.linspace(0, len(chunks) - 1, num=min(len(chunks), 8), dtype=int):
        c = chunks[int(i)]
        key = (c["file"], c["heading"])
        if key in seen or c["heading"].split(" > ")[-1] in EXTRA_LABELS:
            continue                       # footnote/header pseudo-sections make meaningless questions
        seen.add(key)
        topic = c["heading"].split(" > ")[-1] if c["heading"] else " ".join(c["text"].split()[:12])
        # a section can span several chunks: any chunk of it counts
        tests.append({"q": f'What do the documents say about "{topic}"?', "expect_key": key})
        if len(tests) == 2:
            break
    tests.append({"q": OFF_TOPIC_Q, "expect_not_found": True})
    return tests


def run_evaluation(rag, out_png="default", questions=None, verbose=False):
    """questions: optional list of your own questions (printed, not graded) instead of the auto tests.
    out_png: chart path ("default" → results/evaluation.png, None → no chart). Returns the results."""
    tests = [{"q": q} for q in questions] if questions else auto_tests(rag)
    labels, passed, top_scores, citation_ok = [], [], [], []
    for n, t in enumerate(tests, 1):
        res = rag.answer(t["q"])
        if res["answer"] != NOT_FOUND and res["sources"] and not t.get("expect_not_found"):
            # an answer must cite at least one shown passage and nothing that was not shown
            citation_ok.append(any(s["cited"] for s in res["sources"]) and not res.get("invalid_citations"))
        if "expect_text" in t:
            ok = any(t["expect_text"].lower() in s["text"].lower() for s in res["sources"]); kind = "retrieval"
        elif "expect_key" in t:
            ok = any((s["file"], s["heading"]) == t["expect_key"] for s in res["sources"]); kind = "retrieval"
        elif t.get("expect_not_found"):
            ok = res["answer"] == NOT_FOUND; kind = "refusal"
        else:
            ok, kind = None, "question"
        top = max((s["score"] for s in res["sources"]), default=0.0)
        print(f"{'=' * 100}\nQ: {t['q']}\nA: {res['answer']}\n   ({res['meta']})")
        if verbose:
            for s in res["sources"]:
                rr = f" rerank={s['rerank']:.3f}" if s["rerank"] is not None else ""
                print(f"   [{s['rank']}] {s['file']} · {s['heading'] or '—'} · cos={s['score']:.3f}{rr}"
                      f"{' · cited' if s['cited'] else ''}\n       {_short(s['text'])}")
        if ok is not None:
            print(f"   {kind}: {'PASS' if ok else 'FAIL'} · top cosine {top:.3f}")
            labels.append(f"Q{n} {kind}"); passed.append(ok); top_scores.append(top)

    if citation_ok:
        labels.append("citations"); passed.append(all(citation_ok))
        print(f"{'=' * 100}\nCitations: {'PASS' if all(citation_ok) else 'FAIL'} "
              f"({sum(citation_ok)}/{len(citation_ok)} answers cite only passages that were shown)")

    q = tests[0]["q"]                                  # the same question twice must give the same answer
    deterministic = rag.answer(q)["answer"] == rag.answer(q)["answer"]
    labels.append("determinism"); passed.append(deterministic)
    print(f"{'=' * 100}\nDeterminism: {'PASS' if deterministic else 'FAIL'}")

    results = {"labels": labels, "passed": passed, "top_scores": top_scores}
    if out_png:
        out_png = os.path.join(ROOT, "results", "evaluation.png") if out_png == "default" else out_png
        _plot(rag, results, out_png)
    return results


def _plot(rag, results, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels, passed, scores = results["labels"], results["passed"], results["top_scores"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].bar(labels, [1 if p else 0 for p in passed], color=["#2e7d32" if p else "#c62828" for p in passed])
    ax[0].set_ylim(0, 1.2); ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(["FAIL", "PASS"])
    ax[0].set_title("Self-test results"); ax[0].tick_params(axis="x", rotation=30)
    ax[1].bar(labels[:len(scores)], scores, color="#1565c0")
    ax[1].axhline(rag.cfg["MIN_SCORE"], color="gray", ls="--", label=f"MIN_SCORE={rag.cfg['MIN_SCORE']}")
    ax[1].set_title("Top cosine score per question"); ax[1].legend(); ax[1].tick_params(axis="x", rotation=30)
    fig.suptitle(f"{rag.llm.name.split('/')[-1]} · {rag.embedder.name.split('/')[-1]} · "
                 f"{'demo doc' if rag.using_demo else 'your docs'}")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}")
