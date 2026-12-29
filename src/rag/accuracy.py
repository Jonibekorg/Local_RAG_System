"""Measured accuracy on hand-labelled questions (eval/questions.jsonl).

evaluate.py is a quick self-test ("does the pipeline work?"); this module answers "how often is it right?".
Each question is graded on four separate things, so a wrong answer can be traced to its cause:
    retrieval  every evidence quote is inside the passages shown to the LLM
    answer     the answer contains the expected facts (for unanswerable questions: it refuses)
    citation   every evidence quote is inside a passage the answer cites
    refusal    "not found" is said for unanswerable questions, and only for them
Grading is plain string matching, not an LLM judge: repeatable and free, but it can misjudge unusual
wording, so read the saved answers as well as the totals.
"""
import hashlib, json, os, re

from .config import NOT_FOUND

TYPES = ("single", "table", "multi", "update", "similar", "calc", "unanswerable")
_APOSTROPHES = str.maketrans({c: "'" for c in "’‘ʻʼ`"})      # Uzbek o‘/oʻ/o' are written in many ways


def normalize(text):
    return " ".join(text.translate(_APOSTROPHES).lower().split())


def _plain_answer(text):
    """Remove formatting that would hide a correct fact: [3] citations, **bold**, 1,200 / 1 200, 105.00."""
    text = normalize(re.sub(r"\[\d+\]", " ", text).replace("*", ""))
    text = re.sub(r"(?<![\d.,])[1-9]\d{0,2}(?:[ ,]\d{3})+(?!\d)", lambda m: re.sub(r"[ ,]", "", m[0]), text)
    return re.sub(r"(?<![\d.,])(\d+)[.,]0+(?!\d)", r"\1", text)


def has_facts(q, text):
    """Every group in answer_has needs at least one of its spellings in the text."""
    text = _plain_answer(text)
    return all(any(_mentions(text, p) for p in group) for group in q["answer_has"])


def load_questions(path):
    questions, ids = [], set()
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            q = json.loads(line)
            where = f"{os.path.basename(path)} line {n}"
            missing = {"id", "lang", "type", "question", "reference", "answer_has", "evidence"} - set(q)
            if missing:
                raise ValueError(f"{where}: missing {', '.join(sorted(missing))}")
            if q["id"] in ids:
                raise ValueError(f"{where}: duplicate id {q['id']}")
            if q["type"] not in TYPES:
                raise ValueError(f"{where}: unknown type {q['type']!r}")
            if (q["type"] == "unanswerable") == bool(q["evidence"] or q["answer_has"]):
                raise ValueError(f"{where}: only answerable questions have evidence and answer_has")
            if q["type"] != "unanswerable" and not (q["evidence"] and q["answer_has"]):
                raise ValueError(f"{where}: an answerable question needs both evidence and answer_has")
            ids.add(q["id"])
            questions.append(q)
    return questions


def check_evidence(questions, chunks):
    """A mistyped quote would look like a retrieval failure, so every quote must exist in the index."""
    for q in questions:
        for ev in q["evidence"]:
            for option in _options(ev):
                if not any(_holds(c, option) for c in chunks):
                    raise ValueError(f"{q['id']}: quote not found in any chunk of {option['file']}: {option['quote']!r}")


def _options(ev):
    """An evidence item is one quote, or a list of quotes when the documents state the same fact twice."""
    return ev if isinstance(ev, list) else [ev]


def _holds(passage, ev):
    return any(passage["file"] == o["file"] and normalize(o["quote"]) in normalize(passage["text"])
               for o in _options(ev))


def _mentions(text, phrase):
    """Whole-number / word-start match: "4.5" is not found in "14.5" or "4.55", "10" not in "100"."""
    phrase = normalize(phrase)
    end = r"(?![.,]?\d)" if phrase[-1].isdigit() else ""
    return re.search(r"(?<!\w)(?<!\d[.,])" + re.escape(phrase) + end, text) is not None


def grade(q, res):
    """Grade one RAG.answer() result. None means the check does not apply."""
    refused = res["answer"] == NOT_FOUND
    if q["type"] == "unanswerable":
        return {"retrieval": None, "answer": refused, "citation": None, "refused": refused}
    cited = [s for s in res["sources"] if s["cited"]]
    return {
        "retrieval": all(any(_holds(s, ev) for s in res["sources"]) for ev in q["evidence"]),
        "answer": not refused and has_facts(q, res["answer"]),
        "citation": None if refused else (not res.get("invalid_citations")
                                          and all(any(_holds(s, ev) for s in cited) for ev in q["evidence"])),
        "refused": refused,
    }


def summarize(rows):
    """{metric: (passed, total)}: counts, because percentages of a few questions mislead."""
    def count(key, subset):
        vals = [r[key] for r in subset if r[key] is not None]
        return sum(vals), len(vals)
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]
    out = {"Correct (all questions)": count("answer", rows),
           "Evidence retrieved": count("retrieval", answerable),
           "Correct answer (answerable)": count("answer", answerable),
           "Evidence cited (when answered)": count("citation", answerable),
           "Correct refusal (unanswerable)": count("answer", unanswerable),
           "Wrong refusal (answerable)": count("refused", answerable)}
    for field in ("lang", "type"):
        for value in dict.fromkeys(r[field] for r in rows):
            out[f"Correct, {field}={value}"] = count("answer", [r for r in rows if r[field] == value])
    return out


class CachedLLM:
    """Remembers replies on disk, so re-running after a grading change or a rate limit costs no API calls."""
    def __init__(self, llm, folder, before_call=None):
        self._llm, self._folder, self._before_call = llm, folder, before_call or (lambda: None)

    def __getattr__(self, name):               # .name, .tokenizer, .ctx_limit … come from the real LLM
        return getattr(self._llm, name)

    def generate(self, messages):
        key = hashlib.sha256(json.dumps([self._llm.name, messages], ensure_ascii=False).encode()).hexdigest()
        path = os.path.join(self._folder, key + ".json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return tuple(json.load(f))
        self._before_call()
        reply = self._llm.generate(messages)
        os.makedirs(self._folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(reply, f, ensure_ascii=False)
        return reply


def run_accuracy(rag, questions, use_reranker=False):
    check_evidence(questions, rag.store.chunks)
    rows = []
    for q in questions:
        res = rag.answer(q["question"], use_reranker=use_reranker)
        rows.append({**{k: q[k] for k in ("id", "lang", "type", "question", "reference")},
                     "got": res["answer"], **grade(q, res),
                     "passages": [{"file": s["file"], "heading": s["heading"], "score": round(s["score"], 3),
                                   "cited": s["cited"]} for s in res["sources"]]})
    return rows
