"""Web API for the online demo (Vercel). It runs the same src/rag pipeline as the CLI and the notebook.

The server keeps nothing between requests: the browser holds the passages and their vectors and sends
them back with each question. Three steps: /api/parse (docx -> passages), /api/embed (passages -> vectors),
/api/ask (question -> search -> grounded answer).

Environment: LLM_API_KEY (secret), LLM_BASE_URL, LLM_API_MODEL, LLM_REASONING_EFFORT (defaults below: Groq).
"""
import base64, io, os, sys, tempfile, threading, time, zipfile
from collections import defaultdict, deque

os.environ.setdefault("LLM_BASE_URL", "https://api.groq.com/openai/v1")
os.environ.setdefault("LLM_API_MODEL", "qwen/qwen3.8-27b")
os.environ.setdefault("LLM_REASONING_EFFORT", "none")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from rag.chunker import chunk_blocks, embed_text
from rag.config import CONFIG
from rag.loader import load_docx
from rag.pipeline import RAG

# e5 reads 512 tokens, so chunks are smaller than the 500-token default made for bge-m3.
CFG = dict(CONFIG, CHUNK_TOKENS=350, CHUNK_OVERLAP=60, API_TIMEOUT_S=40, API_MAX_RETRIES=1)
MAX_FILE, MAX_UNZIPPED, MAX_CHUNKS, MAX_BATCH = 4_000_000, 60_000_000, 200, 8

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


class Models:
    """Loaded once per server instance. Tests replace these three with fakes."""
    lock = threading.Lock()
    _tokenizer = _embedder = _llm = None

    @classmethod
    def tokenizer(cls):
        with cls.lock:
            if cls._tokenizer is None:
                from rag.onnx_models import HubTokenizer
                cls._tokenizer = HubTokenizer(CFG["LLM_MODEL"])
            return cls._tokenizer

    @classmethod
    def embedder(cls):
        with cls.lock:
            if cls._embedder is None:
                from rag.onnx_models import OnnxEmbedder
                cls._embedder = OnnxEmbedder()
            return cls._embedder

    @classmethod
    def llm(cls):
        """None until the site owner sets LLM_API_KEY."""
        if cls._llm is None and os.getenv("LLM_API_KEY", "").strip():
            from rag.api_llm import ApiLLM
            cls._llm = ApiLLM(CFG, tokenizer=cls.tokenizer())
        return cls._llm


_hits = defaultdict(deque)


def limit(request, name, per_minute):
    """Best effort per visitor and server instance; the LLM provider's own quota is the hard limit."""
    ip = request.headers.get("x-forwarded-for", "local").split(",")[0].strip()
    now, q = time.time(), _hits[(name, ip)]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= per_minute:
        raise HTTPException(429, "Too many requests from you in the last minute. Wait a moment and try again.")
    q.append(now)
    if len(_hits) > 5000:
        _hits.clear()


class Chunk(BaseModel):
    id: int
    text: str = Field(max_length=12_000)
    heading: str = Field("", max_length=2_000)
    file: str = Field("document.docx", max_length=300)


class EmbedIn(BaseModel):
    chunks: list[Chunk] = Field(min_length=1, max_length=MAX_BATCH)


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    chunks: list[Chunk] = Field(min_length=1, max_length=MAX_CHUNKS)
    vectors: list[str] = Field(min_length=1, max_length=MAX_CHUNKS)
    top_k: int = Field(CFG["TOP_K"], ge=1, le=8)


def parse_docx(path, name):
    blocks, err = load_docx(path)
    if err:
        raise HTTPException(422, "This file could not be opened as a Word document. Save it as .docx and try again.")
    if not blocks:
        raise HTTPException(422, "No text was found in this document. Scanned pages and images can't be read.")
    tok = Models.tokenizer()
    chunks = chunk_blocks(blocks, lambda t: len(tok.encode(t, add_special_tokens=False)),
                          CFG["CHUNK_TOKENS"], CFG["CHUNK_OVERLAP"])
    if len(chunks) > MAX_CHUNKS:
        raise HTTPException(413, f"This document splits into {len(chunks)} passages. The online demo takes up to "
                                 f"{MAX_CHUNKS}, about 100 pages. Try a shorter one.")
    return {"name": name, "blocks": blocks,
            "chunks": [{"id": i, "file": name, **c} for i, c in enumerate(chunks)]}


@app.get("/api/health")
def health(warm: bool = False):
    t = time.time()
    if warm:
        Models.embedder()
        Models.tokenizer()
    return {"answers": bool(os.getenv("LLM_API_KEY", "").strip()), "embedder": "multilingual-e5-base",
            "llm": os.environ["LLM_API_MODEL"], "seconds": round(time.time() - t, 2)}


@app.post("/api/parse")
async def parse(request: Request, name: str = "document.docx"):
    limit(request, "parse", 10)
    data = await request.body()
    if len(data) > MAX_FILE:
        raise HTTPException(413, "This file is larger than 4 MB. Remove some pictures and try again.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            too_big = sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED
    except zipfile.BadZipFile:
        raise HTTPException(422, "This is not a .docx file. Open it in Word and save it as .docx first.")
    if too_big:
        raise HTTPException(413, "This document is too large once unpacked.")
    with tempfile.TemporaryDirectory() as d:                      # deleted as soon as the text is read
        path = os.path.join(d, "upload.docx")
        with open(path, "wb") as f:
            f.write(data)
        return parse_docx(path, os.path.basename(name)[:120])


@app.post("/api/embed")
def embed(body: EmbedIn, request: Request):
    limit(request, "embed", 60)
    vecs = Models.embedder().embed_passages([embed_text(c.model_dump()) for c in body.chunks])
    return {"vectors": [base64.b64encode(v.tobytes()).decode() for v in vecs]}


@app.post("/api/ask")
def ask(body: AskIn, request: Request):
    limit(request, "ask", 8)
    if len(body.chunks) != len(body.vectors):
        raise HTTPException(422, "Passages and vectors do not match. Load the document again.")
    emb = Models.embedder()
    try:
        vecs = np.array([np.frombuffer(base64.b64decode(v), dtype="float32") for v in body.vectors], dtype="float32")
        assert vecs.shape == (len(body.chunks), emb.dim) and np.isfinite(vecs).all()
    except (ValueError, AssertionError):
        raise HTTPException(422, "The stored vectors are damaged. Load the document again.")

    llm = Models.llm()
    rag = RAG(llm, emb, None, CFG, index_dir=None)
    rag.store.add([c.model_dump() for c in body.chunks], np.ascontiguousarray(vecs))
    t = time.time()
    if llm is None:                                               # search works without a key, answers do not
        sources = [{"id": c["id"], "rank": i + 1, "score": s, "cited": False}
                   for i, (c, s, _) in enumerate(rag.retrieve(body.question, body.top_k, False))]
        return {"answer": None, "sources": sources, "seconds": round(time.time() - t, 2)}
    try:
        res = rag.answer(body.question, body.top_k, False)
    except Exception as e:
        print(f"LLM error: {type(e).__name__} {getattr(e, 'status_code', '')}")   # never the question or the document
        if getattr(e, "status_code", None) == 429:
            raise HTTPException(503, "The free answer quota is used up for now. Wait a minute and ask again.")
        raise HTTPException(502, "The answer model did not respond. Try again in a moment.")
    return {"answer": res["answer"], "seconds": round(time.time() - t, 2),
            "sources": [{k: s[k] for k in ("id", "rank", "score", "cited")} for s in res["sources"]]}
