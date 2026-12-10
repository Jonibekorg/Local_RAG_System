"""Fakes for the model interfaces in rag.models, so the pipeline runs on CPU without torch."""
import os, sys, hashlib, tempfile, shutil
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from docx import Document
from rag.config import CONFIG
from rag.pipeline import RAG


class FakeTokenizer:
    """One token per whitespace-separated word."""
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        words = [w for m in messages for w in m["content"].split()]
        return words if tokenize else " ".join(words)


class FakeLLM:
    name = "fake/llm"
    ctx_limit = 8192

    def __init__(self, reply="The answer is here [1]."):
        self.tokenizer = FakeTokenizer()
        self.reply = reply                 # str, or callable(messages) -> str (may raise)
        self.calls = []

    def generate(self, messages):
        self.calls.append(messages)
        text = self.reply(messages) if callable(self.reply) else self.reply
        return text, 100, 10

    def unload(self):
        pass


class FakeEmbedder:
    """Deterministic unit vectors; texts sharing words get similar vectors (bag of hashed words)."""
    name, dim = "fake/embedder", 64

    def _vec(self, text):
        v = np.zeros(self.dim, dtype="float32")
        for w in text.lower().split():
            v[int(hashlib.md5(w.strip(".,?!").encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts, batch_size=16):
        return np.array([self._vec(t) for t in texts], dtype="float32").reshape(len(texts), self.dim)

    def embed_query(self, q):
        return self._vec(q).reshape(1, -1)


def make_rag(tmp, llm=None, **kw):
    cfg = dict(CONFIG, INDEX_DIR=os.path.join(tmp, "index_store"), DOCS_DIR=os.path.join(tmp, "docs"))
    return RAG(llm or FakeLLM(), FakeEmbedder(), None, cfg, **kw)


def write_docx(path, *paragraphs, heading=None):
    d = Document()
    if heading:
        d.add_heading(heading, 1)
    for p in paragraphs:
        d.add_paragraph(p)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    d.save(path)
    return path


class TempDirMixin:
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
