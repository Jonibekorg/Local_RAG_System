import sys, os, tempfile, hashlib
from unittest.mock import MagicMock
import numpy as np
for m in ["torch", "transformers", "sentence_transformers"]: sys.modules[m] = MagicMock()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); import main as M
from docx import Document
class Tok:
    def encode(self, t, add_special_tokens=False): return t.split()
class Emb:
    def encode(self, texts, **kw):
        return np.array([np.frombuffer(hashlib.sha256(t.encode()).digest(), dtype=np.uint8).astype("float32")[:16] for t in texts])
M.TOKENIZER, M.EMBEDDER = Tok(), Emb()
tmp = tempfile.mkdtemp(); docs = os.path.join(tmp, "docs"); os.makedirs(docs)
M.CONFIG["INDEX_DIR"] = os.path.join(tmp, "idx"); M.STORE = M.VectorStore(16, "fake")
for n in ("a.docx", "b.docx"):
    d = Document(); d.add_paragraph(n); d.save(os.path.join(docs, n))
M.ingest_files(M.collect_docs(docs), save=True)
for v in M.STORE.files.values(): v.pop("path")          # simulate an index saved by the old version
M.STORE.save(M.CONFIG["INDEX_DIR"]); M.STORE = M.VectorStore.load(M.CONFIG["INDEX_DIR"], "fake")
M.ingest_files(M.collect_docs(docs), save=True, prune_dir=docs)      # unchanged run → backfills paths
os.remove(os.path.join(docs, "b.docx"))
M.STORE = M.VectorStore.load(M.CONFIG["INDEX_DIR"], "fake")          # from disk: backfill must have been saved
M.ingest_files(M.collect_docs(docs), save=True, prune_dir=docs)
ok = M.STORE.file_names() == ["a.docx"]
print("PASS old index: paths backfilled and deleted file pruned" if ok else f"FAIL {M.STORE.file_names()}")
