"""GPU-free tests for the bug fixes in src/main.py (torch/transformers/sentence_transformers stubbed)."""
import sys, os, shutil, tempfile, hashlib, types
from unittest.mock import MagicMock
import numpy as np

for m in ["torch", "transformers", "sentence_transformers"]:
    sys.modules[m] = MagicMock()

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import main as M
from docx import Document
from docx.opc.part import Part
from docx.opc.packuri import PackURI
from docx.opc.constants import RELATIONSHIP_TYPE as RT, CONTENT_TYPE as CT
from docx.oxml import parse_xml

class Tok:
    def encode(self, text, add_special_tokens=False):
        return text.split()

class Emb:
    def encode(self, texts, **kw):
        out = []
        for t in texts:
            v = np.frombuffer(hashlib.sha256(t.encode()).digest(), dtype=np.uint8).astype("float32")[:16]
            out.append(v / np.linalg.norm(v))
        return np.array(out, dtype="float32")

M.TOKENIZER = Tok(); M.EMBEDDER = Emb(); M.EMBED_DIM = 16; M.EMBED_NAME = "fake"
M.free_memory = lambda: None
tmp = tempfile.mkdtemp()
M.CONFIG["INDEX_DIR"] = os.path.join(tmp, "index_store")
M.CONFIG["DOCS_DIR"] = os.path.join(tmp, "docs_default")
M.STORE = M.VectorStore(16, "fake")

fails = []
def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
MC = 'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'

# ── Bug 7: loader ──
def rich_docx(path):
    d = Document()
    d.add_heading("Big Title", 0)
    d.add_heading("Chapter A", 1)
    d.add_paragraph("Body under chapter A.")
    body = d.element.body
    sdt = parse_xml(f'<w:sdt {W}><w:sdtContent><w:p><w:r><w:t>Inside a content control.</w:t></w:r></w:p>'
                    f'</w:sdtContent></w:sdt>')
    body.insert(len(body) - 1, sdt)              # before sectPr
    tb = parse_xml(f'<w:p {W} {MC}><w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing>'
                   f'<w:txbxContent><w:p><w:r><w:t>Text box words.</w:t></w:r></w:p></w:txbxContent>'
                   f'</w:drawing></mc:Choice><mc:Fallback><w:pict><w:txbxContent><w:p><w:r><w:t>Text box words.'
                   f'</w:t></w:r></w:p></w:txbxContent></w:pict></mc:Fallback></mc:AlternateContent></w:r></w:p>')
    body.insert(len(body) - 1, tb)
    d.sections[0].header.paragraphs[0].text = "Confidential header"
    d.sections[0].footer.paragraphs[0].text = "Footer line"
    fn = (f'<w:footnotes {W}><w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:t>SEP</w:t></w:r></w:p></w:footnote>'
          f'<w:footnote w:id="1"><w:p><w:r><w:t>A footnote fact.</w:t></w:r></w:p></w:footnote></w:footnotes>')
    part = Part(PackURI("/word/footnotes.xml"), CT.WML_FOOTNOTES, fn.encode(), d.part.package)
    d.part.relate_to(part, RT.FOOTNOTES)
    d.save(path)

p = os.path.join(tmp, "rich.docx"); rich_docx(p)
blocks, err = M.load_docx(p)
texts = {b["text"]: b for b in blocks}
check(err is None, "rich docx loads")
check("Big Title > Chapter A" == texts.get("Body under chapter A.", {}).get("heading"),
      "Title kept as level 0 above Heading 1 (heading path 'Big Title > Chapter A')")
check("Inside a content control." in texts, "content-control (w:sdt) text extracted")
check(sum(b["text"] == "Text box words." for b in blocks) == 1, "text box extracted once (mc:Fallback duplicate skipped)")
check("A footnote fact." in texts and "SEP" not in texts, "footnote extracted, separator skipped")
check("Confidential header" in texts and "Footer line" in texts, "header and footer extracted")
check(all("Big Title" not in b["text"] and "Chapter A" != b["text"] for b in blocks), "headings not duplicated as body text")
demo_blocks, _ = M.load_docx(M.make_demo_docx(os.path.join(tmp, "d.docx")))
check(demo_blocks[0]["heading"].startswith("Acme Ltd"), "demo doc: title prefixes heading path")

# ── Bug 1: changed / deleted / renamed files ──
docs = os.path.join(tmp, "docs"); os.makedirs(docs)
def write(name, text):
    d = Document(); d.add_paragraph(text); d.save(os.path.join(docs, name))

write("policy.docx", "Vacation is 20 days.")
write("other.docx", "Parking is free.")
M.ingest_files(M.collect_docs(docs), save=True, prune_dir=docs)
check(M.STORE.size == 2 and len(M.STORE.files) == 2, "initial index: 2 files")

write("policy.docx", "Vacation is 28 days.")
log = M.ingest_files(M.collect_docs(docs), save=True, prune_dir=docs)
txt = [c["text"] for c in M.STORE.chunks]
check("Vacation is 28 days." in txt and "Vacation is 20 days." not in txt, "edited file replaces old version")
check(M.STORE.file_names() == ["other.docx", "policy.docx"], "no 'policy (hash).docx' duplicate name")
check([c["id"] for c in M.STORE.chunks] == list(range(M.STORE.size)), "chunk ids contiguous after removal")
check(M.STORE.index.ntotal == len(M.STORE.chunks), "FAISS and chunk list in sync")
hit = M.STORE.search(M.embed_query("Vacation is 28 days."), 1)[0]
check(hit[0]["text"] == "Vacation is 28 days." and hit[1] > 0.99, "search returns the right chunk after rebuild")

os.remove(os.path.join(docs, "other.docx"))
M.ingest_files(M.collect_docs(docs), save=True, prune_dir=docs)
check(M.STORE.file_names() == ["policy.docx"], "deleted file pruned from the index")

os.rename(os.path.join(docs, "policy.docx"), os.path.join(docs, "rules.docx"))
M.ingest_files(M.collect_docs(docs), save=True, prune_dir=docs)
check(M.STORE.file_names() == ["rules.docx"] and M.STORE.size == 1, "renamed file re-indexed under its new name")

loaded = M.VectorStore.load(M.CONFIG["INDEX_DIR"], "fake")
check(loaded.file_names() == ["rules.docx"] and loaded.size == 1, "saved index reflects the changes")

other = os.path.join(tmp, "elsewhere"); os.makedirs(other)
d = Document(); d.add_paragraph("A different rules file."); d.save(os.path.join(other, "rules.docx"))
d = Document(); d.add_paragraph("Yet another."); d.save(os.path.join(tmp, "x.docx"))
os.makedirs(os.path.join(tmp, "b")); d = Document(); d.add_paragraph("Second x."); d.save(os.path.join(tmp, "b", "x.docx"))
M.ingest_files([os.path.join(tmp, "x.docx"), os.path.join(tmp, "b", "x.docx")], save=False)
names = M.STORE.file_names()
check(len([n for n in names if n.startswith("x")]) == 2, f"same name twice in one batch kept apart: {names}")

M.ingest_files(M.collect_docs(docs), save=False, prune_dir=docs)    # unchanged folder: nothing removed
check("rules.docx" in M.STORE.file_names(), "unchanged folder re-run keeps files")

# ── Bug 3: add() order ──
s = M.VectorStore(16, "fake")
orig = s.index.add
seen = {}
def spy(v):
    seen["chunks_at_add"] = len(s.chunks); orig(v)
s.index = types.SimpleNamespace(add=spy, ntotal=0)
s.add([{"text": "a"}], np.zeros((1, 16), dtype="float32"))
check(seen["chunks_at_add"] == 1, "chunk metadata stored before vectors become searchable")

# ── Bug 2: demo isolation ──
M.STORE = M.VectorStore.load(M.CONFIG["INDEX_DIR"], "fake")
saved_before = open(os.path.join(M.CONFIG["INDEX_DIR"], "chunks.json"), encoding="utf-8").read()
M.build_index([], force_demo=True)
check(M.USING_DEMO and M.STORE.file_names() == ["demo_handbook.docx"], "--demo uses only the demo, even with a saved index")
check(not os.path.exists(M.CONFIG["DOCS_DIR"]), "demo not written into DOCS_DIR")
check(open(os.path.join(M.CONFIG["INDEX_DIR"], "chunks.json"), encoding="utf-8").read() == saved_before,
      "saved index untouched by demo")
note = M.drop_demo()
check(not M.USING_DEMO and M.STORE.file_names() == ["rules.docx"], f"drop_demo restores the saved index ({note})")

M.STORE = M.VectorStore(16, "fake")
M.build_index([], demo=True)                    # --evaluate with nothing to index → demo
check(M.USING_DEMO, "--evaluate with empty index falls back to demo")
M.drop_demo()
M.build_index([os.path.join(docs, "rules.docx")], demo=True)
check(not M.USING_DEMO, "--evaluate with real files does not use the demo")

shutil.rmtree(tmp, ignore_errors=True)
print("\nALL PASS" if not fails else f"\n{len(fails)} FAILED")
sys.exit(1 if fails else 0)
