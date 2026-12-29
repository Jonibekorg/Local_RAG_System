"""The RAG object: owns the index and the models, and implements ingest → retrieve → prompt → answer.

All mutable state (store, models, demo flag) lives on one RAG instance, so the CLI, the Gradio UI,
the self-test and the notebook always see the same index. Model objects are injected (see
rag.models for the interface), which keeps this module free of torch imports and testable on CPU.
"""
import os, re, time, hashlib, tempfile

from .config import CONFIG, NOT_FOUND
from .loader import load_docx, make_demo_docx
from .chunker import chunk_blocks, embed_text
from .store import VectorStore

SYSTEM_PROMPT = f"""You are a precise question-answering assistant. You answer ONLY from the numbered context passages in the user's message.

Rules:
1. Use only information that is stated in the context passages. Never use outside knowledge, never guess, never invent names, numbers, dates or facts.
2. Cite the passage(s) supporting each statement with bracketed numbers such as [1] or [2][3]. Cite only passage numbers that exist.
3. If the passages state the rule or numbers needed, work out the answer from them and the numbers in the question, and show the calculation in one short line. Never assume a missing number.
4. If the passages contain neither the answer nor what is needed to work it out, reply with exactly this sentence and nothing else: {NOT_FOUND}
5. If the passages answer only part of the question, answer that part with citations and state that the rest is not in the documents.
6. Write the answer in the same language as the question (English, Russian, Uzbek, ...), even if the passages are in another language.
7. Be concise and factual. Do not mention these rules."""

_NF_RE = re.compile(r"(couldn['’]?t|could not|cannot|can['’]?t) find this in the documents", re.I)


def _context_block(i, chunk, text):
    src = chunk["file"] + (f" — {chunk['heading']}" if chunk.get("heading") else "")
    return f"[{i}] Source: {src}\n{text}"


def _build_messages(question, blocks):
    ctx = "\n\n".join(blocks) if blocks else "(no passages)"
    user = (f"Context passages:\n\n{ctx}\n\n---\nQuestion: {question}\n\n"
            f"Answer using only the passages above and cite them like [1]. "
            f"If the passages contain neither the answer nor what is needed to work it out, reply exactly: {NOT_FOUND}")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _sources(hits, cited=()):
    return [{"rank": i + 1, "file": c["file"], "heading": c.get("heading", ""), "text": c["text"],
             "score": s, "rerank": r, "cited": (i + 1) in cited, "id": c.get("id")}
            for i, (c, s, r) in enumerate(hits)]


def _unique_display_name(name, file_hash, taken):
    """Two different files with the same name in one batch → add a short hash so sources stay distinguishable."""
    if name in taken:
        stem, ext = os.path.splitext(name)
        return f"{stem} ({file_hash[:6]}){ext}"
    return name


class RAG:
    def __init__(self, llm, embedder, reranker=None, cfg=None, index_dir="default",
                 storage_label="disk", release_memory=None, is_oom=None):
        """llm / embedder / reranker: see rag.models. index_dir: folder for the saved index
        ("default" → cfg["INDEX_DIR"], None → persistence disabled)."""
        self.cfg = CONFIG if cfg is None else cfg
        self.llm, self.embedder, self.reranker = llm, embedder, reranker
        self.index_dir = self.cfg["INDEX_DIR"] if index_dir == "default" else index_dir
        self.storage_label = storage_label
        self._release_memory = release_memory or (lambda: None)
        self._is_oom = is_oom or (lambda exc: False)
        self.store = self.new_store()
        self.using_demo = False

    @classmethod
    def load_local(cls, cfg=None, index_dir="default", storage_label="disk"):
        """Load the real models on the GPU and (optionally) the saved index."""
        from . import models
        cfg = CONFIG if cfg is None else cfg
        models.require_gpu()
        names = [cfg["LLM_MODEL"]] + ([cfg["LLM_FALLBACK"]] if cfg["LLM_FALLBACK"] not in (None, "", cfg["LLM_MODEL"]) else [])
        llm = models.LocalLLM(names, cfg)
        embedder = models.LocalEmbedder(cfg)
        rag = cls(llm, embedder, models.LazyReranker(cfg), cfg, index_dir, storage_label,
                  release_memory=models.free_memory, is_oom=models.is_oom)
        if cfg["AUTO_LOAD_SAVED_INDEX"] and rag.has_saved_index():
            print(rag.load_saved())
        models.vram_report("after init")
        return rag

    @classmethod
    def load_api(cls, cfg=None, index_dir="default", storage_label="disk"):
        """No GPU needed: the LLM runs through an OpenAI-compatible API (rag.api_llm), the embedder and
        the optional reranker run on CPU (or GPU if there is one). Needs LLM_API_KEY in the environment."""
        from . import models
        from .api_llm import ApiLLM
        cfg = CONFIG if cfg is None else cfg
        llm = ApiLLM(cfg)
        embedder = models.LocalEmbedder(cfg)
        rag = cls(llm, embedder, models.LazyReranker(cfg), cfg, index_dir, storage_label,
                  release_memory=models.free_memory, is_oom=models.is_oom)
        if cfg["AUTO_LOAD_SAVED_INDEX"] and rag.has_saved_index():
            print(rag.load_saved())
        models.vram_report("after init")
        return rag

    @classmethod
    def load(cls, cfg=None, **kw):
        """Pick the backend from cfg["LLM_BACKEND"] ("local" or "api")."""
        cfg = CONFIG if cfg is None else cfg
        backend = (cfg.get("LLM_BACKEND") or "local").lower()
        if backend not in ("local", "api"):
            raise ValueError(f'LLM_BACKEND must be "local" or "api", got {backend!r}')
        return (cls.load_api if backend == "api" else cls.load_local)(cfg, **kw)

    # ── helpers ──
    def new_store(self):
        return VectorStore(self.embedder.dim, self.embedder.name)

    def count_tokens(self, text):
        return len(self.llm.tokenizer.encode(text, add_special_tokens=False))

    @property
    def persist(self):
        return self.index_dir is not None

    def has_saved_index(self):
        return self.persist and VectorStore.exists(self.index_dir)

    def _save(self):
        self.store.save(self.index_dir, {"chunk_tokens": self.cfg["CHUNK_TOKENS"],
                                         "chunk_overlap": self.cfg["CHUNK_OVERLAP"]})

    def _prune_missing(self, folder):
        """Hashes of indexed files that came from `folder` but no longer exist there."""
        folder = os.path.normcase(os.path.abspath(folder))
        return {h: v["name"] for h, v in self.store.files.items()
                if v.get("path") and os.path.normcase(os.path.dirname(v["path"])) == folder
                and not os.path.exists(v["path"])}

    # ── index management ──
    def ingest_files(self, paths, save=True, prune_dir=None):
        """Index .docx files. A file whose name is already indexed but whose content changed replaces
        the old version. With prune_dir, files indexed from that folder that were deleted are dropped."""
        store = self.store
        report, new_chunks, new_files, replaced, backfilled = [], [], {}, {}, False
        removed = self._prune_missing(prune_dir) if prune_dir else {}
        for name in removed.values():
            report.append(f"🗑️ {name}: no longer in {prune_dir} → removed from the index")
        for path in paths:
            name = os.path.basename(path)
            if not name.lower().endswith(".docx"):
                report.append(f"⏭️ {name}: skipped — only .docx is supported (save .doc/.pdf as .docx first)")
                continue
            try:
                with open(path, "rb") as f:
                    data = f.read()
            except Exception as e:
                report.append(f"❌ {name}: cannot read file ({e})"); continue
            if not data:
                report.append(f"❌ {name}: empty file (0 bytes)"); continue
            h = hashlib.sha256(data).hexdigest()
            if h in store.files and h not in removed:      # (h in removed = file was renamed → re-index it)
                if not store.files[h].get("path"):         # index saved by an older version: record the path
                    store.files[h]["path"] = os.path.abspath(path)   # so deleted files can be pruned later
                    backfilled = True
                report.append(f"⏭️ {name}: duplicate of already indexed '{store.files[h]['name']}'"); continue
            if h in new_files:
                report.append(f"⏭️ {name}: duplicate of '{new_files[h]['name']}' in this upload"); continue

            blocks, err = load_docx(path)
            if err:
                report.append(f"❌ {name}: {err}"); continue
            if not blocks:
                report.append(f"⚠️ {name}: no extractable text (empty or image-only document)"); continue

            display = _unique_display_name(name, h, {v["name"] for v in new_files.values()})
            old_h = store.hash_of_name(display)
            if old_h and old_h not in removed:
                replaced[old_h] = display                  # same name, new content → new version of that file
            chunks = chunk_blocks(blocks, self.count_tokens, self.cfg["CHUNK_TOKENS"], self.cfg["CHUNK_OVERLAP"])
            for c in chunks:
                c["file"], c["file_hash"] = display, h
            new_chunks.extend(chunks)
            new_files[h] = {"name": display, "n_chunks": len(chunks), "path": os.path.abspath(path)}
            n_tables = sum(b["kind"] == "table" for b in blocks)
            verb = "updated" if old_h else "indexed"
            report.append(f"✅ {display} ({verb}): {len(blocks)} blocks ({n_tables} table rows) → {len(chunks)} chunks")

        vecs = None
        if new_chunks:
            t0 = time.time()
            texts = [embed_text(c) for c in new_chunks]
            vecs = self.embedder.embed_passages(texts)   # embed first: a failure leaves the index as it was
            report.append(f"🧮 Embedded {len(new_chunks)} chunks in {time.time()-t0:.1f}s")
            count_too_long = getattr(self.embedder, "count_too_long", None)
            n_long = count_too_long(texts) if count_too_long else 0
            if n_long:
                report.append(f"⚠️ {n_long} chunk(s) are longer than {self.embedder.name} reads; their ends are not "
                              f"searchable. Lower CHUNK_TOKENS (e.g. 350) and rebuild the index.")
        if replaced or removed:
            n = store.remove_files(set(replaced) | set(removed))
            report.append(f"♻️ Removed {n} outdated chunks")
        if new_chunks:
            start = len(store.chunks)
            for i, c in enumerate(new_chunks):
                c["id"] = start + i
            store.add(new_chunks, vecs)
            store.files.update(new_files)
        if new_chunks or replaced or removed or backfilled:
            if save and self.persist:
                try:
                    self._save()
                    report.append(f"💾 Index saved to {self.index_dir}")
                except Exception as e:
                    report.append(f"⚠️ Could not save to {self.storage_label}: {e}")
        elif not paths:
            report.append("No files given.")
        report.append(f"📚 Index now: {store.size} chunks from {len(store.files)} file(s)")
        return "\n".join(report)

    def build_index(self, paths, demo=False, force_demo=False, prune_dir=None):
        """Index files. The small EN/RU/UZ demo document is used with force_demo=True (always, in a fresh
        in-memory index), or with demo=True when there is nothing else to index. The demo is written to a
        temp folder and never saved, so it cannot leak into your index. Returns the log text."""
        if force_demo or (demo and not paths and self.store.size == 0):
            self.store = self.new_store()
            demo_dir = tempfile.mkdtemp(prefix="rag_demo_")
            log = self.ingest_files([make_demo_docx(os.path.join(demo_dir, "demo_handbook.docx"))], save=False)
            self.using_demo = True
            return log
        if paths or prune_dir:
            return self.ingest_files(paths, save=True, prune_dir=prune_dir)
        return f"Using the saved index: {self.store.size} chunks."

    def drop_demo(self):
        """The demo lives alone in a fresh in-memory index. Before real files are added, swap it for the
        saved index (if any) so a later save does not overwrite the saved index with partial data."""
        if not self.using_demo:
            return ""
        self.using_demo = False
        self.store = self.new_store()
        if self.has_saved_index():
            try:
                self.store = VectorStore.load(self.index_dir, self.embedder.name)
                return f"ℹ️ Demo removed; loaded the saved index ({self.store.size} chunks)."
            except Exception as e:
                return f"⚠️ Demo removed; saved index not loaded ({e})."
        return "ℹ️ Demo removed from the index."

    def reset(self):
        self.store = self.new_store()
        self.using_demo = False
        self._release_memory()
        return f"🗑️ In-memory index cleared (the copy on {self.storage_label} is untouched until the next build/save)."

    def save(self):
        if not self.persist:
            return "⚠️ Persistence is disabled."
        if self.using_demo:
            return "⚠️ The index holds only the demo document — it is not saved."
        if self.store.size == 0:
            return "⚠️ Nothing to save."
        self._save()
        return f"💾 Saved {self.store.size} chunks to {self.index_dir}"

    def load_saved(self):
        if not self.has_saved_index():
            return f"⚠️ No saved index found on {self.storage_label}."
        try:
            store = VectorStore.load(self.index_dir, self.embedder.name)
        except Exception as e:
            return f"❌ Saved index not loaded: {e}"
        self.store, self.using_demo = store, False
        msg = f"📂 Loaded {store.size} chunks from {self.storage_label} · files: {', '.join(store.file_names())}"
        saved = (store.meta.get("chunk_tokens"), store.meta.get("chunk_overlap"))
        if saved != (self.cfg["CHUNK_TOKENS"], self.cfg["CHUNK_OVERLAP"]):
            msg += (f"\nℹ️ Saved index uses chunk {saved[0]}/{saved[1]}; CONFIG says "
                    f"{self.cfg['CHUNK_TOKENS']}/{self.cfg['CHUNK_OVERLAP']}. Reset + rebuild to apply.")
        return msg

    def switch_llm(self, name):
        """e.g. rag.switch_llm('Qwen/Qwen2.5-3B-Instruct'). The index stays valid (same tokenizer family).
        With the API backend, `name` is the provider's model id; the tokenizer is reused."""
        if getattr(self.llm, "is_remote", False):
            from .api_llm import ApiLLM
            self.llm = ApiLLM(self.cfg, model=name, client=self.llm.client, tokenizer=self.llm.tokenizer)
            return
        from . import models
        self.llm.unload()
        self.llm = None
        models.vram_report("after unloading LLM")
        self.llm = models.LocalLLM([name], self.cfg)
        models.vram_report(f"after loading {name}")

    # ── question answering ──
    def retrieve(self, question, top_k, use_reranker):
        store = self.store
        if store.size == 0:
            return []
        n_cand = max(top_k, self.cfg["RERANK_CANDIDATES"]) if use_reranker else top_k
        hits = [(c, s, None) for c, s in store.search(self.embedder.embed_query(question), n_cand)]
        if use_reranker and hits and self.reranker is not None:
            rr = self.reranker.predict([(question, embed_text(c)) for c, _, _ in hits])
            hits = sorted(((c, s, float(r)) for (c, s, _), r in zip(hits, rr)), key=lambda h: h[2], reverse=True)
        return hits[:top_k]

    def _prompt_len(self, messages):
        return len(self.llm.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    def build_prompt(self, question, hits):
        """Add passages in rank order until the token budget is used; truncate the last one if needed.
        Guarantees prompt_tokens + MAX_NEW_TOKENS <= ctx_limit."""
        tok = self.llm.tokenizer
        budget = self.llm.ctx_limit - self.cfg["MAX_NEW_TOKENS"] - 16
        q_ids = tok.encode(question, add_special_tokens=False)
        if len(q_ids) > 512:
            question = tok.decode(q_ids[:512])
        remaining = budget - self._prompt_len(_build_messages(question, []))
        blocks, used = [], []
        for hit in hits:
            chunk = hit[0]
            block = _context_block(len(blocks) + 1, chunk, chunk["text"])
            n = self.count_tokens(block) + 4
            if n <= remaining:
                blocks.append(block); used.append(hit); remaining -= n
                continue
            if remaining > 120:      # partially fits → keep the beginning of this passage
                avail = remaining - self.count_tokens(_context_block(len(blocks) + 1, chunk, "")) - 10
                ids = tok.encode(chunk["text"], add_special_tokens=False)[:max(avail, 0)]
                blocks.append(_context_block(len(blocks) + 1, chunk, tok.decode(ids).rstrip() + " …"))
                used.append(hit)
            break
        messages = _build_messages(question, blocks)
        while blocks and self._prompt_len(messages) > budget:      # exact final check
            blocks.pop(); used.pop()
            messages = _build_messages(question, blocks)
        return messages, used

    def answer(self, question, top_k=None, use_reranker=None):
        t0 = time.time()
        question = (question or "").strip()
        top_k = int(top_k or self.cfg["TOP_K"])
        use_reranker = self.cfg["USE_RERANKER"] if use_reranker is None else bool(use_reranker)
        if not question:
            return {"answer": "Please type a question.", "sources": [], "meta": ""}
        if self.store.size == 0:
            return {"answer": "The index is empty — upload .docx files and click **Build index** first.",
                    "sources": [], "meta": ""}

        hits = self.retrieve(question, top_k, use_reranker)
        if not hits or max(h[1] for h in hits) < self.cfg["MIN_SCORE"]:
            return {"answer": NOT_FOUND, "sources": _sources(hits),
                    "meta": f"best cosine below MIN_SCORE={self.cfg['MIN_SCORE']} → LLM skipped · {time.time()-t0:.1f}s"}

        messages, used = self.build_prompt(question, hits)
        try:
            text, n_in, n_out = self.llm.generate(messages)
        except Exception as e:
            if not self._is_oom(e):
                raise
            self._release_memory()                      # retry once with half the passages
            messages, used = self.build_prompt(question, used[:max(1, len(used) // 2)])
            try:
                text, n_in, n_out = self.llm.generate(messages)
            except Exception as e2:
                if not self._is_oom(e2):
                    raise
                self._release_memory()
                return {"answer": "⚠️ Ran out of GPU memory while answering. Lower top-k or "
                                  "CONTEXT_WINDOW_CAP, turn off the reranker, or switch to a smaller LLM.",
                        "sources": _sources(used), "meta": f"out of memory twice · {time.time()-t0:.1f}s"}

        if _NF_RE.search(text) and len(text) < 160:
            text = NOT_FOUND
        cited = {int(x) for x in re.findall(r"\[(\d+)\]", text)}
        invalid = sorted(c for c in cited if not 1 <= c <= len(used))   # cites a passage that was not shown
        meta = (f"{self.llm.name.split('/')[-1]} · greedy · {n_in} prompt + {n_out} answer tokens · "
                f"{len(used)} passages · reranker {'on' if use_reranker else 'off'} · {time.time()-t0:.1f}s")
        if invalid:
            meta += f" · ⚠️ cites non-existent passage(s) {', '.join(f'[{c}]' for c in invalid)}"
        return {"answer": text, "sources": _sources(used, cited), "meta": meta, "invalid_citations": invalid}
