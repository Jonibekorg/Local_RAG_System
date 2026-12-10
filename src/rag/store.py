"""FAISS vector store (IndexFlatIP on normalized vectors = cosine) with save/load."""
import os, json, time
import numpy as np
import faiss


class VectorStore:
    def __init__(self, dim, embed_model):
        self.dim, self.embed_model = dim, embed_model
        self.index = faiss.IndexFlatIP(dim)
        self.chunks = []      # chunk dicts, aligned with FAISS ids
        self.files = {}       # sha256 → {"name", "n_chunks", "path"}
        self.meta = {}        # contents of meta.json when loaded from disk

    @property
    def size(self):
        return self.index.ntotal

    def file_names(self):
        return sorted(v["name"] for v in self.files.values())

    def add(self, chunks, vectors):
        assert len(chunks) == len(vectors)
        self.chunks.extend(chunks)   # metadata first: a concurrent search never sees an id without a chunk
        self.index.add(vectors)

    def hash_of_name(self, name):
        """sha256 of the indexed file with this display name, or None."""
        return next((h for h, v in self.files.items() if v["name"] == name), None)

    def remove_files(self, hashes):
        """Drop every chunk of the given files; returns the number of chunks removed."""
        hashes = set(hashes) & set(self.files)
        if not hashes:
            return 0
        keep = [i for i, c in enumerate(self.chunks) if c.get("file_hash") not in hashes]
        index = faiss.IndexFlatIP(self.dim)
        if keep:
            vecs = self.index.reconstruct_n(0, self.index.ntotal)
            index.add(np.ascontiguousarray(vecs[keep], dtype="float32"))
        chunks = [dict(self.chunks[i], id=n) for n, i in enumerate(keep)]
        removed = len(self.chunks) - len(chunks)
        self.chunks, self.index = chunks, index
        for h in hashes:
            del self.files[h]
        return removed

    def search(self, qvec, k):
        k = min(k, self.size)
        if k <= 0:
            return []
        scores, ids = self.index.search(qvec.reshape(1, -1), k)
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

    def save(self, folder, extra_meta=None):
        """extra_meta: settings the index depends on (e.g. chunk_tokens / chunk_overlap).
        Every file is written to '<name>.tmp' first and then swapped in with os.replace, meta.json last,
        so a crash mid-save never leaves a half-written file; load() detects a mixed old/new set."""
        os.makedirs(folder, exist_ok=True)
        meta = {"embed_model": self.embed_model, "dim": self.dim, "files": self.files,
                "n_chunks": len(self.chunks), **(extra_meta or {}),
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        tmp = {n: os.path.join(folder, n + ".tmp") for n in ("index.faiss", "chunks.json", "meta.json")}
        try:
            faiss.write_index(self.index, tmp["index.faiss"])
            with open(tmp["chunks.json"], "w", encoding="utf-8") as f:
                json.dump(self.chunks, f, ensure_ascii=False)
            with open(tmp["meta.json"], "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=1)
            for name in ("index.faiss", "chunks.json", "meta.json"):
                os.replace(tmp[name], os.path.join(folder, name))
        finally:
            for p in tmp.values():
                if os.path.exists(p):
                    os.remove(p)

    @staticmethod
    def exists(folder):
        return all(os.path.exists(os.path.join(folder, n)) for n in ("index.faiss", "chunks.json", "meta.json"))

    @classmethod
    def load(cls, folder, expected_model):
        with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        if meta["embed_model"] != expected_model:
            raise ValueError(f"saved index was built with {meta['embed_model']}, current embedder is "
                             f"{expected_model} — re-index instead")
        vs = cls(meta["dim"], meta["embed_model"])
        vs.index = faiss.read_index(os.path.join(folder, "index.faiss"))
        with open(os.path.join(folder, "chunks.json"), encoding="utf-8") as f:
            vs.chunks = json.load(f)
        vs.files = meta.get("files", {})
        if vs.index.ntotal != len(vs.chunks) or meta.get("n_chunks", len(vs.chunks)) != len(vs.chunks):
            raise ValueError("index and chunk metadata are out of sync (interrupted save?) — rebuild the index")
        vs.meta = meta
        return vs
