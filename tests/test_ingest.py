import os, types, unittest
import numpy as np
from helpers import TempDirMixin, make_rag, write_docx

from rag.loader import collect_docs
from rag.store import VectorStore


class IngestTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.rag = make_rag(self.tmp)
        self.docs = os.path.join(self.tmp, "docs")

    def sync(self, save=True):
        return self.rag.ingest_files(collect_docs(self.docs), save=save, prune_dir=self.docs)

    def texts(self):
        return [c["text"] for c in self.rag.store.chunks]

    def test_edited_file_replaces_old_version(self):
        write_docx(os.path.join(self.docs, "policy.docx"), "Vacation is 20 days.")
        write_docx(os.path.join(self.docs, "other.docx"), "Parking is free.")
        self.sync()
        write_docx(os.path.join(self.docs, "policy.docx"), "Vacation is 28 days.")
        self.sync()
        st = self.rag.store
        self.assertIn("Vacation is 28 days.", self.texts())
        self.assertNotIn("Vacation is 20 days.", self.texts())
        self.assertEqual(st.file_names(), ["other.docx", "policy.docx"])
        self.assertEqual([c["id"] for c in st.chunks], list(range(st.size)))
        self.assertEqual(st.index.ntotal, len(st.chunks))
        hit = st.search(self.rag.embedder.embed_query("Vacation is 28 days."), 1)[0]
        self.assertEqual(hit[0]["text"], "Vacation is 28 days.")

    def test_deleted_and_renamed_files(self):
        write_docx(os.path.join(self.docs, "a.docx"), "Alpha text.")
        write_docx(os.path.join(self.docs, "b.docx"), "Beta text.")
        self.sync()
        os.remove(os.path.join(self.docs, "b.docx"))
        self.sync()
        self.assertEqual(self.rag.store.file_names(), ["a.docx"])
        os.rename(os.path.join(self.docs, "a.docx"), os.path.join(self.docs, "c.docx"))
        self.sync()
        self.assertEqual(self.rag.store.file_names(), ["c.docx"])
        self.assertEqual(self.rag.store.size, 1)
        saved = VectorStore.load(self.rag.index_dir, self.rag.embedder.name)
        self.assertEqual(saved.file_names(), ["c.docx"])

    def test_unchanged_rerun_keeps_files(self):
        write_docx(os.path.join(self.docs, "a.docx"), "Alpha text.")
        self.sync()
        log = self.sync()
        self.assertIn("duplicate", log)
        self.assertEqual(self.rag.store.size, 1)

    def test_same_name_twice_in_one_batch(self):
        p1 = write_docx(os.path.join(self.tmp, "x", "r.docx"), "First.")
        p2 = write_docx(os.path.join(self.tmp, "y", "r.docx"), "Second.")
        self.rag.ingest_files([p1, p2], save=False)
        names = self.rag.store.file_names()
        self.assertEqual(len(names), 2)
        self.assertIn("r.docx", names)

    def test_old_index_without_paths_is_backfilled_then_pruned(self):
        write_docx(os.path.join(self.docs, "a.docx"), "Alpha text.")
        write_docx(os.path.join(self.docs, "b.docx"), "Beta text.")
        self.sync()
        for v in self.rag.store.files.values():
            v.pop("path")                        # simulate an index saved by an older version
        self.rag.save()
        self.rag.load_saved()
        self.sync()                              # unchanged run → paths backfilled and saved
        os.remove(os.path.join(self.docs, "b.docx"))
        self.rag.load_saved()
        self.sync()
        self.assertEqual(self.rag.store.file_names(), ["a.docx"])

    def test_bad_inputs_are_reported(self):
        empty = os.path.join(self.tmp, "empty.docx"); open(empty, "wb").close()
        txt = os.path.join(self.tmp, "notes.txt"); open(txt, "w").write("x")
        log = self.rag.ingest_files([empty, txt], save=False)
        self.assertIn("empty file", log)
        self.assertIn("only .docx is supported", log)
        self.assertEqual(self.rag.store.size, 0)

    def test_add_stores_chunks_before_vectors(self):
        s = VectorStore(4, "m")
        seen = {}
        s.index = types.SimpleNamespace(add=lambda v: seen.setdefault("n", len(s.chunks)), ntotal=0)
        s.add([{"text": "a"}], np.zeros((1, 4), dtype="float32"))
        self.assertEqual(seen["n"], 1)

    def test_saved_index_round_trip(self):
        write_docx(os.path.join(self.docs, "a.docx"), "Alpha text.")
        self.sync()
        other = make_rag(self.tmp)
        self.assertIn("Loaded 1 chunks", other.load_saved())
        self.assertEqual(other.store.chunks, self.rag.store.chunks)


if __name__ == "__main__":
    unittest.main()
