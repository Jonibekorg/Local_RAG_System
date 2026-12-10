import os, unittest
from helpers import TempDirMixin, make_rag, write_docx


class DemoTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.rag = make_rag(self.tmp)
        self.real = write_docx(os.path.join(self.rag.cfg["DOCS_DIR"], "rules.docx"), "Real rules.")
        self.rag.ingest_files([self.real], save=True)
        self.chunks_file = os.path.join(self.rag.index_dir, "chunks.json")
        self.saved = open(self.chunks_file, encoding="utf-8").read()

    def test_force_demo_is_isolated(self):
        self.rag.build_index([], force_demo=True)
        self.assertTrue(self.rag.using_demo)
        self.assertEqual(self.rag.store.file_names(), ["demo_handbook.docx"])
        self.assertEqual(os.listdir(self.rag.cfg["DOCS_DIR"]), ["rules.docx"])     # nothing written to docs/
        self.assertEqual(open(self.chunks_file, encoding="utf-8").read(), self.saved)
        self.assertIn("not saved", self.rag.save())

    def test_drop_demo_restores_saved_index(self):
        self.rag.build_index([], force_demo=True)
        note = self.rag.drop_demo()
        self.assertIn("loaded the saved index", note)
        self.assertFalse(self.rag.using_demo)
        self.assertEqual(self.rag.store.file_names(), ["rules.docx"])

    def test_evaluate_falls_back_to_demo_only_when_empty(self):
        self.rag.reset()
        self.rag.build_index([], demo=True)
        self.assertTrue(self.rag.using_demo)
        self.rag.drop_demo()
        self.rag.build_index([self.real], demo=True)
        self.assertFalse(self.rag.using_demo)


if __name__ == "__main__":
    unittest.main()
