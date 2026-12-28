import os, json, unittest
from helpers import TempDirMixin, FakeLLM, FakeTokenizer, make_rag, write_docx

from rag.chunker import chunk_blocks, common_heading
from rag.loader import collect_docs
from rag.store import VectorStore
from rag.ui import parse_auth

count = lambda t: len(FakeTokenizer().encode(t))


class OOM(Exception):
    pass


class ChunkerTests(unittest.TestCase):
    def test_common_heading(self):
        self.assertEqual(common_heading(["A > B", "A > C"]), "A")
        self.assertEqual(common_heading(["A > B", "A > B"]), "A > B")
        self.assertEqual(common_heading(["A", "X"]), "")

    def test_merged_small_sections_are_not_labelled_with_the_first_one(self):
        blocks = [{"text": "short one", "heading": "Doc > Remote work"},
                  {"text": "short two", "heading": "Doc > Vacation"}]
        chunks = chunk_blocks(blocks, count, chunk_tokens=100, overlap=10)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["heading"], "Doc")
        self.assertEqual(chunks[0]["text"], "## Remote work\nshort one\n## Vacation\nshort two")   # titles are kept

    def test_single_section_text_has_no_extra_title(self):
        blocks = [{"text": "one", "heading": "Doc > A"}, {"text": "two", "heading": "Doc > A"}]
        self.assertEqual(chunk_blocks(blocks, count, 100, 10)[0]["text"], "one\ntwo")

    def test_section_titles_count_towards_the_budget(self):
        blocks = [{"text": f"word{i} a b", "heading": f"Doc > Long title number {i}"} for i in range(12)]
        chunks = chunk_blocks(blocks, count, chunk_tokens=20, overlap=5)
        self.assertTrue(all(count(c["text"]) <= 20 for c in chunks))
        self.assertTrue(all(any(b["text"] in c["text"] for c in chunks) for b in blocks))

    def test_big_sections_still_split_at_headings(self):
        blocks = [{"text": " ".join(["a"] * 40), "heading": "S1"},
                  {"text": " ".join(["b"] * 40), "heading": "S2"}]
        chunks = chunk_blocks(blocks, count, chunk_tokens=100, overlap=10)
        self.assertEqual([c["heading"] for c in chunks], ["S1", "S2"])

    def test_overlap_and_budget(self):
        text = " ".join(f"Sentence number {i} is here." for i in range(60))
        chunks = chunk_blocks([{"text": text, "heading": "H"}], count, chunk_tokens=50, overlap=10)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c["n_tokens"] <= 50 for c in chunks))
        first, second = chunks[0]["text"].split("\n"), chunks[1]["text"].split("\n")
        self.assertEqual(second[:2], first[-2:])     # the last ~10 tokens (two sentences) are carried over


class StoreTests(TempDirMixin, unittest.TestCase):
    def test_atomic_save_leaves_no_temp_files_and_detects_mixed_sets(self):
        rag = make_rag(self.tmp)
        rag.ingest_files([write_docx(os.path.join(self.tmp, "a.docx"), "Alpha text.")], save=True)
        self.assertEqual(sorted(os.listdir(rag.index_dir)), ["chunks.json", "index.faiss", "meta.json"])
        meta_p = os.path.join(rag.index_dir, "meta.json")
        meta = json.load(open(meta_p, encoding="utf-8"))
        meta["n_chunks"] = 5                         # meta from a different save than chunks.json
        json.dump(meta, open(meta_p, "w", encoding="utf-8"))
        with self.assertRaises(ValueError):
            VectorStore.load(rag.index_dir, rag.embedder.name)

    def test_index_from_older_version_still_loads(self):
        rag = make_rag(self.tmp)
        rag.ingest_files([write_docx(os.path.join(self.tmp, "a.docx"), "Alpha text.")], save=True)
        meta_p = os.path.join(rag.index_dir, "meta.json")
        meta = json.load(open(meta_p, encoding="utf-8"))
        meta.pop("n_chunks")
        json.dump(meta, open(meta_p, "w", encoding="utf-8"))
        self.assertEqual(VectorStore.load(rag.index_dir, rag.embedder.name).size, 1)


class AnswerRobustnessTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.llm = FakeLLM()
        self.released = []
        self.rag = make_rag(self.tmp, llm=self.llm, is_oom=lambda e: isinstance(e, OOM),
                            release_memory=lambda: self.released.append(1))
        self.rag.ingest_files([write_docx(os.path.join(self.tmp, "hr.docx"),
                                          "Employees get 28 vacation days per year.")], save=False)

    def test_invalid_citation_is_flagged(self):
        self.llm.reply = "Twenty-eight days [1][7]."
        res = self.rag.answer("vacation days employees")
        self.assertEqual(res["invalid_citations"], [7])
        self.assertIn("[7]", res["meta"])

    def test_second_oom_gives_message_not_crash(self):
        def always_oom(messages):
            raise OOM()
        self.llm.reply = always_oom
        res = self.rag.answer("vacation days employees")
        self.assertIn("out of GPU memory", res["answer"])

    def test_memory_not_released_after_every_question(self):
        self.rag.answer("vacation days employees")
        self.assertEqual(self.released, [])

    def test_truncation_warning(self):
        self.rag.embedder.count_too_long = lambda texts: len(texts)
        log = self.rag.ingest_files([write_docx(os.path.join(self.tmp, "b.docx"), "Beta.")], save=False)
        self.assertIn("longer than", log)


class SmallFixesTests(TempDirMixin, unittest.TestCase):
    def test_collect_docs_skips_word_lock_files(self):
        d = os.path.join(self.tmp, "docs")
        write_docx(os.path.join(d, "a.docx"), "x")
        open(os.path.join(d, "~$a.docx"), "wb").write(b"lock")
        self.assertEqual([os.path.basename(p) for p in collect_docs(d)], ["a.docx"])

    def test_parse_auth(self):
        self.assertEqual(parse_auth("me:pa:ss"), ("me", "pa:ss"))
        self.assertIsNone(parse_auth(None))
        with self.assertRaises(ValueError):
            parse_auth("nopassword")

    def test_cli_rejects_missing_docs_path(self):
        import main
        with self.assertRaises(SystemExit):
            main.parse_args(["--docs", os.path.join(self.tmp, "nope")])


if __name__ == "__main__":
    unittest.main()
