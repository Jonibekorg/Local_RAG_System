"""The Vercel API with fake models. Skipped where fastapi is not installed."""
import base64, io, os, sys, unittest

from helpers import FakeEmbedder, FakeLLM, FakeTokenizer, TempDirMixin, write_docx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "api"))
from rag.loader import make_demo_docx
try:
    from fastapi.testclient import TestClient
    import index as web
except (ImportError, RuntimeError):
    web = None


@unittest.skipIf(web is None, "fastapi not installed")
class WebApi(TempDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        web._hits.clear()
        os.environ.pop("LLM_API_KEY", None)
        web.Models._tokenizer, web.Models._embedder, web.Models._llm = FakeTokenizer(), FakeEmbedder(), FakeLLM()
        self.api = TestClient(web.app)

    def index(self, doc):
        vecs = []
        for i in range(0, len(doc["chunks"]), web.MAX_BATCH):
            r = self.api.post("/api/embed", json={"chunks": doc["chunks"][i:i + web.MAX_BATCH]})
            self.assertEqual(r.status_code, 200, r.text)
            vecs += r.json()["vectors"]
        return vecs

    def demo(self):
        p = make_demo_docx(os.path.join(self.tmp, "demo.docx"))
        return self.api.post("/api/parse?name=demo.docx", content=open(p, "rb").read()).json()

    def test_upload_then_ask(self):
        p = write_docx(os.path.join(self.tmp, "a.docx"), "Laptops are replaced every three years.", heading="Equipment")
        doc = self.api.post("/api/parse?name=a.docx", content=open(p, "rb").read()).json()
        self.assertEqual(doc["chunks"][0]["heading"], "Equipment")
        r = self.api.post("/api/ask", json={"question": "When are laptops replaced?", "chunks": doc["chunks"],
                                            "vectors": self.index(doc)}).json()
        self.assertEqual(r["answer"], "The answer is here [1].")
        self.assertTrue(r["sources"][0]["cited"])

    def test_demo_document(self):
        doc = self.demo()
        self.assertTrue(any(b["kind"] == "table" for b in doc["blocks"]))
        self.assertEqual([c["id"] for c in doc["chunks"]], list(range(len(doc["chunks"]))))

    def test_search_only_without_a_key(self):
        web.Models._llm = None
        doc = self.demo()
        r = self.api.post("/api/ask", json={"question": "Laptop budget", "chunks": doc["chunks"],
                                            "vectors": self.index(doc)}).json()
        self.assertIsNone(r["answer"])
        self.assertTrue(r["sources"])

    def test_bad_files(self):
        self.assertEqual(self.api.post("/api/parse", content=b"not a zip").status_code, 422)
        self.assertEqual(self.api.post("/api/parse", content=b"x" * (web.MAX_FILE + 1)).status_code, 413)

    def test_bad_vectors(self):
        c = [{"id": 0, "text": "x"}]
        for v in ("", "%%%", base64.b64encode(b"1234").decode()):
            r = self.api.post("/api/ask", json={"question": "q", "chunks": c, "vectors": [v]})
            self.assertEqual(r.status_code, 422, v)

    def test_llm_errors_are_explained(self):
        class Quota(Exception):
            status_code = 429
        def boom(_):
            raise Quota()
        web.Models._llm = FakeLLM(boom)
        doc = self.demo()
        r = self.api.post("/api/ask", json={"question": "Employees may work remotely up to two days per week", "chunks": doc["chunks"], "vectors": self.index(doc)})
        self.assertEqual(r.status_code, 503)
        self.assertIn("quota", r.json()["detail"])

    def test_rate_limit(self):
        codes = [self.api.post("/api/parse", content=b"no").status_code for _ in range(11)]
        self.assertEqual(codes[-1], 429)


if __name__ == "__main__":
    unittest.main()
