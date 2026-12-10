import os, sys, unittest, importlib.util
from helpers import TempDirMixin, make_rag, write_docx

HAS_GRADIO = importlib.util.find_spec("gradio") is not None
HAS_MPL = importlib.util.find_spec("matplotlib") is not None


@unittest.skipUnless(HAS_GRADIO, "gradio not installed")
class UITests(TempDirMixin, unittest.TestCase):
    def test_ui_builds_and_handlers_share_one_queue(self):
        from rag.ui import build_ui
        rag = make_rag(self.tmp)
        rag.ingest_files([write_docx(os.path.join(self.tmp, "a.docx"), "Alpha text.")], save=False)
        demo = build_ui(rag)
        fns = demo.fns.values() if isinstance(demo.fns, dict) else demo.fns
        ids = {f.concurrency_id for f in fns}
        self.assertEqual(ids, {"rag"})


class CLITests(unittest.TestCase):
    def test_parse_args(self):
        import main
        a = main.parse_args(["--demo", "--evaluate", "--reranker"])
        self.assertTrue(a.demo and a.evaluate and a.reranker)

    def test_package_core_does_not_import_torch(self):
        import rag.pipeline, rag.evaluate, rag.ui  # noqa: F401
        self.assertNotIn("torch", sys.modules)


@unittest.skipUnless(HAS_MPL, "matplotlib not installed")
class EvaluateTests(TempDirMixin, unittest.TestCase):
    def test_demo_self_test_and_chart(self):
        from rag.evaluate import run_evaluation
        rag = make_rag(self.tmp)
        rag.llm.reply = "Employees may work remotely two days per week [1]."
        rag.build_index([], force_demo=True)
        png = os.path.join(self.tmp, "eval.png")
        res = run_evaluation(rag, out_png=png)
        self.assertTrue(os.path.getsize(png) > 0)
        self.assertEqual(res["labels"][-1], "determinism")
        self.assertTrue(res["passed"][0])            # remote-work passage retrieved


if __name__ == "__main__":
    unittest.main()
