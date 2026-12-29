import os, unittest
from helpers import TempDirMixin, FakeLLM, make_rag, write_docx

from rag.config import NOT_FOUND
from rag.pipeline import _build_messages


class OOM(Exception):
    pass


class AnswerTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.llm = FakeLLM()
        self.rag = make_rag(self.tmp, llm=self.llm, is_oom=lambda e: isinstance(e, OOM))
        self.rag.cfg["MIN_SCORE"] = 0.2
        p = write_docx(os.path.join(self.tmp, "hr.docx"), "Employees get 28 vacation days per year.",
                       "Parking is free for all staff.", heading="Benefits")
        self.rag.ingest_files([p], save=False)

    def test_empty_question_and_index(self):
        self.assertEqual(self.rag.answer("  ")["answer"], "Please type a question.")
        self.rag.reset()
        self.assertIn("index is empty", self.rag.answer("vacation?")["answer"])

    def test_answer_with_sources_and_prompt(self):
        res = self.rag.answer("How many vacation days do employees get?")
        self.assertEqual(res["answer"], "The answer is here [1].")
        self.assertTrue(res["sources"][0]["cited"])
        prompt = self.llm.calls[0][1]["content"]
        self.assertIn("[1] Source: hr.docx — Benefits", prompt)
        self.assertIn("Question: How many vacation days", prompt)

    def test_low_score_skips_llm(self):
        res = self.rag.answer("zebra quantum xylophone")
        self.assertEqual(res["answer"], NOT_FOUND)
        self.assertEqual(self.llm.calls, [])

    def test_not_found_is_normalised(self):
        self.llm.reply = "Sorry, I could not find this in the documents."
        self.assertEqual(self.rag.answer("vacation days employees")["answer"], NOT_FOUND)

    def test_oom_retry_with_fewer_passages(self):
        def reply(messages):
            if len(self.llm.calls) == 1:
                raise OOM()
            return "Retried [1]."
        self.llm.reply = reply
        res = self.rag.answer("vacation days employees")
        self.assertEqual(res["answer"], "Retried [1].")
        self.assertEqual(len(self.llm.calls), 2)

    def test_other_errors_propagate(self):
        def boom(messages):
            raise ValueError("boom")
        self.llm.reply = boom
        with self.assertRaises(ValueError):
            self.rag.answer("vacation days employees")

    def test_prompt_respects_context_budget(self):
        fixed = len(self.llm.tokenizer.apply_chat_template(_build_messages("vacation", [])))
        self.llm.ctx_limit = fixed + self.rag.cfg["MAX_NEW_TOKENS"] + 16 + 200    # ~200 tokens for passages
        long = write_docx(os.path.join(self.tmp, "long.docx"), " ".join(["vacation"] * 400))
        self.rag.ingest_files([long], save=False)
        messages, used = self.rag.build_prompt("vacation", self.rag.retrieve("vacation", 5, False))
        n = len(self.llm.tokenizer.apply_chat_template(messages))
        self.assertLessEqual(n + self.rag.cfg["MAX_NEW_TOKENS"], self.llm.ctx_limit)
        self.assertTrue(used)                         # the 400-word passage was cut to fit, not dropped
        self.assertIn(" …", messages[1]["content"])


if __name__ == "__main__":
    unittest.main()
