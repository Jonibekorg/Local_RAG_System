import json, os, unittest

from helpers import FakeLLM, TempDirMixin, make_rag, write_docx
from rag.accuracy import CachedLLM, check_evidence, grade, has_facts, load_questions, run_accuracy, summarize
from rag.config import NOT_FOUND
from rag.loader import collect_docs

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
Q = {"id": "a", "lang": "en", "type": "single", "question": "How many remote days?", "reference": "3 days",
     "answer_has": [["3 days", "three days"]], "evidence": [{"file": "a.docx", "quote": "up to three days"}]}
NO = dict(Q, id="b", type="unanswerable", answer_has=[], evidence=[])


def result(answer, cited=(1,), text="Staff may work up to  three days remotely."):
    sources = [{"file": "a.docx", "text": text, "cited": 1 in cited},
               {"file": "b.docx", "text": "up to three days", "cited": 2 in cited}]
    return {"answer": answer, "sources": sources, "invalid_citations": []}


class GradeTests(unittest.TestCase):
    def test_correct_answer(self):
        self.assertEqual(grade(Q, result("Three days [1].")),
                         {"retrieval": True, "answer": True, "citation": True, "refused": False})

    def test_citation_number_is_not_an_answer(self):
        q = dict(Q, answer_has=[["3"]])
        self.assertFalse(grade(q, result("Two days [3]."))["answer"])

    def test_numbers_match_whole(self):
        for expected, text, ok in [("10", "100 days", False), ("4.5", "14.5 hours", False), ("5", "4.5 hours", False),
                                   ("160", "160 EUR.", True), ("0,35", "0,35 EUR", True), ("10", "10,5", False)]:
            q = dict(Q, answer_has=[[expected]])
            self.assertEqual(grade(q, result(text))["answer"], ok, (expected, text))

    def test_number_formatting_does_not_hide_a_fact(self):
        for expected, text, ok in [("1200", "1,200 EUR", True), ("1200", "1 200 EUR", True), ("105", "105.00 EUR", True),
                                   ("105", "**105** EUR", True), ("200", "1 200 EUR", False), ("0.30", "0.30 EUR", True)]:
            self.assertEqual(has_facts(dict(Q, answer_has=[[expected]]), text), ok, (expected, text))

    def test_either_of_two_equal_quotes_is_enough(self):
        other = {"file": "c.docx", "quote": "not shown"}
        self.assertTrue(grade(dict(Q, evidence=[[other, Q["evidence"][0]]]), result("Three days [1]."))["citation"])
        self.assertFalse(grade(dict(Q, evidence=[other, Q["evidence"][0]]), result("Three days [1]."))["citation"])

    def test_every_fact_group_is_needed(self):
        q = dict(Q, answer_has=[["4.5"], ["45"]])
        self.assertFalse(grade(q, result("After 4.5 hours"))["answer"])
        self.assertTrue(grade(q, result("After 4.5 hours, 45 minutes"))["answer"])

    def test_uzbek_apostrophes_are_equal(self):
        q = dict(Q, answer_has=[["to'rt yarim"]])
        self.assertTrue(grade(q, result("to‘rt yarim soat"))["answer"])

    def test_right_text_in_wrong_file_is_not_evidence(self):
        g = grade(Q, result("Three days [2].", cited=(2,)))
        self.assertTrue(g["answer"])
        self.assertFalse(g["citation"])
        self.assertFalse(grade(Q, result("Three days [2].", text="other"))["retrieval"])

    def test_refusals(self):
        wrong = grade(Q, result(NOT_FOUND, cited=()))
        self.assertEqual((wrong["answer"], wrong["refused"], wrong["citation"]), (False, True, None))
        self.assertTrue(grade(NO, result(NOT_FOUND))["answer"])
        self.assertFalse(grade(NO, result("5% [1]."))["answer"])


class RunTests(TempDirMixin, unittest.TestCase):
    def write(self, *rows):
        path = os.path.join(self.tmp, "q.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r) for r in rows))
        return path

    def test_invalid_questions_are_rejected(self):
        for rows in ([Q, Q], [dict(Q, type="x")], [dict(Q, evidence=[])], [dict(NO, answer_has=[["1"]])],
                     [{"id": "x"}]):
            with self.assertRaises(ValueError):
                load_questions(self.write(*rows))

    def test_run_and_summary(self):
        rag = make_rag(self.tmp, FakeLLM("Three days [1]."))
        rag.ingest_files([write_docx(os.path.join(self.tmp, "d", "a.docx"),
                                     "How many remote days? Staff may work up to three days remotely.")], save=False)
        s = summarize(run_accuracy(rag, load_questions(self.write(Q, NO))))
        self.assertEqual(s["Correct (all questions)"], (1, 2))
        self.assertEqual(s["Evidence retrieved"], (1, 1))
        self.assertEqual(s["Correct refusal (unanswerable)"], (0, 1))
        with self.assertRaises(ValueError):
            check_evidence([dict(Q, evidence=[{"file": "a.docx", "quote": "typo"}])], rag.store.chunks)

    def test_cache_calls_llm_once_per_prompt(self):
        llm = FakeLLM()
        cached = CachedLLM(llm, os.path.join(self.tmp, "cache"))
        a, b = [{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]
        self.assertEqual(cached.generate(a), cached.generate(a))
        cached.generate(b)
        self.assertEqual((len(llm.calls), cached.name), (2, llm.name))

    def test_shipped_questions_match_the_corpus(self):
        rag = make_rag(self.tmp)
        rag.ingest_files(collect_docs(os.path.join(ROOT, "eval", "corpus")), save=False)
        questions = load_questions(os.path.join(ROOT, "eval", "questions.jsonl"))
        check_evidence(questions, rag.store.chunks)
        for q in questions:                                # the reference answer must pass its own check
            self.assertTrue(has_facts(q, q["reference"]), q["id"])


if __name__ == "__main__":
    unittest.main()
