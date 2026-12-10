"""API backend (rag.api_llm.ApiLLM) with a fake OpenAI client: no network, no GPU, no torch."""
import os, sys, unittest
from types import SimpleNamespace
from unittest import mock

from helpers import TempDirMixin, make_rag, write_docx, FakeTokenizer
from rag.config import CONFIG, NOT_FOUND
from rag.api_llm import ApiLLM


class FakeCompletions:
    def __init__(self, reply="Employees may work remotely two days per week [1].", usage=(120, 12)):
        self.reply, self.usage, self.calls = reply, usage, []

    def create(self, **kw):
        self.calls.append(kw)
        usage = SimpleNamespace(prompt_tokens=self.usage[0], completion_tokens=self.usage[1]) if self.usage else None
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))], usage=usage)


class FakeClient:
    base_url = "https://fake.example/v1/"

    def __init__(self, **kw):
        self.completions = FakeCompletions(**kw)
        self.chat = SimpleNamespace(completions=self.completions)


def make_api_llm(**kw):
    return ApiLLM(dict(CONFIG), client=FakeClient(**kw), tokenizer=FakeTokenizer())


class ApiLLMTests(unittest.TestCase):
    def test_generate_sends_messages_greedy_and_returns_usage(self):
        llm = make_api_llm()
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
        text, n_in, n_out = llm.generate(msgs)
        call = llm.client.completions.calls[0]
        self.assertEqual(call["messages"], msgs)
        self.assertEqual(call["temperature"], 0)
        self.assertEqual(call["max_tokens"], CONFIG["MAX_NEW_TOKENS"])
        self.assertEqual(call["model"], llm.name)
        self.assertEqual((n_in, n_out), (120, 12))
        self.assertTrue(text.startswith("Employees"))

    def test_missing_usage_and_empty_content_do_not_crash(self):
        llm = make_api_llm(reply=None, usage=None)
        self.assertEqual(llm.generate([{"role": "user", "content": "q"}]), ("", 0, 0))

    def test_missing_key_gives_clear_error(self):
        with mock.patch.dict(os.environ, {"LLM_API_KEY": ""}):
            with self.assertRaises(RuntimeError) as cm:
                ApiLLM(dict(CONFIG), tokenizer=FakeTokenizer())
        self.assertIn("LLM_API_KEY", str(cm.exception))

    def test_model_from_env_overrides_config(self):
        with mock.patch.dict(os.environ, {"LLM_API_MODEL": "qwen/some-other:free"}):
            self.assertEqual(make_api_llm().name, "qwen/some-other:free")

    def test_backend_validation(self):
        from rag.pipeline import RAG
        with self.assertRaises(ValueError):
            RAG.load(dict(CONFIG, LLM_BACKEND="gpu-cloud"))


class ApiPipelineTests(TempDirMixin, unittest.TestCase):
    def test_answer_through_api_backend(self):
        llm = make_api_llm()
        rag = make_rag(self.tmp, llm=llm)
        rag.ingest_files([write_docx(os.path.join(self.tmp, "hr.docx"),
                                     "Employees may work remotely two days per week.")], save=False)
        res = rag.answer("How many days can employees work remotely?")
        self.assertIn("two days", res["answer"])
        self.assertTrue(res["sources"][0]["cited"])
        self.assertIn(llm.name.split("/")[-1], res["meta"])
        self.assertEqual(len(llm.client.completions.calls), 1)

    def test_switch_llm_keeps_client_and_tokenizer(self):
        llm = make_api_llm()
        rag = make_rag(self.tmp, llm=llm)
        rag.switch_llm("qwen/qwen-other:free")
        self.assertEqual(rag.llm.name, "qwen/qwen-other:free")
        self.assertIs(rag.llm.client, llm.client)
        self.assertIs(rag.llm.tokenizer, llm.tokenizer)

    def test_off_topic_question_skips_the_api(self):
        llm = make_api_llm()
        rag = make_rag(self.tmp, llm=llm)
        rag.ingest_files([write_docx(os.path.join(self.tmp, "hr.docx"), "Vacation is 28 days.")], save=False)
        res = rag.answer("zzz qqq xxx")
        self.assertEqual(res["answer"], NOT_FOUND)
        self.assertEqual(llm.client.completions.calls, [])        # saves free-tier requests

    def test_api_backend_does_not_import_torch(self):
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
