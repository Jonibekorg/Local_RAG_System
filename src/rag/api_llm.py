"""Hosted LLM backend: Qwen (or any chat model) through an OpenAI-compatible API.

Use it where there is no GPU, e.g. a deployed app (Hugging Face Spaces, Render, ...). It has the same
interface as rag.models.LocalLLM, so the pipeline does not change:
    .name, .tokenizer, .ctx_limit, .generate(messages) -> (text, n_prompt, n_new), .unload()

Only the tokenizer of CONFIG["LLM_MODEL"] is downloaded (a few MB, no weights, no torch). The pipeline
uses it to size chunks and keep prompts inside the context budget, so indexes built with the local
backend stay valid.

Settings (environment variables override CONFIG):
    LLM_API_KEY    required, never put it in the code or the repo (.env / host "secrets")
    LLM_BASE_URL   default https://openrouter.ai/api/v1  (DashScope, Groq, HF router … also work)
    LLM_API_MODEL  default a free Qwen model on OpenRouter
    LLM_REASONING_EFFORT  optional, e.g. "none" to switch off thinking (Groq's Qwen models)

Privacy: unlike the local backend, the retrieved passages of your documents are sent to the provider.
"""
import os, re

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)      # some hosts return the reasoning inside the answer


class ApiLLM:
    is_remote = True

    def __init__(self, cfg, model=None, client=None, tokenizer=None):
        """client / tokenizer can be injected (tests); otherwise they are created from cfg + env."""
        self.cfg = cfg
        self.name = model or os.getenv("LLM_API_MODEL") or cfg["LLM_API_MODEL"]
        self.ctx_limit = cfg["CONTEXT_WINDOW_CAP"]
        self.tokenizer = tokenizer if tokenizer is not None else self._load_tokenizer(cfg["LLM_MODEL"])
        self.client = client if client is not None else self._make_client(cfg)
        print(f"LLM: {self.name} via API ({self.base_url}) · context budget {self.ctx_limit} tokens")

    @property
    def base_url(self):
        return str(getattr(self.client, "base_url", "")).rstrip("/") or "custom client"

    @staticmethod
    def _load_tokenizer(name):
        from transformers import AutoTokenizer
        print(f"⏳ Loading tokenizer of {name} (no model weights) …")
        return AutoTokenizer.from_pretrained(name)

    @staticmethod
    def _make_client(cfg):
        key = os.getenv("LLM_API_KEY", "").strip()
        if not key:
            raise RuntimeError(
                "LLM_BACKEND=api needs an API key in the LLM_API_KEY environment variable "
                "(put it in .env locally, or in your host's Secrets). Free key: https://openrouter.ai/keys")
        from openai import OpenAI
        return OpenAI(base_url=os.getenv("LLM_BASE_URL") or cfg["LLM_BASE_URL"], api_key=key,
                      timeout=cfg.get("API_TIMEOUT_S", 60), max_retries=cfg.get("API_MAX_RETRIES", 3))

    @staticmethod
    def _extra():
        effort = os.getenv("LLM_REASONING_EFFORT", "").strip()
        return {"extra_body": {"reasoning_effort": effort}} if effort else {}

    def generate(self, messages):
        resp = self.client.chat.completions.create(
            model=self.name,
            messages=messages,
            temperature=0,                              # as close to greedy as an API allows
            max_tokens=self.cfg["MAX_NEW_TOKENS"],
            **self._extra(),
        )
        if not getattr(resp, "choices", None):
            raise RuntimeError(f"The API returned no answer (model {self.name}). Check the model name and your quota.")
        text = _THINK_RE.sub("", resp.choices[0].message.content or "").strip()
        usage = getattr(resp, "usage", None)
        n_in = getattr(usage, "prompt_tokens", None) or 0
        n_out = getattr(usage, "completion_tokens", None) or 0
        return text, n_in, n_out

    def unload(self):
        pass                                            # nothing held in memory but the tokenizer
