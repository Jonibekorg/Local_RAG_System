"""Torch-free embedder and tokenizer for small servers (the Vercel demo in api/index.py).

Same interface as rag.models, so the pipeline does not change. The embedder is
CONFIG["EMBED_FALLBACK"] (multilingual-e5-base) as an int8 ONNX export: about 280 MB, no GPU, no torch.
Files are downloaded from Hugging Face once per server instance and cached in a temp folder.
"""
import os, shutil, tempfile, urllib.request
import numpy as np

HUB = "https://huggingface.co/{repo}/resolve/main/{path}"
CACHE = os.path.join(tempfile.gettempdir(), "rag_models")


def hub_file(repo, path):
    """Local path of a Hugging Face file, downloaded on first use."""
    dst = os.path.join(CACHE, repo.replace("/", "--"), path.replace("/", "--"))
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dst))
        try:
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(HUB.format(repo=repo, path=path), timeout=60) as r:
                shutil.copyfileobj(r, out, 1 << 20)
            os.replace(tmp, dst)                 # a half-finished download never looks complete
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    return dst


class HubTokenizer:
    """The Qwen tokenizer without transformers: the three methods the pipeline uses."""
    def __init__(self, repo):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(hub_file(repo, "tokenizer.json"))

    def encode(self, text, add_special_tokens=False):
        return self.tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens=True):
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)   # Qwen's ChatML
        text += "<|im_start|>assistant\n" if add_generation_prompt else ""
        return self.encode(text) if tokenize else text


class OnnxEmbedder:
    """multilingual-e5 with mean pooling and normalized vectors, as sentence-transformers does it."""
    name = "intfloat/multilingual-e5-base"
    max_seq_length = 512

    def __init__(self, repo="Xenova/multilingual-e5-base", weights="onnx/model_quantized.onnx", dim=768):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.dim = dim
        self.tok = Tokenizer.from_file(hub_file(repo, "tokenizer.json"))
        self.tok.enable_truncation(self.max_seq_length)
        self.tok.no_padding()
        self.session = ort.InferenceSession(hub_file(repo, weights), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def _embed(self, text):
        ids = np.array([self.tok.encode(text).ids], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
        hidden = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        v = hidden[0].mean(axis=0)                # one text at a time, so there is no padding to mask out
        return v / np.linalg.norm(v)

    def embed_passages(self, texts, batch_size=1):
        return np.array([self._embed("passage: " + t) for t in texts], dtype="float32").reshape(len(texts), self.dim)

    def embed_query(self, q):
        return self._embed("query: " + q).astype("float32").reshape(1, -1)
