"""Model wrappers: the only module that imports torch / transformers / sentence-transformers.

The pipeline (rag.pipeline.RAG) talks to these objects through a small interface, so tests can pass
fakes instead:
    LocalLLM:      (or rag.api_llm.ApiLLM) .name, .tokenizer, .ctx_limit, .generate(messages) -> (text, n_prompt, n_new)
    LocalEmbedder: .name, .dim, .embed_passages(texts), .embed_query(text)
    LazyReranker:  .predict(pairs) -> scores, .unload()
"""
import gc, os, warnings
import numpy as np
import torch

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # embedder / reranker also run on CPU (API backend)


def free_memory():
    """Release Python garbage and cached CUDA blocks."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def is_oom(exc):
    return isinstance(exc, torch.cuda.OutOfMemoryError)


def vram_report(tag=""):
    if not torch.cuda.is_available():
        try:
            import psutil
            vm = psutil.virtual_memory()
            print(f"[RAM {tag}] used {vm.used/1024**3:.1f} / {vm.total/1024**3:.1f} GB (no GPU)")
        except Exception:
            pass
        return
    free_b, total_b = torch.cuda.mem_get_info()
    alloc = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    msg = (f"[VRAM {tag}] allocated {alloc:.2f} GB · reserved {reserved:.2f} GB · "
           f"free {free_b/1024**3:.2f} / {total_b/1024**3:.2f} GB")
    try:
        import psutil
        vm = psutil.virtual_memory()
        msg += f" | RAM used {vm.used/1024**3:.1f} / {vm.total/1024**3:.1f} GB"
    except Exception:
        pass
    print(msg)


def require_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("No NVIDIA GPU detected. Run notebooks/experiments.ipynb on Colab (T4 GPU) instead.")
    torch.manual_seed(0)
    print(f"GPU: {torch.cuda.get_device_name(0)} · torch {torch.__version__} · CUDA {torch.version.cuda}")


# ──────── LLM (4-bit NF4, greedy) ────────
class LocalLLM:
    def __init__(self, names, cfg):
        """Load the first model of `names` that fits (4-bit NF4) and force greedy decoding."""
        self.cfg = cfg
        self.tokenizer, self.model, self.name = self._load(list(names))
        self._configure_greedy()
        self.ctx_limit = min(getattr(self.model.config, "max_position_embeddings", 32768), cfg["CONTEXT_WINDOW_CAP"])
        print(f"LLM: {self.name} · context budget {self.ctx_limit} tokens (prompt + {cfg['MAX_NEW_TOKENS']} answer)")

    def _load(self, names):
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,    # T4 has no fast bfloat16
        )
        free_gb = torch.cuda.mem_get_info()[0] / 1024**3
        if len(names) > 1 and free_gb < self.cfg["MIN_FREE_VRAM_FOR_MAIN_LLM_GB"]:
            print(f"⚠️ Only {free_gb:.1f} GB VRAM free → using fallback {names[1]}")
            names = names[1:]
        for name in names:
            model = None
            try:
                print(f"⏳ Loading {name} (4-bit NF4) …")
                tok = AutoTokenizer.from_pretrained(name)
                model = AutoModelForCausalLM.from_pretrained(
                    name,
                    quantization_config=bnb,
                    device_map={"": 0},
                    dtype=torch.float16,               # `torch_dtype` is deprecated since transformers 4.56
                    low_cpu_mem_usage=True,
                )
                model.eval()
                return tok, model, name
            except Exception as e:
                print(f"⚠️ Could not load {name}: {type(e).__name__}: {str(e)[:300]}")
                del model
                free_memory()
        raise RuntimeError("No LLM could be loaded. Restart the runtime (Runtime → Restart session) and try again.")

    def _configure_greedy(self):
        """temperature = 0 ⇒ greedy. Overwrite Qwen's default sampling config (do_sample=True, T=0.7)."""
        g, tok = self.model.generation_config, self.tokenizer
        g.do_sample = False
        g.temperature = None
        g.top_p = None
        g.top_k = None
        g.repetition_penalty = self.cfg["REPETITION_PENALTY"]
        g.max_new_tokens = self.cfg["MAX_NEW_TOKENS"]
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        g.pad_token_id = tok.pad_token_id

    def generate(self, messages):
        tok = self.tokenizer
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        with torch.inference_mode():
            inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.cfg["MAX_NEW_TOKENS"],
                do_sample=False,                       # temperature = 0 → greedy, deterministic
                repetition_penalty=self.cfg["REPETITION_PENALTY"],
                pad_token_id=tok.pad_token_id,
            )
        n_in = inputs["input_ids"].shape[1]
        new = out[0, n_in:]
        return tok.decode(new, skip_special_tokens=True).strip(), n_in, len(new)

    def unload(self):
        self.model = None
        free_memory()


# ──────── Embedder ────────
class LocalEmbedder:
    def __init__(self, cfg):
        from sentence_transformers import SentenceTransformer
        for name in [cfg["EMBED_MODEL"], cfg["EMBED_FALLBACK"]]:
            model = None
            try:
                print(f"⏳ Loading embedder {name} …")
                model = SentenceTransformer(name, device=DEVICE)
                if DEVICE == "cuda":
                    model.half()                       # fp16 only on GPU; CPU stays fp32
                model.max_seq_length = 1024 if "bge-m3" in name.lower() else 512
                self.model, self.name = model, name
                break
            except Exception as e:
                print(f"⚠️ Could not load {name}: {type(e).__name__}: {str(e)[:300]}")
                del model
                free_memory()
        else:
            raise RuntimeError("No embedding model could be loaded.")
        self.dim = self.model.get_sentence_embedding_dimension()
        self.is_e5 = "e5" in self.name.lower()          # e5 needs 'query: ' / 'passage: ' prefixes
        print(f"Embedder: {self.name} · dim {self.dim}")

    def embed_passages(self, texts, batch_size=16):
        if self.is_e5:
            texts = ["passage: " + t for t in texts]
        v = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=len(texts) > 32)
        return np.ascontiguousarray(v, dtype="float32")

    def count_too_long(self, texts):
        """How many passages exceed the embedder's max_seq_length (their tail would be truncated).
        Chunk sizes are measured with the LLM tokenizer, so this can happen with the 512-token e5."""
        tok, limit = self.model.tokenizer, self.model.max_seq_length
        prefix = "passage: " if self.is_e5 else ""
        return sum(len(tok(prefix + t, add_special_tokens=True)["input_ids"]) > limit for t in texts)

    def embed_query(self, q):
        q = ("query: " + q) if self.is_e5 else q
        v = self.model.encode([q], normalize_embeddings=True, convert_to_numpy=True)
        return np.ascontiguousarray(v, dtype="float32")


# ──────── Reranker (optional, loaded on first use) ────────
class LazyReranker:
    def __init__(self, cfg):
        self.cfg, self.model = cfg, None

    def predict(self, pairs):
        if self.model is None:
            from sentence_transformers import CrossEncoder
            print(f"⏳ Loading reranker {self.cfg['RERANK_MODEL']} …")
            self.model = CrossEncoder(self.cfg["RERANK_MODEL"], device=DEVICE, max_length=1024)
            if DEVICE == "cuda":
                self.model.model.half()
            vram_report("after reranker")
        return self.model.predict(pairs, batch_size=8, show_progress_bar=False)

    def unload(self):
        """Frees ~1.1 GB of VRAM."""
        self.model = None
        free_memory()
