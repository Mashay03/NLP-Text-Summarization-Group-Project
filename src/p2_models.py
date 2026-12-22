"""Model loading and generation, shared by run_model.py and app/app.py."""
import gc
import json
import re
import time

import torch

from prompts import build_messages, clean_output

LANGS = {"en": "English", "id": "Indonesian"}
MODELS = {
    "qwen": "Qwen/Qwen3-4B-Instruct-2507",
    "gemma": "google/gemma-3-4b-it",  # gated: accept the licence on Hugging Face first
    "mt5": "csebuetnlp/mT5_multilingual_XLSum",
}
MT5_MAX_INPUT = 512
LLM_SETTINGS = dict(max_new_tokens=64, do_sample=False)  # same for both LLMs
MT5_SETTINGS = dict(max_length=84, num_beams=4, no_repeat_ngram_size=2)  # from the model card

# ponytail: regex sentence splitter, only knows these abbreviations. Swap in
# nltk punkt if Lead-1 outputs look cut short.
_SENTENCE_END = re.compile(
    r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\bProf)(?<!\bNo)(?<!\b[A-Z])"
    r"[.!?][\"'”’)]*\s+(?=[\"'“‘(]?[A-Z0-9])"
)


def lead1(text):
    """Lead-1 baseline: the first sentence of the article."""
    m = _SENTENCE_END.search(text)
    return text[: m.end()].strip() if m else text.strip()


def load_examples(lang, shots):
    if shots == 0:
        return []
    with open(f"data/processed/fewshot_{lang}.json", encoding="utf-8") as f:
        examples = json.load(f)
    if len(examples) < shots:
        raise ValueError(f"only {len(examples)} few-shot examples for '{lang}', {shots} requested")
    return examples[:shots]


class Summariser:
    """One loaded model. Call it with an article to get a summary and its cost."""

    def __init__(self, key, device=None):
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

        self.key = key
        self.seq2seq = key == "mt5"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # float16 can overflow in Gemma 3 and mT5 and give empty or garbled text.
        # bfloat16 avoids that at the same memory cost. A T4 only emulates it, so it
        # is slower, but both LLMs pay the same price. mT5 is small enough for float32.
        dtype = torch.float32 if self.seq2seq else torch.bfloat16
        self.settings = dict(MT5_SETTINGS if self.seq2seq else LLM_SETTINGS)
        start = time.perf_counter()
        cls = AutoModelForSeq2SeqLM if self.seq2seq else AutoModelForCausalLM
        self.revision = "2437a524effdbadc327ced84595508f1e32025b3" if self.seq2seq else None
        self.tok = AutoTokenizer.from_pretrained(MODELS[key], revision=self.revision)
        self.model = cls.from_pretrained(MODELS[key], revision=self.revision,
                                         torch_dtype=dtype).to(self.device).eval()
        self.load_s = time.perf_counter() - start
        self.dtype = str(dtype).removeprefix("torch.")
        self.gpu = (torch.cuda.get_device_name(0) if self.device == "cuda" else
                    "AMD Radeon Pro 5500M (PyTorch MPS)" if self.device == "mps" else "cpu")
        self.observed_gpu_mem_gb = None
        self.engine = "PyTorch Transformers"
        self.memory_reader = torch.mps.driver_allocated_memory if self.device == "mps" else None
        self.memory_measurement = ("PyTorch MPS driver allocation, sampled every 0.25 s"
                                   if self.device == "mps" else "PyTorch CUDA peak allocated"
                                   if self.device == "cuda" else "unavailable")

    @torch.inference_mode()
    def __call__(self, text, lang, examples=()):
        if self.seq2seq:
            enc = self.tok(text, return_tensors="pt", truncation=True, max_length=MT5_MAX_INPUT)
        else:
            enc = self.tok.apply_chat_template(
                build_messages(text, lang, examples),
                add_generation_prompt=True, return_tensors="pt", return_dict=True)
        enc = enc.to(self.device)

        self._sync()
        start = time.perf_counter()
        out = self.model.generate(**enc, **self.settings)
        self._sync()
        seconds = time.perf_counter() - start
        if self.device == "mps":
            observed = torch.mps.driver_allocated_memory() / 1e9
            self.observed_gpu_mem_gb = max(self.observed_gpu_mem_gb or 0, observed)

        # Seq2seq output begins with a start token; causal output begins with the prompt.
        n_in = enc["input_ids"].shape[1]
        new = out[0][1:] if self.seq2seq else out[0][n_in:]
        raw = self.tok.decode(new, skip_special_tokens=True)
        return dict(summary=raw.strip() if self.seq2seq else clean_output(raw),
                    seconds=seconds, input_tokens=n_in, output_tokens=len(new))

    def _sync(self):
        """Wait for the GPU, so that timings cover the whole computation."""
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    def reset_peak(self):
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def peak_gb(self):
        return round(torch.cuda.max_memory_allocated() / 1e9, 2) if self.device == "cuda" else None

    def unload(self):
        """Free GPU memory. A T4 cannot hold both LLMs at once."""
        self.model = None
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()
