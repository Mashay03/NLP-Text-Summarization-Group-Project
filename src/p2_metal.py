"""Generate fresh P2 Qwen summaries with the local VRAM16 Metal runtime."""
import argparse
import ctypes as c
import hashlib
import sys
import time
from pathlib import Path

from p2_run import run_language
from prompts import build_messages, clean_output
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metal.runtime import Radeon, forward, fp32, load, revision


class MetalQwen:
    key = "qwen"
    engine = "VRAM16 Metal"
    dtype = "INT4 weights, float32 accumulation"

    def __init__(self):
        from transformers import AutoTokenizer
        start = time.perf_counter()
        self.revision = revision
        self.tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507",
                                                  revision=revision, local_files_only=True)
        self.gpu_runtime = Radeon(True, 36)
        self.gpu = self.gpu_runtime.name + " (Metal)"
        self.gpu_runtime.grouped = False
        lib = self.gpu_runtime.lib
        lib.set_quant_fast(3)
        lib.set_quant_rows(16)
        self.weights = load(self.gpu_runtime, 36, quantized=True)
        blocks = self.weights["model.embed_tokens"].blocks
        heads = (c.c_void_p * len(blocks))(*(h for h, _ in blocks))
        rows = (c.c_uint * len(blocks))(*(n for _, n in blocks))
        lib.init_token_head.argtypes = [c.c_void_p, c.c_void_p, c.c_uint, c.c_void_p]
        lib.split_token.argtypes = [c.c_void_p, c.c_void_p, c.c_uint, c.POINTER(c.c_int)]
        lib.pin_decode.argtypes = [c.c_void_p]
        if lib.init_token_head(heads, rows, len(blocks), self.weights["model.norm"].ctypes.data):
            raise RuntimeError("Could not initialize vocabulary projection")
        names = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                 "mlp.gate", "mlp.up", "mlp.down")
        self.layers = (c.c_void_p * 252)(*(self.weights[f"model.layers.{i}.{n}_proj"].handles[0]
                                          for i in range(36) for n in names))
        if lib.pin_decode(self.layers):
            raise RuntimeError("Could not pin resident Qwen weights")

        def decode(x, offset):
            token = c.c_int()
            if lib.split_token(self.layers, x.ctypes.data, offset, c.byref(token)):
                raise RuntimeError("Metal decode failed")
            return token.value

        self.weights["_token"] = decode
        self.settings = dict(max_new_tokens=64, do_sample=False, dtype=self.dtype,
                             quantization="signed INT4, FP32 scale per 64 weights",
                             context_limit=1024, prefill_chunk_tokens=128, backend=self.engine)
        digest = hashlib.sha256()
        for path in sorted((ROOT / "metal").rglob("*")):
            if path.is_file() and path.suffix in (".py", ".mm", ".inc", ".swift", ".h", ".sh") and ".build" not in path.parts and "__pycache__" not in path.parts:
                digest.update(str(path.relative_to(ROOT)).encode())
                digest.update(path.read_bytes())
        for path in (ROOT / "metal" / "project.dylib", ROOT / "metal" / ".build" / "libVRAM16.dylib"):
            digest.update(path.read_bytes())
        digest.update(Path(__file__).read_bytes())
        self.runner_sha256 = digest.hexdigest()
        self.observed_gpu_mem_gb = None
        self.memory_reader = lambda: self.gpu_runtime.stats()["metal_allocated"]
        self.memory_measurement = "Metal device allocation, sampled every 0.25 s"
        self.load_s = time.perf_counter() - start

    def __call__(self, text, lang):
        ids = self.tok.apply_chat_template(build_messages(text, lang), add_generation_prompt=True,
                                           tokenize=True)
        if len(ids) + 64 > 1024:
            raise ValueError(f"Prompt of {len(ids)} tokens exceeds the Metal context")
        start = time.perf_counter()
        cache = {}
        # Bound each Metal command buffer so long prompts avoid the GPU watchdog.
        for offset in range(0, len(ids) - 1, 128):
            chunk = ids[offset:min(offset + 128, len(ids) - 1)]
            embeddings = fp32(self.weights["embedding"][chunk])
            self.weights["_split"](embeddings, offset)
        token = forward([ids[-1]], len(ids) - 1, cache, self.weights)
        generated = [token]
        while token not in (151643, 151645) and len(generated) < 64:
            token = forward([token], len(ids) + len(generated) - 1, cache, self.weights)
            generated.append(token)
        seconds = time.perf_counter() - start
        observed = self.gpu_runtime.stats()["metal_allocated"] / 1e9
        self.observed_gpu_mem_gb = max(self.observed_gpu_mem_gb or 0, observed)
        return dict(summary=clean_output(self.tok.decode(generated, skip_special_tokens=True)),
                    seconds=seconds, input_tokens=len(ids), output_tokens=len(generated))

    def reset_peak(self):
        self.observed_gpu_mem_gb = None

    def peak_gb(self):
        return None

    def unload(self):
        self.gpu_runtime.lib.unpin_decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trial", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()
    model = MetalQwen()
    try:
        for lang in ("en", "id"):
            run_language(model, lang, trial=args.trial, root=ROOT)
    finally:
        model.unload()


if __name__ == "__main__":
    main()
