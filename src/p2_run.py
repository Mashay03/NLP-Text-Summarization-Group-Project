"""Run the P2 models on the fixed XL-Sum sets using the shared model code."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from memory_sample import MemorySampler, INTERVAL_S

MODEL_IDS = {
    "qwen": "Qwen/Qwen3-4B-Instruct-2507",
    "mt5": "csebuetnlp/mT5_multilingual_XLSum",
}
FIELDS = ["sample_id", "generated_summary", "inference_time_s", "output_tokens"]
LANGS = ("en", "id")
SOURCE_DIR = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_test(root, lang):
    path = Path(root) / "data" / "processed" / f"{lang}_test_200.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = [f"{lang}_{i:03d}" for i in range(200)]
    if [r.get("sample_id") for r in rows] != expected:
        raise ValueError(f"{path}: expected the 200 fixed IDs in their original order")
    if any(not r.get("text", "").strip() or not r.get("summary", "").strip() for r in rows):
        raise ValueError(f"{path}: an article or reference is empty")
    return path, rows


def read_outputs(path, expected_ids):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{path}: unexpected CSV columns")
        rows = list(reader)
    ids = [r.get("sample_id") for r in rows]
    if ids != expected_ids[:len(ids)] or len(ids) > len(expected_ids):
        raise ValueError(f"{path}: IDs are duplicated, out of order or outside the fixed set")
    for r in rows:
        try:
            seconds = float(r["inference_time_s"])
            tokens = int(r["output_tokens"])
            valid = math.isfinite(seconds) and seconds >= 0 and tokens >= 0
        except (KeyError, TypeError, ValueError):
            valid = False
        if not valid or r.get("generated_summary") is None or None in r:
            raise ValueError(f"{path}: malformed row; inspect the last saved row before resuming")
    return rows


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def make_signature(model, lang, data_path, trial):
    config = getattr(getattr(model, "model", None), "config", None)
    generation = getattr(getattr(model, "model", None), "generation_config", None)
    generation_config = json.loads(generation.to_json_string(use_diff=False)) if generation else None
    return {
        "model": MODEL_IDS[model.key],
        "lang": lang,
        "shots": 0,
        "split": "trial_first_10" if trial else "fixed_test_200",
        "data_sha256": digest(data_path),
        "source_sha256": {name: digest(SOURCE_DIR / name)
                          for name in ("p2_models.py", "prompts.py", "p2_run.py", "memory_sample.py")},
        "gpu": model.gpu,
        "dtype": model.dtype,
        "settings": model.settings,
        "model_revision": getattr(model, "revision", None) or getattr(config, "_commit_hash", None),
        "generation_config": generation_config,
        "torch_version": package_version("torch"),
        "transformers_version": package_version("transformers"),
        "engine": getattr(model, "engine", "PyTorch Transformers"),
        "runner_sha256": getattr(model, "runner_sha256", None),
        "memory_measurement": getattr(model, "memory_measurement", None),
    }


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_language(model, lang, trial=False, root=Path(".")):
    root = Path(root)
    data_path, articles = read_test(root, lang)
    if trial:
        articles = articles[:10]
    ids = [a["sample_id"] for a in articles]
    out_dir = root / ("trial/p2" if trial else "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model.key}_{lang}.csv"
    meta_path = path.with_name(path.stem + "_meta.json")
    done = read_outputs(path, ids)
    signature = make_signature(model, lang, data_path, trial)
    if path.exists() and not meta_path.exists():
        raise ValueError(f"{path}: missing metadata; preserve it and use a clean results folder")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("p2_signature") != signature:
            raise ValueError(f"{meta_path}: environment or source changed; use a clean results folder")
    else:
        meta = {"p2_signature": signature, "model": MODEL_IDS[model.key], "lang": lang,
                "shots": 0, "gpu": model.gpu, "settings": {**model.settings, "dtype": model.dtype},
                "peak_gpu_mem_gb": None, "model_load_times_s": [], "input_tokens_by_id": {},
                "memory_measurement": getattr(model, "memory_measurement", None),
                "memory_sample_interval_s": INTERVAL_S if getattr(model, "memory_reader", None) else None}
    if len(done) == len(articles):
        print(f"{model.key}/{lang}: already complete ({len(done)})", flush=True)
        return

    # Warm-up is excluded from recorded inference time.
    model(articles[len(done)]["text"], lang)
    model.reset_peak()
    meta["model_load_s"] = round(model.load_s, 3)
    meta["model_load_times_s"].append(round(model.load_s, 3))
    meta["completed_rows"] = len(done)
    write_json(meta_path, meta)
    print(f"{model.key}/{lang}: {len(done)}/{len(articles)} complete", flush=True)
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if stream.tell() == 0:
            writer.writeheader()
            stream.flush()
        for index in range(len(done), len(articles)):
            article = articles[index]
            with MemorySampler(getattr(model, "memory_reader", None)) as memory:
                result = model(article["text"], lang)
            writer.writerow({"sample_id": article["sample_id"],
                             "generated_summary": result["summary"],
                             "inference_time_s": round(result["seconds"], 4),
                             "output_tokens": result["output_tokens"]})
            stream.flush()
            meta["input_tokens_by_id"][article["sample_id"]] = result["input_tokens"]
            meta["completed_rows"] = index + 1
            if getattr(model, "observed_gpu_mem_gb", None) is not None:
                meta["observed_driver_mem_gb"] = round(model.observed_gpu_mem_gb, 3)
            old_peak, new_peak = meta["peak_gpu_mem_gb"], model.peak_gb()
            if memory.peak_gb is not None:
                new_peak = max(new_peak or 0, memory.peak_gb)
            if new_peak is not None:
                meta["peak_gpu_mem_gb"] = max(old_peak or 0, new_peak)
            counts = [meta["input_tokens_by_id"][i] for i in ids[:index + 1]
                      if i in meta["input_tokens_by_id"]]
            meta["mean_input_tokens"] = round(sum(counts) / len(counts), 1) if len(counts) == index + 1 else None
            write_json(meta_path, meta)
            if (index + 1) % 25 == 0 or index + 1 == len(articles):
                print(f"  {index + 1}/{len(articles)} saved", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_IDS)
    parser.add_argument("--lang", choices=(*LANGS, "both"), default="both")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda",
                        help="execution device recorded in metadata")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trial", action="store_true", help="first 10 fixed articles, saved separately")
    mode.add_argument("--full", action="store_true", help="all 200 fixed articles per language")
    mode.add_argument("--check-data", action="store_true", help="check the fixed inputs without loading a model")
    args = parser.parse_args()
    if args.check_data:
        for lang in LANGS:
            path, rows = read_test(Path("."), lang)
            print(f"{path}: {len(rows)} rows; sha256 {digest(path)}")
        return
    if not args.model or not (args.trial or args.full):
        parser.error("specify --model and either --trial or --full")
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required for the P2 experiment. Select a Colab GPU runtime.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("The PyTorch MPS backend is unavailable.")
    from p2_models import Summariser
    model = Summariser(args.model, device=args.device)
    try:
        for lang in LANGS if args.lang == "both" else (args.lang,):
            run_language(model, lang, trial=args.trial)
    finally:
        model.unload()


if __name__ == "__main__":
    main()
