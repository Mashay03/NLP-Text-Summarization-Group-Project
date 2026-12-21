"""Run one model over the test sets. Use it for Qwen, Gemma, mT5 and Lead-1.

Run from the repository root:
  python src/run_model.py --model qwen              zero-shot, writes results/qwen_{en,id}.csv
  python src/run_model.py --model qwen --shots 2    writes results/qwen_2shot_{en,id}.csv
  python src/run_model.py --model qwen --limit 10 --out trial    quick check first

Safe to interrupt: running the same command again continues where it stopped.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import pandas as pd

from models import LANGS, MODELS, Summariser, lead1, load_examples

FIELDS = ["sample_id", "generated_summary", "inference_time_s", "output_tokens"]


def run_language(name, lang, model, shots, limit, out_dir):
    test = pd.read_csv(f"data/processed/{lang}_test_200.csv")
    if limit:
        test = test.head(limit)
    path = Path(out_dir) / f"{name}_{lang}.csv"
    done = set(pd.read_csv(path)["sample_id"]) if path.exists() else set()
    todo = test[~test["sample_id"].isin(done)]
    print(f"{name}/{lang}: {len(done)} done, {len(todo)} to go", flush=True)
    if todo.empty:
        return

    examples = load_examples(lang, shots)
    if model:
        model(todo.iloc[0]["text"], lang, examples)  # warm-up, not recorded
        model.reset_peak()
        # Written before the loop, so an interrupted run still leaves its settings behind
        write_meta(path, model, lang, shots, None, None)
    input_tokens = []
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        if f.tell() == 0:
            writer.writeheader()
        for i, row in enumerate(todo.itertuples(), 1):
            if model:
                r = model(row.text, lang, examples)
                input_tokens.append(r["input_tokens"])
            else:
                start = time.perf_counter()
                s = lead1(row.text)
                r = dict(summary=s, seconds=time.perf_counter() - start, output_tokens=len(s.split()))
            writer.writerow(dict(zip(FIELDS, [row.sample_id, r["summary"],
                                              round(r["seconds"], 4), r["output_tokens"]])))
            f.flush()  # each row is on disk before the next one starts
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    if model:
        write_meta(path, model, lang, shots, model.peak_gb(),
                   round(sum(input_tokens) / len(input_tokens), 1))


def write_meta(csv_path, model, lang, shots, peak_gb, mean_input_tokens):
    meta = dict(model=MODELS[model.key], lang=lang, shots=shots, gpu=model.gpu,
                peak_gpu_mem_gb=peak_gb, model_load_s=round(model.load_s, 1),
                mean_input_tokens=mean_input_tokens,
                settings={**model.settings, "dtype": model.dtype})
    csv_path.with_name(csv_path.stem + "_meta.json").write_text(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["lead1", *MODELS])
    ap.add_argument("--shots", type=int, default=0, choices=[0, 2], help="qwen and gemma only")
    ap.add_argument("--limit", type=int, help="only the first N articles per language")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if args.shots and args.model in ("lead1", "mt5"):
        ap.error("--shots only applies to qwen and gemma")
    if args.limit and args.out == "results":
        ap.error("use --out trial with --limit, so a trial never mixes with the full results")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    name = args.model + (f"_{args.shots}shot" if args.shots else "")
    model = None if args.model == "lead1" else Summariser(args.model)
    for lang in LANGS:
        run_language(name, lang, model, args.shots, args.limit, args.out)


if __name__ == "__main__":
    main()
