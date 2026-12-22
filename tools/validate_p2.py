"""Validate full P2 outputs and write descriptive statistics for the handoff."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["sample_id", "generated_summary", "inference_time_s", "output_tokens"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    audit = {}
    for model in ("qwen", "mt5"):
        for lang in ("en", "id"):
            key = f"{model}_{lang}"
            data = ROOT / "data" / "processed" / f"{lang}_test_200.csv"
            csv_path = ROOT / "results" / f"{key}.csv"
            meta_path = ROOT / "results" / f"{key}_meta.json"
            with data.open(encoding="utf-8", newline="") as stream:
                expected = [r["sample_id"] for r in csv.DictReader(stream)]
            with csv_path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != FIELDS:
                    raise ValueError(f"{key}: incorrect columns")
                rows = list(reader)
            if len(expected) != 200 or [r["sample_id"] for r in rows] != expected:
                raise ValueError(f"{key}: missing, duplicate or out-of-order IDs")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta["p2_signature"]["data_sha256"] != sha256(data):
                raise ValueError(f"{key}: input hash mismatch")
            if meta["completed_rows"] != len(rows):
                raise ValueError(f"{key}: metadata count mismatch")
            times = [float(r["inference_time_s"]) for r in rows]
            tokens = [int(r["output_tokens"]) for r in rows]
            if any(not math.isfinite(t) or t <= 0 for t in times) or any(t < 0 for t in tokens):
                raise ValueError(f"{key}: invalid timing or token count")
            limit = 64 if model == "qwen" else 83
            audit[key] = {
                "rows": len(rows),
                "mean_inference_time_s": round(mean(times), 3),
                "median_inference_time_s": round(median(times), 3),
                "mean_output_tokens": round(mean(tokens), 2),
                "empty_summary_ids": [r["sample_id"] for r in rows if not r["generated_summary"].strip()],
                "at_token_limit_ids": [r["sample_id"] for r, n in zip(rows, tokens) if n >= limit],
                "gpu": meta["gpu"],
                "observed_driver_mem_gb": meta.get("observed_driver_mem_gb"),
                "peak_gpu_mem_gb": meta.get("peak_gpu_mem_gb"),
                "model_revision": meta["p2_signature"]["model_revision"],
                "csv_sha256": sha256(csv_path),
            }
    target = ROOT / "results" / "p2_validation.json"
    target.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for key, row in audit.items():
        print(f"{key}: {row['rows']} rows, {len(row['empty_summary_ids'])} empty, "
              f"{len(row['at_token_limit_ids'])} at token limit")
    print(target)


if __name__ == "__main__":
    main()
