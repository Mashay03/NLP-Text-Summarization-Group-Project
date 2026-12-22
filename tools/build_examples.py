"""Build a P2 sample sheet from the first two fixed articles per language."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    lines = ["# P2 sample inputs and outputs", "",
             "These examples use the first two fixed articles per language. "
             "Article excerpts show the first 300 characters. The full articles "
             "are in data/processed/ and the generated summaries are unchanged.", ""]
    for lang in ("en", "id"):
        articles = rows(ROOT / "data/processed" / f"{lang}_test_200.csv")
        models = {model: {r["sample_id"]: r for r in rows(ROOT / "results" / f"{model}_{lang}.csv")}
                  for model in ("qwen", "mt5")}
        for article in articles[:2]:
            sample = article["sample_id"]
            excerpt = article["text"][:300]
            lines += [f"## {sample}", "", f"Article excerpt — {excerpt}…", "",
                      f"Reference — {article['summary']}", "",
                      f"Qwen — {models['qwen'][sample]['generated_summary']}", "",
                      f"mT5-XLSum — {models['mt5'][sample]['generated_summary']}", ""]
    (ROOT / "report/P2_examples.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
