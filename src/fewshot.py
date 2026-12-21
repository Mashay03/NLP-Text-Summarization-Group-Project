"""Pick two few-shot examples per language from the XL-Sum VALIDATION split.

The test split is never used for prompting, so examples cannot leak into the scores.
Run from the repository root: python src/fewshot.py
"""
import json

import pandas as pd

from prepare_data import (LANGS, OUT_DIR, SEED, clean_text, download_and_extract, load_split,
                          word_count)


def pick(val, test_texts, n=2):
    """Short articles keep the prompt cheap; summaries match the 20-word average."""
    val = val.assign(text=val["text"].map(clean_text), summary=val["summary"].map(clean_text))
    pool = val[val["text"].map(word_count).between(100, 200)
               & val["summary"].map(word_count).between(15, 25)
               & ~val["text"].isin(test_texts)]
    return pool.sample(n, random_state=SEED)[["text", "summary"]].to_dict("records")


def main():
    for code, name in LANGS.items():
        test = pd.read_csv(f"{OUT_DIR}/{code}_test_200.csv")
        examples = pick(load_split(download_and_extract(name), "val"), set(test["text"]))
        path = f"{OUT_DIR}/fewshot_{code}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(examples, f, ensure_ascii=False, indent=2)
        print(f"  saved {path}")


if __name__ == "__main__":
    main()
