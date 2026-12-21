"""Blind human check, because ROUGE cannot see invented facts.

Run from the repository root:
  python src/human_review.py make     writes results/human_review_sheet.csv and _key.csv
  python src/human_review.py score    prints the averages once both raters have filled the sheet
Raters must not open the key file until every rating is in.
"""
import sys
from pathlib import Path

import pandas as pd

from evaluate import NAMES

SHEET, KEY = "results/human_review_sheet.csv", "results/human_review_key.csv"
REVIEWED = ["qwen", "gemma", "mt5"]  # Lead-1 copies the article, so it is faithful by design
N = 25  # articles per language
RATINGS = ["rater1_faithful", "rater1_fluent", "rater2_faithful", "rater2_fluent"]  # each 1 to 5


def make():
    if Path(SHEET).exists():
        raise SystemExit(f"{SHEET} already exists. Move it away first, so ratings are not lost.")
    rows = []
    for lang in ("en", "id"):
        test = pd.read_csv(f"data/processed/{lang}_test_200.csv")[["sample_id", "text"]]
        sample = test.sample(min(N, len(test)), random_state=42)
        for model in REVIEWED:
            out = pd.read_csv(f"results/{model}_{lang}.csv")[["sample_id", "generated_summary"]]
            rows.append(sample.merge(out, on="sample_id").assign(model=model))
    # Shuffle, then group by article, so model order differs from one article to the next
    df = pd.concat(rows).sample(frac=1, random_state=7).sort_values("sample_id", kind="stable")
    df.insert(0, "item", range(1, len(df) + 1))
    df[["item", "model"]].to_csv(KEY, index=False)
    # utf-8-sig so that Excel shows accented characters correctly
    df.drop(columns="model").assign(**{r: "" for r in RATINGS}, notes="").to_csv(
        SHEET, index=False, encoding="utf-8-sig")
    print(f"Wrote {SHEET} with {len(df)} summaries. Keep {KEY} closed until rating is done.")


def score():
    df = pd.read_csv(SHEET).merge(pd.read_csv(KEY), on="item")
    if not df[RATINGS].isin([1, 2, 3, 4, 5]).all().all():
        raise SystemExit("Every rating must be a whole number from 1 to 5. Some are blank or invalid.")
    for what in ("faithful", "fluent"):
        a, b = df[f"rater1_{what}"], df[f"rater2_{what}"]
        df[what] = (a + b) / 2
        print(f"{what}: raters within 1 point on {100 * ((a - b).abs() <= 1).mean():.0f}% of items")
    df["lang"], df["model"] = df["sample_id"].str[:2], df["model"].map(NAMES)
    print(df.groupby(["lang", "model"])[["faithful", "fluent"]].mean().round(2))


if __name__ == "__main__":
    actions = {"make": make, "score": score}
    if len(sys.argv) != 2 or sys.argv[1] not in actions:
        raise SystemExit(__doc__)
    actions[sys.argv[1]]()
