"""Score every results/<model>_<lang>.csv and write the tables and charts for Chapter 6.

Run from the repository root: python src/evaluate.py
Writes metrics_summary.csv, metrics_per_sample.csv, comparisons.csv and fig_*.png to results/.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rouge_score import rouge_scorer

from models import LANGS, LLM_SETTINGS
from prepare_data import novel_ngram_pct

NAMES = {
    "lead1": "Lead-1", "mt5": "mT5-XLSum",
    "qwen": "Qwen3 zero-shot", "qwen_2shot": "Qwen3 2-shot",
    "gemma": "Gemma 3 zero-shot", "gemma_2shot": "Gemma 3 2-shot",
}
# Comparisons fixed before seeing results, one per question the report asks.
PAIRS = [("qwen", "gemma"), ("qwen_2shot", "qwen"), ("gemma_2shot", "gemma"),
         ("qwen", "mt5"), ("gemma", "mt5"), ("qwen", "lead1"), ("gemma", "lead1")]


def bootstrap_ci(values, n=10_000, seed=42):
    """95% confidence interval of the mean, resampling articles with replacement."""
    values = np.asarray(values, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(values), (n, len(values)))
    return np.percentile(values[picks].mean(axis=1), [2.5, 97.5])


def score_model(model, lang, path, bertscore):
    ref = pd.read_csv(f"data/processed/{lang}_test_200.csv")[["sample_id", "text", "summary"]]
    df = ref.merge(pd.read_csv(path), on="sample_id", validate="one_to_one")
    if len(df) != len(ref):
        raise SystemExit(f"{path} covers {len(df)} of {len(ref)} articles. Finish run_model.py first.")
    df["generated_summary"] = df["generated_summary"].fillna("")
    refs, cands = df["summary"].tolist(), df["generated_summary"].tolist()

    # Stemming is English-only, so compare scores within a language, never across.
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=(lang == "en"))
    scored = [scorer.score(r, c) for r, c in zip(refs, cands)]
    for m in ("rouge1", "rouge2", "rougeL"):
        df[m] = [100 * s[m].fmeasure for s in scored]
    if bertscore:
        import bert_score
        # One multilingual encoder for both languages.
        df["bertscore_f1"] = 100 * bert_score.score(
            cands, refs, model_type="xlm-roberta-large", batch_size=32)[2].numpy()

    df["summary_words"] = df["generated_summary"].str.split().str.len()
    df["novel_bigram_pct"] = [novel_ngram_pct(t, c, 2) for t, c in zip(df["text"], cands)]
    if model == "lead1":
        df[["inference_time_s", "output_tokens"]] = np.nan  # nothing is generated
    df["tokens_per_s"] = df["output_tokens"] / df["inference_time_s"]
    # Share of LLM summaries that may have been cut off by the token limit
    df["hit_limit_pct"] = np.nan
    if model.startswith(("qwen", "gemma")):
        df["hit_limit_pct"] = 100.0 * (df["output_tokens"] >= LLM_SETTINGS["max_new_tokens"])
    return df.assign(model=model, lang=lang).drop(columns="text")


def summarise(df, results):
    """One row of metrics_summary.csv."""
    model, lang = df["model"].iloc[0], df["lang"].iloc[0]
    meta_path = Path(results) / f"{model}_{lang}_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    quality = [m for m in ("rouge1", "rouge2", "rougeL", "bertscore_f1") if m in df]
    row = dict(lang=lang, model=NAMES[model], **{m: df[m].mean() for m in quality})
    row["rougeL_ci_low"], row["rougeL_ci_high"] = bootstrap_ci(df["rougeL"])
    for m in ("summary_words", "novel_bigram_pct", "inference_time_s", "tokens_per_s",
              "output_tokens", "hit_limit_pct"):
        row[m] = df[m].mean()
    row["p95_time_s"] = df["inference_time_s"].quantile(0.95)
    for k in ("mean_input_tokens", "peak_gpu_mem_gb", "model_load_s", "gpu"):
        row[k] = meta.get(k)
    return row


def compare(scores, metrics):
    """Paired bootstrap: both models are scored on the same articles."""
    rows = []
    for lang in LANGS:
        for m in metrics:
            one = scores[scores["lang"] == lang]
            wide = one.pivot(index="sample_id", columns="model", values=m)
            for a, b in PAIRS:
                if a in wide and b in wide:
                    diff = wide[a] - wide[b]
                    lo, hi = bootstrap_ci(diff)
                    rows.append(dict(lang=lang, metric=m, a=NAMES[a], b=NAMES[b],
                                     a_minus_b=diff.mean(), ci_low=lo, ci_high=hi,
                                     clear_difference=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)


def bar_chart(scores, metric, label, path):
    """Grouped bars with 95% intervals, in the greyscale style of Figures 2.1 and 2.2."""
    models = [m for m in NAMES if scores.loc[scores["model"] == m, metric].notna().any()]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(7, 3.6))
    styles = {"en": dict(color="0.42", hatch="//"), "id": dict(color="0.78")}
    for k, lang in enumerate(LANGS):
        groups = []
        for i, m in enumerate(models):
            v = scores.loc[(scores["model"] == m) & (scores["lang"] == lang), metric].dropna()
            if len(v):
                groups.append((i, v.mean(), *bootstrap_ci(v)))
        if not groups:
            continue
        x, mean, lo, hi = np.array(groups).T
        ax.bar(x + (k - 0.5) * 0.38, mean, 0.36, yerr=[mean - lo, hi - mean], capsize=3,
               edgecolor="black", linewidth=0.5, label=LANGS[lang], **styles[lang])
    ticks = [NAMES[m].replace(" zero", "\nzero").replace(" 2-", "\n2-") for m in models]
    ax.set_xticks(range(len(models)), ticks, fontsize=8)
    ax.set_ylabel(label)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)  # headroom for the legend
    ax.legend(frameon=False, ncols=2, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--no-bertscore", action="store_true", help="skip the slow metric while testing")
    args = ap.parse_args()
    res = Path(args.results)

    scored = []
    for lang in LANGS:
        for model in NAMES:
            path = res / f"{model}_{lang}.csv"
            if path.exists():
                scored.append(score_model(model, lang, path, not args.no_bertscore))
            else:
                print("missing", path)
    if not scored:
        raise SystemExit(f"No model outputs in {res}/. Run run_model.py first.")

    scores = pd.concat([d.dropna(axis=1, how="all") for d in scored], ignore_index=True)
    scores = scores.reindex(columns=scored[0].columns)
    scores.to_csv(res / "metrics_per_sample.csv", index=False)
    summary = pd.DataFrame([summarise(d, res) for d in scored])
    summary.round(3).to_csv(res / "metrics_summary.csv", index=False)
    pairs = compare(scores, [m for m in ("rougeL", "bertscore_f1") if m in scores])
    if len(pairs):
        pairs.round(3).to_csv(res / "comparisons.csv", index=False)

    bar_chart(scores, "rougeL", "ROUGE-L F1", res / "fig_rougeL.png")
    if "bertscore_f1" in scores:
        bar_chart(scores, "bertscore_f1", "BERTScore F1", res / "fig_bertscore.png")
    bar_chart(scores, "inference_time_s", "Seconds per article", res / "fig_time.png")

    pd.set_option("display.width", 250, "display.max_columns", None)
    print(summary.round(2).to_string(index=False), "\n")
    if len(pairs):
        print(pairs.round(2).to_string(index=False))
    if summary["gpu"].dropna().nunique() > 1:
        print("\nWARNING: runs used different GPUs, so their timings are not comparable.")


if __name__ == "__main__":
    main()
