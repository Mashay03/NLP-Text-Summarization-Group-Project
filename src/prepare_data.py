"""
prepare_data.py - P1 data pipeline for the XL-Sum summarisation project (KD04403).

Models these test sets are built for:
  - Qwen3-4B-Instruct-2507   (LLM, prompted)        context window: very long
  - Gemma 3 4B IT            (LLM, prompted)        context window: 128K
  - mT5-XLSum                (fine-tuned baseline)  input limit: 512 tokens
The 512-token filter uses mT5's tokenizer because mT5 has by far the smallest
input window. Every article that fits mT5 also fits both LLMs, so all three
models see exactly the same, untruncated text.

What it does:
  1. Downloads XL-Sum English + Indonesian (v2.0) from Hugging Face
  2. Extracts and loads the official TEST split
  3. Cleans text (whitespace, URLs, empty rows, duplicates)
  4. Filters by length so no model has to truncate (mT5 window = 512 tokens)
  5. Draws a fixed 200-sample test set per language (seed 42)
  6. Writes dataset statistics for Chapter 2 of the report

Usage (Colab or local):
  pip install pandas requests transformers sentencepiece
  python prepare_data.py                 # full run, with token filter
  python prepare_data.py --no-tokenizer  # faster, word-count filter only

Outputs (data/processed/):
  en_test_200.csv, id_test_200.csv   -> hand these to P2, P3, P4
  dataset_stats.json                 -> numbers for the report
"""

import argparse
import glob
import json
import os
import re
import tarfile

import pandas as pd
import requests

BASE_URL = "https://huggingface.co/datasets/csebuetnlp/xlsum/resolve/main/data/{lang}_XLSum_v2.0.tar.bz2"
LANGS = {"en": "english", "id": "indonesian"}

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"

SEED = 42
SAMPLE_SIZE = 200
MIN_WORDS = 100      # drop very short articles (often captions/stubs)
MAX_WORDS = 700      # rough pre-filter before the token check
MAX_TOKENS = 512     # mT5-XLSum input limit (the tightest of the three models)
TOKENIZER_ID = "csebuetnlp/mT5_multilingual_XLSum"


# ---------- download & load ----------

def download_and_extract(lang_name):
    """Download the tarball once and extract it to data/raw/<lang>/."""
    os.makedirs(RAW_DIR, exist_ok=True)
    tar_path = os.path.join(RAW_DIR, f"{lang_name}.tar.bz2")
    out_dir = os.path.join(RAW_DIR, lang_name)

    if not os.path.exists(tar_path):
        url = BASE_URL.format(lang=lang_name)
        print(f"Downloading {url}")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tar_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)

    if not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
        with tarfile.open(tar_path, "r:bz2") as tar:
            tar.extractall(out_dir)
    return out_dir


def load_split(folder, split="test"):
    """Find and load <lang>_<split>.jsonl inside the extracted folder."""
    matches = glob.glob(os.path.join(folder, "**", f"*{split}*.jsonl"), recursive=True)
    if not matches:
        raise FileNotFoundError(f"No *{split}*.jsonl found in {folder}. Check the extracted files.")
    df = pd.read_json(matches[0], lines=True)
    print(f"  loaded {matches[0]} -> {len(df)} rows, columns: {list(df.columns)}")
    return df


# ---------- cleaning ----------

URL_RE = re.compile(r"https?://\S+|www\.\S+")
WS_RE = re.compile(r"\s+")


def clean_text(s):
    if not isinstance(s, str):
        return ""
    s = URL_RE.sub("", s)
    s = WS_RE.sub(" ", s)
    return s.strip()


def word_count(s):
    return len(s.split())


# ---------- statistics ----------

def novel_ngram_pct(text, summary, n):
    """% of summary n-grams not found in the article (abstractiveness measure)."""
    def ngrams(tokens, k):
        return {tuple(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}
    t, s = text.lower().split(), summary.lower().split()
    s_ngrams = ngrams(s, n)
    if not s_ngrams:
        return 0.0
    return 100 * len(s_ngrams - ngrams(t, n)) / len(s_ngrams)


def describe(df):
    doc_w = df["text"].map(word_count)
    sum_w = df["summary"].map(word_count)
    return {
        "n": int(len(df)),
        "doc_words_mean": round(float(doc_w.mean()), 1),
        "doc_words_median": float(doc_w.median()),
        "summary_words_mean": round(float(sum_w.mean()), 1),
        "summary_words_median": float(sum_w.median()),
        "compression_ratio": round(float((doc_w / sum_w.clip(lower=1)).mean()), 1),
        "novel_unigram_pct": round(float(df.apply(lambda r: novel_ngram_pct(r.text, r.summary, 1), axis=1).mean()), 1),
        "novel_bigram_pct": round(float(df.apply(lambda r: novel_ngram_pct(r.text, r.summary, 2), axis=1).mean()), 1),
    }


# ---------- figures for Chapter 2 ----------

def make_figures(pools):
    """Greyscale histograms comparing EN vs ID article and summary lengths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = os.path.join(OUT_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    styles = {"en": ("English", "0.25", "/"), "id": ("Indonesian", "0.7", "")}

    for col, label, fname in [("text", "Article length (words)", "article_length_hist.png"),
                              ("summary", "Summary length (words)", "summary_length_hist.png")]:
        plt.figure(figsize=(6, 3.6))
        for code, df in pools.items():
            name, grey, hatch = styles[code]
            plt.hist(df[col].map(word_count), bins=30, alpha=0.75, color=grey,
                     hatch=hatch, edgecolor="black", linewidth=0.4, label=name)
        plt.xlabel(label)
        plt.ylabel("Number of articles")
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, fname), dpi=200)
        plt.close()
    print(f"Figures written to {fig_dir}/")


# ---------- token counting ----------

def get_token_counter():
    """
    Return a function text -> number of mT5 input tokens (incl. the </s> token).

    Tries the Hugging Face AutoTokenizer first. If that fails (e.g. the
    protobuf version clash seen on Colab), falls back to loading mT5's
    spiece.model directly with sentencepiece, which gives the same token
    count without needing protobuf.
    """
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
        print("Token counter: transformers AutoTokenizer")
        return lambda s: len(tok(s, add_special_tokens=True)["input_ids"])
    except Exception as e:
        print(f"AutoTokenizer failed ({type(e).__name__}); falling back to sentencepiece.")

    import sentencepiece as spm
    from huggingface_hub import hf_hub_download
    model_path = hf_hub_download(TOKENIZER_ID, "spiece.model")
    sp = spm.SentencePieceProcessor(model_file=model_path)
    print("Token counter: sentencepiece (spiece.model)")
    return lambda s: len(sp.encode(s)) + 1  # +1 for the </s> token mT5 appends


# ---------- main pipeline ----------

def process_language(code, lang_name, tokenizer):
    print(f"\n=== {lang_name} ===")
    folder = download_and_extract(lang_name)
    df = load_split(folder, "test")
    log = {"official_test_rows": int(len(df))}

    keep = [c for c in ["id", "url", "title", "summary", "text"] if c in df.columns]
    df = df[keep].copy()
    df["text"] = df["text"].map(clean_text)
    df["summary"] = df["summary"].map(clean_text)

    df = df[(df["text"] != "") & (df["summary"] != "")]
    log["after_drop_empty"] = int(len(df))

    df = df.drop_duplicates(subset="text")
    log["after_drop_duplicates"] = int(len(df))

    wc = df["text"].map(word_count)
    df = df[(wc >= MIN_WORDS) & (wc <= MAX_WORDS)]
    log[f"after_word_filter_{MIN_WORDS}_{MAX_WORDS}"] = int(len(df))

    if tokenizer is not None:
        n_tok = df["text"].map(tokenizer)
        df = df[n_tok <= MAX_TOKENS]
        log[f"after_token_filter_le_{MAX_TOKENS}"] = int(len(df))

    if len(df) < SAMPLE_SIZE:
        raise ValueError(f"Only {len(df)} rows left after filtering; loosen MIN/MAX_WORDS.")

    sample = df.sample(SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)
    sample.insert(0, "sample_id", [f"{code}_{i:03d}" for i in range(len(sample))])

    os.makedirs(OUT_DIR, exist_ok=True)
    out_csv = os.path.join(OUT_DIR, f"{code}_test_{SAMPLE_SIZE}.csv")
    sample.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"  saved {out_csv}")

    return {
        "filter_log": log,
        "filtered_pool_stats": describe(df),
        "sample_stats": describe(sample),
    }, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tokenizer", action="store_true", help="skip the mT5 token-length filter")
    # parse_known_args ignores the "-f kernel.json" flag Jupyter/Colab injects
    # when this file is pasted into a notebook cell instead of run with !python
    args, _ = ap.parse_known_args()

    tokenizer = None if args.no_tokenizer else get_token_counter()

    stats = {"seed": SEED, "sample_size": SAMPLE_SIZE, "languages": {}}
    pools = {}
    for code, name in LANGS.items():
        stats["languages"][code], pools[code] = process_language(code, name, tokenizer)
    make_figures(pools)

    with open(os.path.join(OUT_DIR, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"\nStats written to {OUT_DIR}/dataset_stats.json")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
