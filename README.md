# Cross-Lingual News Summarisation with Large Language Models

KD04403 Natural Language Processing, Group Project (Semester 1 2026/2027)
Faculty of Computing and Informatics, Universiti Malaysia Sabah

We compare two instruction-tuned large language models, **Qwen3-4B-Instruct-2507** and **Gemma 3 4B IT**, on abstractive summarisation of English and Indonesian BBC news articles from the XL-Sum dataset. Both LLMs are used through prompting. A fine-tuned summarisation model (**mT5-XLSum**) and a **Lead-1** baseline act as reference points. We evaluate summary quality (ROUGE, BERTScore) and computational cost (inference time, generation speed, GPU memory).

## Team

| Role | Member | Responsibility |
|---|---|---|
| P1 | Mashay | Dataset, preprocessing, test sets, repository, Ch 1–2 |
| P2 | _name_ | Qwen3-4B (+ mT5-XLSum baseline), Ch 3 (Qwen, mT5), Ch 5 |
| P3 | _name_ | Gemma 3 4B (+ Lead-1 baseline), Ch 3 (Gemma), Ch 4 |
| P4 | _name_ | Evaluation, demo app, Ch 6 |

## Models

| Role | Model | Hugging Face ID | Size | Architecture | Approach |
|---|---|---|---|---|---|
| LLM A | Qwen3-4B-Instruct-2507 | `Qwen/Qwen3-4B-Instruct-2507` | 4B | Dense decoder-only Transformer | Zero-/few-shot prompting |
| LLM B | Gemma 3 4B IT | `google/gemma-3-4b-it` | 4B | Dense decoder-only Transformer | Zero-/few-shot prompting |
| Fine-tuned baseline | mT5-XLSum | `csebuetnlp/mT5_multilingual_XLSum` | ~580M | Encoder–decoder Transformer | Fine-tuned on XL-Sum (no further training) |
| Simple baseline | Lead-1 | n/a | n/a | n/a | First sentence of the article |

Why these LLMs: both are open-weight, about 4B parameters (so they fit a free Colab T4 GPU in 16-bit precision), instruction-tuned and multilingual with Indonesian support. Using the same size from two different developers keeps the comparison fair. Full justification is in Chapter 3 of the report.

## Repository structure

```
xlsum-summarisation/
├── data/
│   ├── raw/                 # downloaded archives (git-ignored)
│   └── processed/           # fixed test sets + statistics (committed)
│       ├── en_test_200.csv
│       ├── id_test_200.csv
│       ├── dataset_stats.json
│       └── figures/
├── src/
│   ├── prepare_data.py      # P1: download, clean, filter, sample
│   ├── prompts.py           # P2, P3: prompt shared by both LLMs
│   ├── models.py            # P2, P3: loading and generation for every model
│   ├── run_model.py         # P2, P3: run qwen, gemma, mt5 or lead1 on the test sets
│   ├── fewshot.py           # P2, P3: 2 examples per language from the validation split
│   ├── evaluate.py          # P4: ROUGE, BERTScore, timing tables, charts
│   ├── human_review.py      # P4: blind rating sheet and scores
│   └── test_pipeline.py     # quick self-check, no downloads
├── app/app.py               # P4: Gradio demo
├── notebooks/               # P1 data preparation; P2-P4 experiments and demo
├── results/                 # model outputs and metric tables
├── requirements.txt
└── README.md
```

## Setup

All work runs on **Google Colab (free tier)**. No local GPU is needed.

| Step | Runtime |
|---|---|
| Data preparation (`prepare_data.py`) | CPU |
| Lead-1 baseline, evaluation | CPU |
| Qwen, Gemma, mT5 summaries | **T4 GPU** (*Runtime → Change runtime type*) |

```python
!git clone https://github.com/<user>/xlsum-summarisation.git
%cd xlsum-summarisation
!pip install -q -U "transformers>=4.51" accelerate sentencepiece protobuf pandas
# then Runtime → Restart session once, before loading any model
```

### Hugging Face access (needed for Gemma)

Gemma is a gated model. Each member running it must:

1. Create a free Hugging Face account.
2. Open https://huggingface.co/google/gemma-3-4b-it and accept the licence.
3. Create a **read** access token (*Settings → Access Tokens*).
4. In Colab, add it under the 🔑 **Secrets** panel as `HF_TOKEN` and enable notebook access. Never paste the token into a cell.

Qwen and mT5 are not gated, but setting `HF_TOKEN` also speeds up downloads.

### Loading the LLMs on a T4

- Both LLMs run in **bfloat16**. Gemma 3 can overflow in float16 and give empty or garbled text. The T4 only emulates bfloat16, so it is slower, but both LLMs are affected alike and memory use is the same.
- Each 4B model needs roughly 8–9 GB of GPU memory.
- Use **Qwen3-4B-Instruct-2507**, not plain `Qwen3-4B`: the plain version prints its reasoning before answering.

## Dataset

**XL-Sum v2.0** (Hasan et al., 2021). Professionally written article–summary pairs from BBC News in 45 languages. We use the English and Indonesian subsets.

- Source: https://huggingface.co/datasets/csebuetnlp/xlsum
- Licence: CC BY-NC-SA 4.0 (non-commercial, academic use)
- Malay is not included in XL-Sum because BBC has no Malay-language service. Indonesian is the closest well-resourced language with human-written reference summaries.

The raw data is not stored in this repository. `prepare_data.py` downloads it directly from Hugging Face.

### Building the test sets

```bash
python src/prepare_data.py
```

Steps:

1. Download `english_XLSum_v2.0.tar.bz2` and `indonesian_XLSum_v2.0.tar.bz2` and load the official **test** split.
2. Clean the text: remove URLs, normalise whitespace, drop empty rows and duplicate articles.
3. Filter by length: keep articles of 100–700 words that fit within **512 mT5 tokens**. mT5 has the smallest input window of the three models, so all models receive the same untruncated text.
4. Draw a fixed random sample of **200 articles per language** (seed 42).
5. Write the test sets, statistics and figures to `data/processed/`.

| | English | Indonesian |
|---|---|---|
| Official test split | 11,535 | 4,780 |
| After 100–700 word filter | 9,604 | 4,183 |
| After ≤ 512-token filter | 5,115 | 2,672 |
| Final test sample | 200 | 200 |

If the Hugging Face tokenizer fails to load (a known protobuf version clash on Colab), the script falls back to reading mT5's `spiece.model` with `sentencepiece`. The token counts are the same.

## Running the experiments

Open `notebooks/P2_P4_experiments.ipynb` in Colab, or run from the repository root:

```bash
python src/fewshot.py                    # once, before any 2-shot run
python src/run_model.py --model qwen     # also: gemma, mt5, lead1
python src/run_model.py --model qwen --shots 2
python src/evaluate.py
python src/human_review.py make
python app/app.py
```

An interrupted run continues when the same command is run again.

## Shared conventions (all members)

- **Never re-sample the test sets.** Every model reads `data/processed/{en,id}_test_200.csv`.
- Each model script writes `results/<model>_<lang>.csv`, e.g. `results/qwen_en.csv`, with the columns
  `sample_id, generated_summary, inference_time_s, output_tokens`. Two-shot runs are named `qwen_2shot` and `gemma_2shot`.
- `sample_id` (e.g. `en_007`, `id_142`) is the key P4 uses to join outputs across models.
- **Same prompt for both LLMs.** It is stored in `src/prompts.py` and must not change once full runs start. Zero-shot prompts:
  - English: `Summarise the following news article in one sentence of about 20 words.\n\nArticle: {text}\n\nSummary:`
  - Indonesian: `Ringkaslah artikel berita berikut dalam satu kalimat, sekitar 20 kata.\n\nArtikel: {text}\n\nRingkasan:`
- **Same generation settings for both LLMs**: greedy decoding (`do_sample=False`) and the same `max_new_tokens` (e.g. 64).
- Strip any preamble such as "Here is a summary:" before saving.
- Record hardware with `nvidia-smi` and `free -h`, and peak GPU memory with `torch.cuda.max_memory_allocated()`.
- `run_model.py` saves after every article. Free Colab disconnects after about 90 idle minutes.

## Known issues

- **protobuf clash on Colab:** loading a tokenizer can fail with "incompatible Protobuf Gencode/Runtime versions". Fix: `pip install -U protobuf`, then *Runtime → Restart session*.
- **`KeyError: 'qwen3'`:** transformers is older than 4.51. Upgrade and restart the session.
- **"Cannot connect to GPU backend":** the free daily GPU quota is used up. Wait, or run from another member's Google account.

## AI usage

Generative AI (Claude) assisted with writing `prepare_data.py` and drafting this README. All outputs were run, checked and verified by the team. Claude Code also wrote the first version of the scripts in `src/` listed for P2–P4, `app/app.py` and the experiments notebook, which the team still has to review and run. The full declaration is in Chapter 7 of the report.

## References

- Hasan, T., Bhattacharjee, A., Islam, M. S., Mubasshir, K., Li, Y.-F., Kang, Y.-B., Rahman, M. S., & Shahriyar, R. (2021). XL-Sum: Large-scale multilingual abstractive summarization for 44 languages. In *Findings of the Association for Computational Linguistics: ACL-IJCNLP 2021* (pp. 4693–4703).
- Gemma Team (2025). Gemma 3 technical report. arXiv:2503.19786.
- Qwen Team (2025). Qwen3 technical report. arXiv:2505.09388.
- Xue, L., Constant, N., Roberts, A., Kale, M., Al-Rfou, R., Siddhant, A., Barua, A., & Raffel, C. (2021). mT5: A massively multilingual pre-trained text-to-text transformer. In *Proceedings of NAACL-HLT 2021* (pp. 483–498).
