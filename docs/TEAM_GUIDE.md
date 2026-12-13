# Team Guide: P2, P3 and P4

How to do your part of the project, step by step. Read the [README](../README.md) first for the overall setup.

**The plan in one line:** two prompted LLMs (Qwen3-4B and Gemma 3 4B) summarise 200 English and 200 Indonesian BBC articles. We compare them with each other, with a fine-tuned model (mT5-XLSum) and with a Lead-1 baseline, on quality (ROUGE, BERTScore) and cost (time, speed, memory).

| Role | Runs | Writes in the report |
|---|---|---|
| **P1** (done) | Data pipeline, test sets, repo | Ch 1, Ch 2, final compile |
| **P2** | Qwen3-4B + mT5-XLSum | Ch 3 (Qwen, mT5), Ch 5 |
| **P3** | Gemma 3 4B + Lead-1 | Ch 3 (Gemma, Lead-1), Ch 4 |
| **P4** | Evaluation + demo app | Ch 6 |
| **Everyone** | | Ch 7, Ch 8, slides |

## Timeline

| Week | Milestone |
|---|---|
| 11 | P2 and P3 agree `src/prompts.py`; each model runs end to end on **10 articles**; P4 has `evaluate.py` working on those 10 |
| 12 | Full runs (400 articles per model) pushed to `results/`; P4 runs the full evaluation |
| 13 | Group analysis session; chapters to P1 for merging; slides or video |
| 14 | Final check and submit |

## Rules for everyone

1. **Use only `data/processed/en_test_200.csv` and `id_test_200.csv`.** Never re-sample or filter them.
2. **One output file per model per language**: `results/<model>_<lang>.csv`, where model is `qwen`, `gemma`, `mt5` or `lead1`, and lang is `en` or `id`. Columns, exactly:
   `sample_id, generated_summary, inference_time_s, output_tokens`
3. **Also save a small metadata file** per run: `results/<model>_<lang>_meta.json` with the GPU name, peak GPU memory in GB, model load time and the generation settings. P4 needs it for the cost comparison.
4. **Same prompt and same settings for both LLMs**: greedy decoding (`do_sample=False`) and `max_new_tokens=64`.
5. **Keep an AI-usage log.** Write down every AI tool you use and what you asked it. Chapter 7 must declare this, and the brief penalises undisclosed AI use.
6. **Don't paste tokens into notebook cells.** Use Colab's 🔑 Secrets panel.

### Getting your files into the repo

Pick whichever is easier:

- **GitHub website:** open the repo, go into the right folder (`src/` or `results/`), then **Add file → Upload files**, drag the file in, and commit. Accept the collaborator invite email first, or you won't see the upload option.
- **From Colab:** create your own GitHub token (*GitHub → Settings → Developer settings → Fine-grained tokens*, access to this repo only, Contents: read and write), add it to Colab Secrets as `GH_TOKEN`, then:
  ```python
  from google.colab import userdata
  token = userdata.get('GH_TOKEN')
  !git add src/ results/ && git commit -m "Add Qwen results" && git push https://{token}@github.com/Mashay03/NLP-Text-Summarization-Group-Project.git main
  ```

### Starting in Colab

```python
!git clone https://github.com/Mashay03/NLP-Text-Summarization-Group-Project.git
%cd NLP-Text-Summarization-Group-Project
!pip install -q -U "transformers>=4.51" accelerate sentencepiece protobuf pandas bitsandbytes
```
Then **Runtime → Restart session**, run `%cd NLP-Text-Summarization-Group-Project` again, and carry on. P2 and P3: switch to a **T4 GPU** first (*Runtime → Change runtime type*).

---

## P2 and P3 together: the shared prompt (do this first)

Agree on the wording, then one of you uploads it as `src/prompts.py`. Suggested starting point:

```python
# src/prompts.py - shared by every LLM run. Do not change after Week 11.
PROMPTS = {
    "en": "Summarise the following news article in one sentence.\n\nArticle: {text}\n\nSummary:",
    "id": "Ringkaslah artikel berita berikut dalam satu kalimat.\n\nArtikel: {text}\n\nRingkasan:",
}

def build_prompt(text, lang):
    return PROMPTS[lang].format(text=text)

def clean_output(s):
    """Strip preambles such as 'Summary:' or 'Here is a summary:'."""
    s = s.strip()
    for prefix in ("Summary:", "Ringkasan:", "Here is a summary:", "Berikut ringkasannya:"):
        if s.lower().startswith(prefix.lower()):
            s = s[len(prefix):].strip()
    return s.split("\n")[0].strip()   # keep the first line only
```

Why one sentence: XL-Sum reference summaries are a single sentence of about 20 words (Chapter 2), so asking for one sentence keeps the comparison fair.

### Shared run loop (P2 and P3)

Every model plugs a `summarise(text, lang)` function into the same loop. The loop saves every 50 articles and **resumes** where it stopped if Colab disconnects.

```python
import os, json, time
import pandas as pd
import torch

def run(model_name, lang, summarise):
    out_path = f"results/{model_name}_{lang}.csv"
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv(f"data/processed/{lang}_test_200.csv")
    rows = pd.read_csv(out_path).to_dict("records") if os.path.exists(out_path) else []
    done = {r["sample_id"] for r in rows}

    for _, r in df.iterrows():
        if r["sample_id"] in done:
            continue
        summary, seconds, n_tokens = summarise(r["text"], lang)
        rows.append({"sample_id": r["sample_id"], "generated_summary": summary,
                     "inference_time_s": round(seconds, 3), "output_tokens": n_tokens})
        if len(rows) % 50 == 0:
            pd.DataFrame(rows).to_csv(out_path, index=False)
            print(f"{model_name}/{lang}: {len(rows)}/200 saved")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Done: {out_path}")

def save_meta(model_name, lang, load_seconds, settings):
    meta = {"model": model_name, "lang": lang,
            "gpu": torch.cuda.get_device_name(0),
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "model_load_s": round(load_seconds, 1), "settings": settings}
    json.dump(meta, open(f"results/{model_name}_{lang}_meta.json", "w"), indent=2)

def timed_generate(model, inputs, **gen_kwargs):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = model.generate(**inputs, **gen_kwargs)
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0
```

Call `torch.cuda.reset_peak_memory_stats()` before each language's run, so the memory figure belongs to that run.

---

## P2: Qwen3-4B and mT5-XLSum

### 1. Qwen3-4B-Instruct-2507

Use the **Instruct-2507** version. Plain `Qwen3-4B` "thinks" out loud before answering.

```python
import sys; sys.path.append("src")
from prompts import build_prompt, clean_output
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="cuda")
load_s = time.perf_counter() - t0

def summarise_qwen(text, lang):
    messages = [{"role": "user", "content": build_prompt(text, lang)}]
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True).to("cuda")
    out, secs = timed_generate(model, inputs, max_new_tokens=64, do_sample=False)
    new = out[0, inputs["input_ids"].shape[1]:]
    return clean_output(tok.decode(new, skip_special_tokens=True)), secs, len(new)

settings = {"max_new_tokens": 64, "do_sample": False, "dtype": "float16"}
for lang in ["en", "id"]:
    torch.cuda.reset_peak_memory_stats()
    run("qwen", lang, summarise_qwen)
    save_meta("qwen", lang, load_s, settings)
```

**Test on 10 articles first:** temporarily change `df.iterrows()` to `df.head(10).iterrows()` in `run`, read the outputs, then change it back and delete the 10-row CSV before the full run.

### 2. mT5-XLSum (fine-tuned baseline)

Restart the session first to free GPU memory. Then:

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_ID = "csebuetnlp/mT5_multilingual_XLSum"
t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID).to("cuda")
load_s = time.perf_counter() - t0

def summarise_mt5(text, lang):
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=512).to("cuda")
    out, secs = timed_generate(model, inputs, max_length=84, num_beams=4, no_repeat_ngram_size=2)
    return tok.decode(out[0], skip_special_tokens=True).strip(), secs, len(out[0])

settings = {"max_length": 84, "num_beams": 4, "no_repeat_ngram_size": 2, "dtype": "float32"}
for lang in ["en", "id"]:
    torch.cuda.reset_peak_memory_stats()
    run("mt5", lang, summarise_mt5)
    save_meta("mt5", lang, load_s, settings)
```

mT5 needs no prompt: it was fine-tuned to summarise directly. The settings follow the model card. If you get a protobuf error when loading the tokenizer, run `!pip install -U protobuf` and restart the session.

### P2 deliverables

- [ ] `src/model_qwen.py` and `src/model_mt5.py` (or one notebook each in `notebooks/`)
- [ ] `results/qwen_en.csv`, `qwen_id.csv`, `mt5_en.csv`, `mt5_id.csv`, plus the four `_meta.json` files
- [ ] **Ch 3 (your models):** why each was chosen, architecture (Qwen: dense decoder-only Transformer; mT5: encoder–decoder), parameter count, memory needed, strengths and limitations
- [ ] **Ch 5:** development approach (prompt engineering for the LLMs, off-the-shelf fine-tuned model for mT5), tools (Colab, Hugging Face `transformers`), inference engine, hardware (screenshot of `!nvidia-smi`), the prompt, the generation settings

---

## P3: Gemma 3 4B and Lead-1

### 1. Get access to Gemma (one-off)

1. Sign into Hugging Face and open https://huggingface.co/google/gemma-3-4b-it. Accept the licence.
2. Create a **read** token (*Settings → Access Tokens*). In Colab, add it in 🔑 Secrets as `HF_TOKEN` and switch on notebook access.

### 2. Gemma 3 4B IT

Gemma 3 4B is a vision-and-text model, so it loads with its own class and a processor, but we only send it text.

```python
import sys; sys.path.append("src")
from prompts import build_prompt, clean_output
from google.colab import userdata
from huggingface_hub import login
from transformers import AutoProcessor, Gemma3ForConditionalGeneration

login(userdata.get("HF_TOKEN"))
MODEL_ID = "google/gemma-3-4b-it"
t0 = time.perf_counter()
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = Gemma3ForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="cuda")
load_s = time.perf_counter() - t0

def summarise_gemma(text, lang):
    messages = [{"role": "user", "content": [{"type": "text", "text": build_prompt(text, lang)}]}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    out, secs = timed_generate(model, inputs, max_new_tokens=64, do_sample=False)
    new = out[0, inputs["input_ids"].shape[1]:]
    return clean_output(processor.decode(new, skip_special_tokens=True)), secs, len(new)
```

**Check the first 10 outputs carefully.** Gemma 3 can misbehave in float16 (empty or garbled text). If it does, load it in 4-bit instead and note this in Chapter 5, because it affects the speed and memory comparison:

```python
from transformers import BitsAndBytesConfig
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
model = Gemma3ForConditionalGeneration.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="cuda")
```

Then run it like Qwen:

```python
settings = {"max_new_tokens": 64, "do_sample": False, "dtype": "float16"}  # or "4-bit"
for lang in ["en", "id"]:
    torch.cuda.reset_peak_memory_stats()
    run("gemma", lang, summarise_gemma)
    save_meta("gemma", lang, load_s, settings)
```

### 3. Lead-1 baseline (CPU, takes seconds)

Lead-1 uses the article's first sentence as the summary. It's a classic baseline for news.

```python
import re

def summarise_lead1(text, lang):
    t0 = time.perf_counter()
    first = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0]
    return first, time.perf_counter() - t0, len(first.split())   # output_tokens = words here

for lang in ["en", "id"]:
    run("lead1", lang, summarise_lead1)
```

(`run` works on CPU too. Skip `save_meta` for Lead-1.)

### P3 deliverables

- [ ] `src/model_gemma.py` and `src/baseline_lead1.py` (or notebooks)
- [ ] `results/gemma_en.csv`, `gemma_id.csv`, `lead1_en.csv`, `lead1_id.csv`, plus Gemma's two `_meta.json` files
- [ ] **Ch 3 (your models):** Gemma's architecture (dense decoder-only Transformer with a vision encoder we don't use), size, memory needs, strengths and limitations; what Lead-1 is and why it's a meaningful baseline for news
- [ ] **Ch 4:** methodology and system architecture: a pipeline diagram (data → prompt → model → post-processing → evaluation), with each component described

---

## P4: Evaluation and demo

### 1. Evaluation script (`src/evaluate.py`, CPU or GPU)

```python
!pip install -q rouge-score bert-score
import pandas as pd, numpy as np, json, os
from rouge_score import rouge_scorer
import bert_score

MODELS, LANGS = ["qwen", "gemma", "mt5", "lead1"], ["en", "id"]
summary_rows, per_sample = [], []

for lang in LANGS:
    ref = pd.read_csv(f"data/processed/{lang}_test_200.csv")[["sample_id", "summary"]]
    # Stemming is English-only (Porter stemmer), so switch it off for Indonesian
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=(lang == "en"))
    for model in MODELS:
        path = f"results/{model}_{lang}.csv"
        if not os.path.exists(path):
            print("missing", path); continue
        m = ref.merge(pd.read_csv(path), on="sample_id")
        assert len(m) == 200, f"{path} has {len(m)} matched rows"
        cands, refs = m["generated_summary"].fillna("").tolist(), m["summary"].tolist()

        r = [scorer.score(t, c) for t, c in zip(refs, cands)]
        # Same multilingual model for both languages, so scores are comparable
        _, _, F = bert_score.score(cands, refs, model_type="xlm-roberta-large", batch_size=32)

        m["rouge1"] = [x["rouge1"].fmeasure for x in r]
        m["rouge2"] = [x["rouge2"].fmeasure for x in r]
        m["rougeL"] = [x["rougeL"].fmeasure for x in r]
        m["bertscore_f1"] = F.numpy()
        m["model"], m["lang"] = model, lang
        per_sample.append(m)

        meta_path = f"results/{model}_{lang}_meta.json"
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        summary_rows.append({
            "model": model, "lang": lang,
            "ROUGE-1": m.rouge1.mean() * 100, "ROUGE-2": m.rouge2.mean() * 100,
            "ROUGE-L": m.rougeL.mean() * 100, "BERTScore-F1": m.bertscore_f1.mean() * 100,
            "mean_time_s": m.inference_time_s.mean(),
            "tokens_per_s": (m.output_tokens / m.inference_time_s.clip(lower=1e-6)).mean(),
            "summary_words": m.generated_summary.fillna("").str.split().str.len().mean(),
            "peak_gpu_mem_gb": meta.get("peak_gpu_mem_gb"),
        })

table = pd.DataFrame(summary_rows).round(2)
table.to_csv("results/metrics_summary.csv", index=False)
pd.concat(per_sample).to_csv("results/metrics_per_sample.csv", index=False)
print(table.to_string(index=False))
```

Ignore `tokens_per_s` for Lead-1, since it isn't generating anything.

### 2. Things to analyse in Ch 6

- **Main comparison:** Qwen vs Gemma, in English and in Indonesian. Which wins, and does the gap change between languages?
- **Specialist vs generalist:** do the prompted LLMs beat the fine-tuned mT5? It's fine if they don't. That's a finding, not a failure.
- **Lead-1:** how close does copying the first sentence get? XL-Sum summaries are very abstractive (Ch 2, Table 2.1), so Lead-1 should score low. Check it.
- **Cost:** time per summary, tokens per second, peak memory, against the quality gained.
- **Token cost by language:** Ch 2 found mT5's tokenizer uses more tokens per Indonesian word. Check whether the LLMs are slower in Indonesian too.
- **Unfair references:** some reference summaries contain facts that aren't in the article text (Ch 2, section 2.5, e.g. `en_000`, `id_003`). Find cases where a faithful summary scored low.
- **A small human check:** pick 25 random `sample_id`s per language. Two members rate each model's summary from 1 to 5 for **faithfulness** (no invented facts) and **fluency**, without knowing which model wrote it. Report the averages. ROUGE alone isn't enough for a "very good" grade.
- **Sample outputs table:** 2–3 articles per language, showing the reference and all four models' summaries side by side.

### 3. Demo app (Gradio in Colab)

```python
!pip install -q gradio
import gradio as gr

def demo(text, lang, model_name):
    fn = {"Qwen3-4B": summarise_qwen, "mT5-XLSum": summarise_mt5}[model_name]
    summary, secs, _ = fn(text, "en" if lang == "English" else "id")
    return summary, f"{secs:.2f} s"

gr.Interface(
    fn=demo,
    inputs=[gr.Textbox(lines=12, label="News article"),
            gr.Radio(["English", "Indonesian"], value="English", label="Language"),
            gr.Dropdown(["Qwen3-4B", "mT5-XLSum"], value="Qwen3-4B", label="Model")],
    outputs=[gr.Textbox(label="Summary"), gr.Textbox(label="Generation time")],
    title="Cross-lingual news summariser",
).launch(share=True)
```

Load the models first (copy P2's loading code). Two models fit on a T4 together. Add Gemma if memory allows. `share=True` gives a public link that works for 72 hours, which is enough for the presentation. **Take screenshots** of the app with English and Indonesian examples: the brief asks for them.

### P4 deliverables

- [ ] `src/evaluate.py` and `app/app.py` (or notebooks)
- [ ] `results/metrics_summary.csv` and `results/metrics_per_sample.csv`
- [ ] Human-evaluation ratings sheet
- [ ] Demo screenshots
- [ ] **Ch 6:** results tables, comparison charts, sample outputs, critical analysis, strengths and limitations

---

## Everyone: final chapters

- **Ch 7, Ethics and AI Usage Declaration:** each person sends P1 their AI-usage log. Ethical points to cover: hallucinated facts in summaries, bias in news data, licences (XL-Sum is CC BY-NC-SA 4.0, and Gemma has its own terms of use), and possible data contamination.
- **Ch 8, Conclusion and Future Work:** written together after the Week 13 analysis session. Ideas for future work: Malay evaluation with human-written references, LoRA fine-tuning of the LLMs, larger models such as SEA-LION.
- **Send chapters to P1 by the end of Week 13** for merging. The whole report must stay **within 20 pages**.
