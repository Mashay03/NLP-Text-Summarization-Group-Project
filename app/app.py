```python
"""Gradio demo: English and Indonesian news summarisation."""

import sys
import time
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from models import LANGS, MT5_MAX_INPUT, Summariser, load_examples, lead1

CHOICES = {
    "Lead-1 (baseline)": "lead1",
    "mT5-XLSum (fine-tuned)": "mt5",
    "Qwen3 4B": "qwen",
    "Gemma 3 4B": "gemma",
}

MAX_WORDS = 3000
_loaded = None


def get_model(key):
    global _loaded

    if _loaded is None or _loaded.key != key:
        if _loaded:
            _loaded.unload()
            _loaded = None

        _loaded = Summariser(key)

    return _loaded


def summarise(article, language, model_name, two_shot):
    article = " ".join((article or "").split())
    n_words = len(article.split())

    if n_words < 30:
        raise gr.Error("Paste a news article of at least 30 words.")

    if n_words > MAX_WORDS:
        raise gr.Error(f"Article has {n_words} words. Limit: {MAX_WORDS}.")

    lang = {v: k for k, v in LANGS.items()}[language]
    key = CHOICES[model_name]

    # Lead-1 baseline
    if key == "lead1":
        start = time.perf_counter()
        result = lead1(article)
        seconds = time.perf_counter() - start

        info = (
            f"{n_words} words in, {len(result.split())} words out. "
            f"{seconds:.4f} seconds. No GPU required."
        )
        return result, info

    # Few-shot examples for Qwen and Gemma only
    try:
        examples = load_examples(lang, 2) if two_shot and key in ("qwen", "gemma") else []
    except FileNotFoundError:
        raise gr.Error("Few-shot examples are missing. Run: python src/fewshot.py")

    model = get_model(key)
    model.reset_peak()

    r = model(article, lang, examples)

    info = (
        f"{n_words} words in, {len(r['summary'].split())} words out. "
        f"{r['seconds']:.1f} s, "
        f"{r['output_tokens'] / max(r['seconds'], 0.0001):.1f} tokens/s "
        f"on {model.gpu}."
    )

    if model.peak_gb():
        info += f" Peak GPU memory: {model.peak_gb():.1f} GB."

    if key == "mt5" and r["input_tokens"] >= MT5_MAX_INPUT:
        info += f" Article may have been truncated at {MT5_MAX_INPUT} tokens."

    return r["summary"], info


with gr.Blocks(title="Cross-Lingual News Summariser") as demo:

    gr.Markdown(
        "# Cross-Lingual News Summariser\n"
        "Compare four summarisation approaches using English and Indonesian news articles. "
        "Always verify summaries against the original article."
    )

    with gr.Row():

        with gr.Column():
            article = gr.Textbox(label="News Article", lines=14)

            language = gr.Radio(
                list(LANGS.values()),
                value="English",
                label="Language"
            )

            model_name = gr.Radio(
                list(CHOICES),
                value="Qwen3 4B",
                label="Summarisation Model"
            )

            two_shot = gr.Checkbox(
                label="Enable two-shot prompting",
                info="Applies to Qwen3 and Gemma 3 only."
            )

            button = gr.Button("Summarise", variant="primary")

        with gr.Column():
            summary = gr.Textbox(label="Generated Summary", lines=5)
            info = gr.Textbox(label="Run Details", lines=4)

    button.click(
        summarise,
        inputs=[article, language, model_name, two_shot],
        outputs=[summary, info]
    )


if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)
```
