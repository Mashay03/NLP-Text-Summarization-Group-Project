"""Gradio demo: paste an article, pick a model, get a one-sentence summary.

Run from the repository root:
  python app/app.py            local
  python app/app.py --share    Colab: prints a temporary public link
"""
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from models import LANGS, MT5_MAX_INPUT, Summariser, load_examples

CHOICES = {"Qwen3 4B": "qwen", "Gemma 3 4B": "gemma", "mT5-XLSum (fine-tuned)": "mt5"}
MAX_WORDS = 3000  # keeps a pasted book from exhausting GPU memory
_loaded = None


def get_model(key):
    """Keep one model in memory and swap when the user picks another."""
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
        raise gr.Error(f"Article has {n_words} words. The limit is {MAX_WORDS}.")
    lang = {v: k for k, v in LANGS.items()}[language]
    key = CHOICES[model_name]
    try:
        examples = load_examples(lang, 2) if two_shot and key != "mt5" else []
    except FileNotFoundError:
        raise gr.Error("Few-shot examples are missing. Run: python src/fewshot.py")

    model = get_model(key)
    model.reset_peak()
    r = model(article, lang, examples)
    info = (f"{n_words} words in, {len(r['summary'].split())} words out. "
            f"{r['seconds']:.1f} s, {r['output_tokens'] / r['seconds']:.1f} tokens/s on {model.gpu}.")
    if model.peak_gb():
        info += f" Peak GPU memory {model.peak_gb():.1f} GB."
    if key == "mt5" and r["input_tokens"] >= MT5_MAX_INPUT:
        info += f" The article was cut to mT5's {MT5_MAX_INPUT}-token limit."
    return r["summary"], info


with gr.Blocks(title="News summariser") as demo:
    gr.Markdown("# News summariser\nOne-sentence summaries of English and Indonesian news. "
                "Models can state things the article does not say, so check the source.")
    with gr.Row():
        with gr.Column():
            article = gr.Textbox(label="Article", lines=14)
            language = gr.Radio(list(LANGS.values()), value="English", label="Language")
            model_name = gr.Radio(list(CHOICES), value="Qwen3 4B", label="Model",
                                  info="Changing model takes a minute or more while it loads.")
            two_shot = gr.Checkbox(label="Show the model two example summaries first",
                                   info="Qwen3 and Gemma 3 only")
            button = gr.Button("Summarise", variant="primary")
        with gr.Column():
            summary = gr.Textbox(label="Summary", lines=4)
            info = gr.Textbox(label="Run details", lines=3)
    button.click(summarise, [article, language, model_name, two_shot], [summary, info])

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)
