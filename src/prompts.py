"""Prompt shared by every LLM run. Do not change it once full runs have started."""
PROMPTS = {
    "en": "Summarise the following news article in one sentence.\n\nArticle: {text}\n\nSummary:",
    "id": "Ringkaslah artikel berita berikut dalam satu kalimat.\n\nArtikel: {text}\n\nRingkasan:",
}
PREFIXES = ("Summary:", "Ringkasan:", "Here is a summary:", "Berikut ringkasannya:")


def build_messages(text, lang, examples=()):
    """Chat messages. Each few-shot example is one earlier user/assistant turn."""
    messages = []
    for ex in examples:
        messages += [{"role": "user", "content": PROMPTS[lang].format(text=ex["text"])},
                     {"role": "assistant", "content": ex["summary"]}]
    return messages + [{"role": "user", "content": PROMPTS[lang].format(text=text)}]


def clean_output(s):
    """Strip preambles such as 'Summary:' and keep the first line only."""
    s = s.strip()
    for prefix in PREFIXES:
        if s.lower().startswith(prefix.lower()):
            s = s[len(prefix):].strip()
    return s.split("\n")[0].strip()
