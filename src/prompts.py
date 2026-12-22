"""Prompt shared by every LLM run. Do not change it once full runs have started."""
# "About 20 words" matches the reference summaries. In a 10-article trial without it,
# Qwen3 hit the 64-token cap on 10 of 10 Indonesian and 2 of 10 English summaries.
PROMPTS = {
    "en": "Summarise the following news article in one sentence of about 20 words.\n\nArticle: {text}\n\nSummary:",
    "id": "Ringkaskan artikel berita berikut dalam satu kalimat, sekitar 20 kata.\n\nArtikel: {text}\n\nRingkasan:",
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
