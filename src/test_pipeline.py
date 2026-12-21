"""Quick self-check, no downloads: python src/test_pipeline.py"""
import numpy as np
import pandas as pd

from evaluate import bootstrap_ci
from fewshot import pick
from models import lead1
from prompts import build_messages, clean_output

assert lead1("Mr. Lee won. He smiled.") == "Mr. Lee won."
assert lead1('"It is over," said Dr. Tan. "Go home." They left.') == '"It is over," said Dr. Tan.'
assert lead1("Harga naik 3.5 persen. Warga protes.") == "Harga naik 3.5 persen."
assert lead1("No full stop here") == "No full stop here"

msgs = build_messages("ARTIKEL", "id", [{"text": "A", "summary": "B"}])
assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
assert msgs[-1]["content"].startswith("Ringkaslah") and "ARTIKEL" in msgs[-1]["content"]
assert clean_output("Here is a summary:\nRain fell.\nMore text") == "Rain fell."
assert clean_output("Ringkasan: Hujan turun.") == "Hujan turun."

lo, hi = bootstrap_ci(np.arange(100))
assert lo < 49.5 < hi and 8 < hi - lo < 15  # theory: about 11.3

val = pd.DataFrame({"text": [" ".join([f"w{i}"] * 150) for i in range(5)],
                    "summary": " ".join(["s"] * 20)})
seen = set(val["text"][:3])
assert not {e["text"] for e in pick(val, seen)} & seen
print("all checks passed")
