"""Rebuild Chapter 6 human evaluation tables from the final, blinded review."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"
MODELS = {"gemma": ("Gemma3", "Gemma 3 zero-shot"),
          "qwen": ("Qwen3", "Qwen3 zero-shot"), "mt5": ("mT5", "mT5-XLSum")}


def read(name):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (RESULTS / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    # Blind order varies by article. Never infer model names from row positions.
    outputs = defaultdict(list)
    for model in MODELS:
        for lang in ("en", "id"):
            for row in read(f"{model}_{lang}"):
                outputs[row["sample_id"], row["generated_summary"]].append(model)

    rows = read("human_review_final")
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        sid = row["sample_id"]
        matches = outputs[sid, row["generated_summary"]]
        if len(matches) != 1 or (sid, matches[0]) in seen:
            raise ValueError(f"Missing, ambiguous or duplicate match for item {row['item']}")
        model = matches[0]
        seen.add((sid, model))
        row.update(model=MODELS[model][0], lang=sid[:2])
        for key, field in (("faithful", "faithfulness_avg"), ("fluent", "fluency_avg")):
            scores = [int(row[f"rater{i}_{key}"]) for i in (1, 2)]
            if not all(1 <= x <= 5 for x in scores):
                raise ValueError(f"Invalid rating on item {row['item']}")
            row[field] = sum(scores) / 2
        groups[model, sid[:2]].append(row)

    counts = Counter(r["sample_id"] for r in rows)
    if (len(counts) != 50 or set(counts.values()) != {3}
            or len({r["item"] for r in rows}) != 150
            or any(len(groups[m, l]) != 25 for m in MODELS for l in ("en", "id"))):
        raise ValueError("Expected three summaries per article and 25 articles per language")

    metrics = {(r["model"], r["lang"]): r for r in read("metrics_summary")}
    summary, comparison = [], []
    for (model, lang), group in sorted(groups.items(), key=lambda x: (MODELS[x[0][0]][0], x[0][1])):
        label, name = MODELS[model]
        automatic = metrics[name, lang]
        scores = dict(Faithfulness=mean(r["faithfulness_avg"] for r in group),
                      Fluency=mean(r["fluency_avg"] for r in group))
        summary.append(dict(model=label, lang=lang, **scores, Samples=len(group)))
        comparison.append(dict(model=name, lang=lang, Samples=len(group), **scores,
                               rougeL=automatic["rougeL"], bertscore_f1=automatic["bertscore_f1"]))
    write("human_evaluation_full", rows)
    write("human_evaluation_summary", summary)
    write("human_vs_automatic_comparison", comparison)
    for key, field in (("faithful", "faithfulness_avg"), ("fluent", "fluency_avg")):
        equal = sum(r[f"rater1_{key}"] == r[f"rater2_{key}"] for r in rows)
        print(f"{key}: {mean(r[field] for r in rows):.2f}, exact agreement {equal}/{len(rows)}")


if __name__ == "__main__":
    main()
