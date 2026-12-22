# P2 handoff to P4

Use the four CSVs and matching metadata in `results/`. Join on `sample_id` to the fixed test files in `data/processed/` for reference summaries. The CSVs contain the generated summaries, inference seconds and output token counts. Keep the raw outputs unchanged for evaluation.

| Run | Rows | Mean seconds | At token limit |
| --- | ---: | ---: | ---: |
| qwen_en | 200 | 7.725 | 1 |
| qwen_id | 200 | 14.887 | 6 |
| mt5_en | 200 | 12.866 | 0 |
| mt5_id | 200 | 10.929 | 0 |

All four files passed the ID, input hash, count and timing checks. There are no empty summaries. Review the flagged Qwen IDs in `results/p2_validation.json` for truncation or unsupported claims. The token-limit check flags counts at the configured maximum and does not establish whether every such output was truncated.

Qwen used INT4 projection weights on the custom Metal runtime. mT5 used float32 on PyTorch MPS. The timings reflect these different deployments. Allocation counters do not measure physical VRAM consistently across backends.

The English Qwen prompt was unchanged when the Indonesian wording was corrected. The English run’s original prompt module is in `provenance/qwen_en/src/prompts.py`. Indonesian Qwen was rerun with “Ringkaskan”. The mT5 model receives the article directly.

See `report/P2_sections.md`, `report/P2_examples.md` and `report/P2_AI_usage.md` for report materials. P4 should compute the evaluation metrics and record the team’s actual human-review ratings.
