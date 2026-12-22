# P2 — Qwen3 and mT5-XLSum

This contribution uses the shared prompt in `src/prompts.py` with the corrected Indonesian
wording. Qwen requests one sentence of about 20 words. The full Qwen
results were generated after the prompt-length change in PR #2.

## Results

The four CSVs in `results/` each contain 200 fixed articles. The matching
metadata records the checkpoint, settings, input and source hashes, timing
configuration and sampled allocation measurements. `results/p2_validation.json`
contains the row and length checks. Give these files to P4 for evaluation.

Qwen ran through the local VRAM16 Metal implementation with INT4 projection
weights and float32 accumulation. mT5 ran with PyTorch MPS in float32. The
backends and precision differ. The memory counters measure backend allocations,
which can include memory outside the physical 4 GB VRAM.

The English Qwen output used the same English instruction, with the previous
Indonesian wording in the prompt module. Its exact module is preserved in
`provenance/qwen_en/src/prompts.py`. The Indonesian Qwen output was rerun with
“Ringkaskan”. The shared prompt change may affect other prompted models.
The team should check the Indonesian prompt used for those runs.

The mT5 outputs were retained from the original run. mT5 takes the article
directly, so the Qwen prompt change does not affect it. The exact source files
for that run are in `provenance/mt5/src/`. The first Qwen run used the earlier
prompt and is excluded from these results.

## Run on the Intel Mac

Use CPython 3.11, macOS, an AMD Radeon Pro 5500M and the Xcode command-line tools.
From the repository root, create a clean environment and build the Metal code.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-p2-local.txt
bash metal/build.sh
```

Download the pinned checkpoints once while online.

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554",
                  allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"])
snapshot_download("csebuetnlp/mT5_multilingual_XLSum", revision="2437a524effdbadc327ced84595508f1e32025b3",
                  allow_patterns=["*.safetensors", "*.bin", "*.json", "*.model", "*.txt"])
PY
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python src/p2_run.py --check-data
python src/model_qwen.py --trial
python src/model_mt5.py --trial
```

For a new full run in a clean copy without the existing P2 result files, use
`python src/model_qwen.py --full` and `python src/model_mt5.py --full`.
The runners check source and runtime signatures before resuming. Rebuilt
Metal binaries can change the signature, so preserve the original outputs
and use a clean copy for a new run.

```bash
python -m unittest discover -s tests -v
python tools/validate_p2.py
python tools/build_examples.py
```

The report sections, examples, AI usage record and review notes are in
`report/`. Chapters 3 and 5 were also updated in the linked group Google Doc.
The team should independently verify the findings and complete its own
critical analysis and AI declaration.

## Attribution

The fixed test sets come from [XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum)
by Hasan et al. (2021), distributed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The articles and reference summaries are from BBC News. Preserve attribution
and the applicable licence when sharing. The Metal runtime is adapted from
[VRAM16](https://github.com/alansyahmi/more-vram-intel-mac).
