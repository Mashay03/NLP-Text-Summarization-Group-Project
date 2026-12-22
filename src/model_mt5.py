"""mT5-XLSum entry point for the P2 assignment."""

import argparse
from pathlib import Path

from p2_run import LANGS, run_language

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument("--lang", choices=(*LANGS, "both"), default="both")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trial", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()

    import torch
    from p2_models import Summariser

    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("PyTorch MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("PyTorch CUDA is unavailable")
    model = Summariser("mt5", device=args.device)
    try:
        for lang in LANGS if args.lang == "both" else (args.lang,):
            run_language(model, lang, trial=args.trial, root=ROOT)
    finally:
        model.unload()


if __name__ == "__main__":
    main()
