"""CPU-only tests. Synthetic fixtures never enter results/."""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import p2_run
from prompts import build_messages


class FakeModel:
    key = "qwen"
    gpu = "test GPU"
    dtype = "bfloat16"
    settings = {"max_new_tokens": 64, "do_sample": False}
    load_s = 2.0
    model = None

    def __init__(self, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after

    def __call__(self, text, lang):
        self.calls += 1
        if self.fail_after and self.calls > self.fail_after:
            raise RuntimeError("simulated interruption")
        return {"summary": f"Test {text}", "seconds": 0.25,
                "output_tokens": 4, "input_tokens": 10}

    def reset_peak(self):
        pass

    def peak_gb(self):
        return 1.25


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        data = self.root / "data/processed"
        data.mkdir(parents=True)
        for lang in p2_run.LANGS:
            with (data / f"{lang}_test_200.csv").open("w", newline="") as stream:
                w = csv.DictWriter(stream, fieldnames=["sample_id", "text", "summary"])
                w.writeheader()
                for i in range(200):
                    w.writerow({"sample_id": f"{lang}_{i:03d}", "text": f"article {i}",
                                "summary": f"reference {i}"})

    def run_quietly(self, model, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            p2_run.run_language(model, "en", root=self.root, **kwargs)

    def test_indonesian_prompt_wording(self):
        message = build_messages("contoh", "id")[-1]["content"]
        self.assertEqual(message, "Ringkaskan artikel berita berikut dalam satu kalimat, sekitar 20 kata.\n\nArtikel: contoh\n\nRingkasan:")

    def test_trial_is_separate_and_resumable(self):
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            self.run_quietly(FakeModel(fail_after=4), trial=True)
        self.run_quietly(FakeModel(), trial=True)
        path = self.root / "trial/p2/qwen_en.csv"
        ids = [f"en_{i:03d}" for i in range(10)]
        self.assertEqual(len(p2_run.read_outputs(path, ids)), 10)
        meta = json.loads(path.with_name("qwen_en_meta.json").read_text())
        self.assertEqual(meta["completed_rows"], 10)
        self.assertEqual(meta["mean_input_tokens"], 10)
        self.assertEqual(meta["peak_gpu_mem_gb"], 1.25)
        self.assertFalse((self.root / "results/qwen_en.csv").exists())

    def test_full_output_and_signature_guard(self):
        self.run_quietly(FakeModel())
        path = self.root / "results/qwen_en.csv"
        self.assertEqual(len(p2_run.read_outputs(path, [f"en_{i:03d}" for i in range(200)])), 200)
        changed = FakeModel()
        changed.gpu = "different GPU"
        with self.assertRaisesRegex(ValueError, "environment or source changed"):
            self.run_quietly(changed)

    def test_bad_ids_and_missing_metadata_are_rejected(self):
        out = self.root / "results"
        out.mkdir()
        path = out / "qwen_en.csv"
        path.write_text(",".join(p2_run.FIELDS) + "\nen_001,summary,1,2\n")
        with self.assertRaisesRegex(ValueError, "IDs"):
            self.run_quietly(FakeModel())
        path.write_text(",".join(p2_run.FIELDS) + "\nen_000,summary,1,2\n")
        with self.assertRaisesRegex(ValueError, "missing metadata"):
            self.run_quietly(FakeModel())


if __name__ == "__main__":
    unittest.main()
