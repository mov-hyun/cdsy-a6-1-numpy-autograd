"""MNIST_DATA_DIR로 원본 데이터 경로를 지정하면 실제 제출 명령을 검증한다."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(os.environ.get("MNIST_DATA_DIR"), "공식 MNIST 통합 테스트는 MNIST_DATA_DIR 설정 시 실행")
class MnistAcceptanceTests(unittest.TestCase):
    def test_default_training_passes_in_one_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "metrics.json"
            result = subprocess.run(
                [sys.executable, "train_mnist.py", "--seed", "42", "--data-dir",
                 os.environ["MNIST_DATA_DIR"], "--output", str(out)],
                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
            report = json.loads(out.read_text())
            self.assertEqual((report["epochs"], report["train_count"], report["test"]["count"]),
                             (1, 60000, 10000))
            self.assertEqual(sum(w["examples"] for w in report["training_windows"]), 60000)
            self.assertGreaterEqual(report["test"]["correct"], 9500)
            self.assertTrue(report["passed"])
