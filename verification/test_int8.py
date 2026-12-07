"""Unit tests for the INT8 experiment code plus sanity checks on results."""

import json
import struct
import unittest
from pathlib import Path

import numpy as np

from int8test.metrics import (cosine_similarity, max_abs_error,
                              relative_frobenius_error, topk_overlap)
from int8test.quantize import dequantize, quantize_per_channel, roundtrip
from int8test.safetensors_io import SafetensorsFile

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


class TestQuantize(unittest.TestCase):
    def test_roundtrip_shape_and_type(self):
        w = np.array([[1.0, -2.0, 3.0], [0.0, 0.5, -0.25]], dtype=np.float32)
        q, scale = quantize_per_channel(w)
        self.assertEqual(q.dtype, np.int8)
        self.assertEqual(q.shape, w.shape)
        self.assertEqual(scale.shape, (2,))
        self.assertEqual(roundtrip(w).shape, w.shape)

    def test_known_values(self):
        # row max 2.0 -> scale 2/127; 1.0 -> round(63.5) = 64 -> 64*2/127
        w = np.array([[2.0, 1.0, -1.0]], dtype=np.float32)
        q, scale = quantize_per_channel(w)
        self.assertAlmostEqual(float(scale[0]), 2.0 / 127.0, places=7)
        self.assertEqual(int(q[0, 0]), 127)
        self.assertIn(int(q[0, 1]), (63, 64))
        self.assertEqual(int(q[0, 2]), -int(q[0, 1]))

    def test_range_never_exceeds_symmetric_int8(self):
        rng = np.random.default_rng(0)
        w = rng.normal(size=(64, 128)).astype(np.float32) * 10
        q, _ = quantize_per_channel(w)
        self.assertGreaterEqual(int(q.min()), -127)
        self.assertLessEqual(int(q.max()), 127)

    def test_zero_row_is_safe(self):
        w = np.zeros((3, 4), dtype=np.float32)
        w_rt = roundtrip(w)
        self.assertTrue(np.all(w_rt == 0.0))

    def test_error_is_small_for_typical_weights(self):
        rng = np.random.default_rng(1)
        w = rng.normal(size=(256, 512)).astype(np.float32) * 0.02
        err = relative_frobenius_error(w, roundtrip(w))
        self.assertLess(err, 0.01)


class TestMetrics(unittest.TestCase):
    def test_cosine_identical(self):
        a = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(cosine_similarity(a, a.copy()), 1.0, places=12)

    def test_cosine_orthogonal(self):
        self.assertAlmostEqual(
            cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, places=12)

    def test_rel_error_zero(self):
        a = np.arange(12, dtype=np.float32).reshape(3, 4)
        self.assertEqual(relative_frobenius_error(a, a.copy()), 0.0)

    def test_max_abs(self):
        self.assertAlmostEqual(max_abs_error([1.0, -5.0], [1.5, -4.0]), 1.0)

    def test_topk(self):
        a = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        b = np.array([4.9, 4.1, 2.9, 2.2, 0.9])
        self.assertEqual(topk_overlap(a, b, k=5), 1.0)
        self.assertEqual(topk_overlap(a, np.roll(a, 1), k=5), 1.0)
        with self.assertRaises(ValueError):
            topk_overlap(a, a, k=6)


class TestSafetensorsIO(unittest.TestCase):
    def _write_tiny(self, path):
        payload = np.arange(6, dtype=np.float32).tobytes()
        header = json.dumps({
            "w": {"dtype": "F32", "shape": [2, 3],
                  "data_offsets": [0, len(payload)]}
        }).encode()
        with open(path, "wb") as handle:
            handle.write(struct.pack("<Q", len(header)))
            handle.write(header)
            handle.write(payload)

    def test_read_roundtrip(self):
        path = ROOT / "results" / "_tiny_test.safetensors"
        RESULTS.mkdir(exist_ok=True)
        self._write_tiny(path)
        store = SafetensorsFile(path)
        self.assertEqual(store.names(), ["w"])
        arr = store.load("w")
        self.assertEqual(arr.shape, (2, 3))
        self.assertTrue(np.array_equal(arr, np.arange(6, dtype=np.float32).reshape(2, 3)))
        path.unlink()


class TestModelComponents(unittest.TestCase):
    def test_rmsnorm_scales_to_unit_rms(self):
        from int8test.model import rmsnorm
        rng = np.random.default_rng(2)
        x = rng.normal(size=(4, 32)).astype(np.float32)
        out = rmsnorm(x, np.ones(32, dtype=np.float32), 1e-5)
        rms = np.sqrt(np.mean(out * out, axis=-1))
        self.assertTrue(np.allclose(rms, 1.0, atol=1e-3))

    def test_rope_preserves_norm(self):
        from int8test.model import apply_rope
        rng = np.random.default_rng(3)
        x = rng.normal(size=(5, 3, 8)).astype(np.float32)
        y = apply_rope(x, np.arange(5), theta=10000.0)
        self.assertTrue(np.allclose(np.linalg.norm(x, axis=-1),
                                    np.linalg.norm(y, axis=-1), atol=1e-4))

    def test_silu(self):
        from int8test.model import _silu
        self.assertAlmostEqual(float(_silu(np.float32(0.0))), 0.0, places=7)


class TestRecordedResults(unittest.TestCase):
    """Sanity-check the saved experiment outputs (run `make run` first)."""

    def test_results_exist(self):
        for name in ("results.json", "e1_weight_errors.csv",
                     "e2_activation_errors.csv", "e3_agreement.csv",
                     "chart_e1_weight_error.png", "chart_e2_output_cosine.png",
                     "chart_e3_agreement.png"):
            self.assertTrue((RESULTS / name).is_file(), f"missing {name}")

    def test_summary_bounds(self):
        summary = json.loads((RESULTS / "results.json").read_text())
        self.assertLess(summary["e1_mean_rel_weight_error"], 0.05)
        self.assertGreater(summary["e2_mean_output_cosine"], 0.99)
        self.assertGreaterEqual(summary["e3_mean_top1_agreement"], 0.0)
        self.assertLessEqual(summary["e3_mean_top1_agreement"], 1.0)
        self.assertEqual(summary["e3_prompts"], 3)

    def test_e1_csv_covers_all_linears(self):
        lines = (RESULTS / "e1_weight_errors.csv").read_text().strip().splitlines()
        # 30 layers x 7 projections + embedding = 211 rows + header
        self.assertEqual(len(lines), 212)

    def test_e2_csv_covers_all_layers(self):
        lines = (RESULTS / "e2_activation_errors.csv").read_text().strip().splitlines()
        self.assertEqual(len(lines), 30 * 7 + 1)


if __name__ == "__main__":
    unittest.main()
