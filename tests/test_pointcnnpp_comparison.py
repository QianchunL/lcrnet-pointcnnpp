"""Regression tests for paired comparison aggregation (CPU, no GPU imports)."""
import importlib.util
import unittest
import tempfile
from pathlib import Path

try:
    import torch
    import numpy
except ImportError:
    torch = None

if torch is not None:
    path = Path(__file__).resolve().parents[1] / "scripts/compare_pointcnnpp_registration_mini.py"
    spec = importlib.util.spec_from_file_location("comparison", path)
    comparison = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(comparison)


@unittest.skipIf(torch is None, "CPU dependencies installed in checkpoint CI")
class PairedMetricsTest(unittest.TestCase):
    def test_smoke_then_full_preserves_smoke_and_refuses_second_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "paired-recheck"
            comparison.prepare_output(output / "smoke", diagnostic=True)
            artifact = output / "smoke/comparison.json"
            artifact.write_text("diagnostic")
            comparison.prepare_output(output)
            self.assertEqual(artifact.read_text(), "diagnostic")
            self.assertTrue((output / ".full-run-started").is_file())
            with self.assertRaises(FileExistsError):
                comparison.prepare_output(output)

    def test_existing_full_artifact_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            artifact = output / "paired_results.csv"
            artifact.write_text("existing")
            with self.assertRaises(FileExistsError):
                comparison.prepare_output(output)
            self.assertEqual(artifact.read_text(), "existing")

    def test_all_pair_and_success_only_denominators(self):
        rows = [
            {"p1_success": 1, "p1_RRE_deg": 1., "p1_RTE_m": 0.1},
            {"p1_success": 0, "p1_RRE_deg": 9., "p1_RTE_m": 3.9},
        ]
        result = comparison.metrics_summary(rows, "p1")
        self.assertEqual(result["pairs"], 2)
        self.assertEqual(result["successes"], 1)
        self.assertEqual(result["RR"], 0.5)
        self.assertAlmostEqual(result["RTE_m"]["all_mean"], 2.)
        self.assertAlmostEqual(result["RTE_m"]["success_mean"], 0.1)
        self.assertEqual(result["RRE_deg"]["all_mean"], 5.)
        self.assertEqual(result["RRE_deg"]["success_mean"], 1.)

    def test_zero_success_mean_is_missing(self):
        result = comparison.metrics_summary(
            [{"b0_success": 0, "b0_RRE_deg": 10., "b0_RTE_m": 4.}], "b0")
        self.assertEqual(result["RR"], 0.)
        self.assertIsNone(result["RRE_deg"]["success_mean"])
        self.assertIsNone(result["RTE_m"]["success_mean"])


if __name__ == "__main__":
    unittest.main()
