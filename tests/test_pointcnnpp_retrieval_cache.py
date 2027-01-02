"""Cache separation, manifest validation and storage-gate regression tests."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from integration.retrieval_cache import cache_root, check_manifest, capacity


class CacheTests(unittest.TestCase):
    def test_baseline_path_stays_compatible_and_p1_isolated(self):
        baseline = cache_root(Path("/data"), "a" * 64, "float16")
        self.assertEqual(str(baseline), "/data/feature(kpconv4)/aaaaaaaaaaaa-fp16")
        a = cache_root(Path("/data"), "a" * 64, "float16", {"width": 32})
        b = cache_root(Path("/data"), "a" * 64, "float16", {"width": 64})
        self.assertNotEqual(a, baseline)
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, cache_root(Path("/data"), "a" * 64, "float32", {"width": 32}))

    def test_reject_mixed_model_manifest(self):
        info = {"registration_sha256": "a", "feature_dtype": "float16",
                "encoder_descriptor": {"width": 32}}
        check_manifest(info, "a", "float16", {"width": 32})
        for checkpoint, dtype, spec in (("b", "float16", {"width": 32}),
                                        ("a", "float32", {"width": 32}),
                                        ("a", "float16", {"width": 64})):
            with self.assertRaises(RuntimeError):
                check_manifest(info, checkpoint, dtype, spec)
        check_manifest({"registration_sha256": "a",
                        "feature_dtype": "float16 on disk, float32 during retrieval training"},
                       "a", "float16", None)

    def test_capacity_requires_both_sequences_and_reserve(self):
        gib = 2**30
        expected = {"2": 100, "5": 100}
        self.assertFalse(capacity(expected, {"2": [gib // 10]}, 100 * gib)["estimated_fits"])
        samples = {"2": [gib // 10], "5": [gib // 10]}
        self.assertFalse(capacity(expected, samples, gib)["estimated_fits"])
        report = capacity(expected, samples, 100 * gib)
        self.assertTrue(report["estimated_fits"])
        self.assertAlmostEqual(report["estimated_total_gib"], 20., places=5)
        self.assertGreater(report["required_free_gib_with_margin"], report["estimated_remaining_gib"] + 4)


if __name__ == "__main__":
    unittest.main()
