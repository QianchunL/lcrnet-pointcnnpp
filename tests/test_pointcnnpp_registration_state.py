"""CPU regression tests for checkpoint resume and derived best-weight recovery."""
import importlib.util
import random
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
if torch is not None:
    spec = importlib.util.spec_from_file_location(
        "registration", ROOT / "scripts/train_pointcnnpp_registration_mini.py")
    registration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(registration)


@unittest.skipIf(torch is None, "CPU torch/numpy required; installed by checkpoint CI job")
class ResumeTests(unittest.TestCase):
    def test_optimizer_scheduler_and_rng_resume(self):
        # Real CPU optimization: uninterrupted and serialized/resumed paths agree.
        torch.manual_seed(10)
        random.seed(10)
        np.random.seed(10)
        model = torch.nn.Linear(3, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)

        def step(m, o, s):
            x = torch.randn(4, 3) * (random.random() + float(np.random.rand()))
            o.zero_grad()
            m(x).square().mean().backward()
            o.step()
            s.step()
        step(model, optimizer, scheduler)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "last.pth.tar"
            registration.atomic_save({
                "model": registration.cpu_state(model.state_dict()),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "rng": registration.rng_state()}, path)
            step(model, optimizer, scheduler)
            expected = registration.cpu_state(model.state_dict())
            restored = torch.nn.Linear(3, 1)
            opt = torch.optim.Adam(restored.parameters(), lr=0.01)
            sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)
            saved = torch.load(path, map_location="cpu", weights_only=False)
            restored.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            sched.load_state_dict(saved["scheduler"])
            registration.restore_rng(saved["rng"])
            step(restored, opt, sched)
            for key, value in restored.state_dict().items():
                torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
            self.assertEqual(sched.get_last_lr(), scheduler.get_last_lr())

    def test_publish_recovers_best_from_authoritative_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            row = {"epoch": 5, "val_RR": 0.8, "val_RTE": 0.3, "val_RRE": 1.0}
            saved = {"epoch": 5, "config": {"epochs": 10}, "best_epoch": 5,
                     "best_metrics": row, "best_model": {"weight": torch.tensor([3.])},
                     "history": [row]}
            (output / "best-val-RR.pth.tar").write_bytes(b"interrupted derived output")
            registration.publish(saved, output)
            best = torch.load(output / "best-val-RR.pth.tar", weights_only=False)
            self.assertEqual(best["epoch"], 5)
            self.assertEqual(float(best["model"]["weight"][0]), 3.)
            self.assertTrue((output / "metrics.csv").is_file())
            self.assertTrue((output / "summary.json").is_file())
            self.assertGreater(registration.selection({**row, "val_RTE": 0.2}),
                               registration.selection(row))


if __name__ == "__main__":
    unittest.main()
