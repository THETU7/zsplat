import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replay_adam import kernels, summarize


class ReplayAdamTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run_dir = Path(directory.name)

    def test_separate_training_flush_and_holdout(self):
        db = self.run_dir / "trace.sqlite"
        with sqlite3.connect(db) as connection:
            connection.executescript("""
                CREATE TABLE StringIds(id, value);
                INSERT INTO StringIds VALUES (1, 'color_kernel'), (2, 'fused_sh');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                    shortName, registersPerThread, staticSharedMemory, start, end);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                    (1, 38, 11776, 0, 1000), (2, 40, 16128, 1000, 4000),
                    (1, 41, 256, 4000, 6000), (1, 38, 11776, 6000, 10000);
            """)
        measured = {r["kernel"]: r["mean_us"] for r in kernels(db, 1)}
        self.assertEqual(measured, dict(color_kernel=1, fused_sh=3, flush=2, holdout=4))
        with self.assertRaisesRegex(ValueError, "degree-three"):
            list(kernels(db, 2))

    def test_resume_uses_absolute_steps_and_logged_camera_ids(self):
        root = self.run_dir
        for name, data in (("exit_code", "0"), ("seconds", "1"), ("pid", "10"),
                           ("gpu.csv", "t, 10, 560\nt, 11, 2000\n")):
            (root / name).write_text(data)
        log = root / "train.log"
        log.write_text("preset mrnf, density mrnf, total 30000, cap 500000,\n"
                       "iteration 4001, image 12, loss 0.25, gaussians 500000\n"
                       "iteration 4075, image 7, loss 0.12, gaussians 500000, "
                       "append_limit none, refine_ms 3.9\nTraining throughput: 150 steps/s\n")
        result = summarize(root, 75)
        self.assertEqual(result["refines"], 1)
        self.assertEqual(result["refine_ms"], 3.9)
        self.assertEqual(result["train_s"], .5)
        self.assertEqual(result["peak_mib"], 560)
        log.write_text(log.read_text().replace("image 7", "image 9"))
        self.assertNotEqual(result["sequence"], summarize(root, 75)["sequence"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summarize(root, 76)


if __name__ == "__main__":
    unittest.main()
