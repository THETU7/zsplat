import io
import json
import sqlite3
import struct
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_p9 import MODES, check_lichtfeld, dataset, memory, repeated, report, trials
from report_2g import rows
from trace_training import plan, profile
from training_probe.cache import MIB, Cache, analyze


class BenchmarkP9Test(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.args = Namespace(data=self.root, output=self.root, train="new", baseline=None,
                              lf="lf", cases=["full"], modes=MODES, steps=100, abba=False)

    def test_commands(self):
        default, fp32, regular, compressed, lf_default, lf = [cmd for _, cmd in trials(self.args)]
        self.assertEqual(default[6:], [])
        self.assertIn("--benchmark", fp32)
        self.assertIn("--no-compact-sh", fp32)
        self.assertNotIn("--compact-sh", fp32)
        self.assertEqual(regular[-2:], ["--compact-sh", "--sparse-sh"])
        self.assertEqual(compressed[-1], "--compact-adam")
        self.assertNotIn("--max-width", lf_default)
        self.assertEqual(lf[lf.index("--max-width") + 1], "0")
        self.assertEqual(lf[lf.index("--max-cap") + 1], "500000")
        self.args.baseline, self.args.abba, self.args.modes = "old", True, ["regular"]
        plan = list(trials(self.args))
        self.assertEqual([cmd[0] for _, cmd in plan], ["old", "new", "new", "old"])
        self.assertEqual(len(set(run for run, _ in plan)), 4)

    def test_fp32_with_old_baseline(self):
        old = self.root / "old"
        old.write_text("#!/bin/sh\necho 'usage: zsplat_train colmap [--compact-sh]' >&2\nexit 1\n")
        old.chmod(0o700)
        self.args.baseline, self.args.modes = old, ["fp32"]
        baseline, current = [cmd for _, cmd in trials(self.args)]
        self.assertNotIn("--no-compact-sh", baseline)
        self.assertIn("--no-compact-sh", current)

    def test_probe_reorders_pairs_and_keeps_trim_boundary(self):
        for fixed in (False, True):
            mixed, grouped = [list(plan(name, 8, 2, fixed, "both", 4))
                              for name in ("mix", "group")]
            self.assertCountEqual(mixed, grouped)
            action = "fixed" if fixed else "train"
            self.assertEqual([sample for op, sample, _ in grouped[:10] if op == action],
                             [0, 4, 1, 5, 2, 6, 3, 7])
            self.assertEqual([op for op, _, _ in grouped[18:20]], ["driver_trim", "tensor_trim"])
            self.assertEqual(grouped[28], (action, 0 if fixed else 24, "4"))

    def test_repeat_summary(self):
        records = [dict(steps=100, executable=exe, train_s=t, steps_s=100 / t)
                   for exe, t in (("a", 1), ("b", 1), ("b", 1), ("a", 3))]
        a, b = repeated(records)
        self.assertEqual(a["pooled_steps_s"], 50)
        self.assertEqual(b["steps_s_sd"], 0)

    def test_gpu_peak_uses_event_time_and_launch_phase(self):
        with sqlite3.connect(self.root / "trace.sqlite") as db:
            db.executescript("""
                CREATE TABLE NVTX_EVENTS(globalTid, start, end, text);
                INSERT INTO NVTX_EVENTS VALUES (1, 0, 10, 'sort'), (1, 10, 20, 'loss');
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid, start, correlationId);
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                    (1, 2, 1), (1, 3, 2), (1, 10, 3), (2, 4, 4);
                CREATE TABLE CUDA_GPU_MEMORY_USAGE_EVENTS(
                    start, correlationId, memKind, memoryOperationType, bytes);
                INSERT INTO CUDA_GPU_MEMORY_USAGE_EVENTS VALUES
                    (0, NULL, 2, 0, 100), (1, 4, 5, 0, 1000),
                    (12, 1, 2, 0, 70), (15, 4, 2, 1, 70);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, correlationId);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                    (13, 14, 2), (21, 2021, 3);
            """)
        phases = {r["phase"]: r for r in profile(self.root)}
        self.assertEqual(phases["sort"]["allocated_bytes"], 70)
        self.assertEqual(phases["sort"]["net_peak_bytes"], 170)
        self.assertEqual(phases["loss"]["net_peak_bytes"], 100)
        self.assertEqual(phases["loss"]["gpu_ms"], .002)

    def prepare(self, modes):
        source = self.root / "garden"
        (source / "images").mkdir(parents=True)
        (source / "sparse/0").mkdir(parents=True)
        with (source / "sparse/0/images.bin").open("wb") as stream:
            stream.write(struct.pack("<Q", 3))
            for key, name in enumerate(["c.jpg", "a.jpg", "b.jpg"], 1):
                stream.write(struct.pack("<i60x", key) + name.encode() + b"\0")
                stream.write(struct.pack("<Q24x", 1))
                Image.new("RGB", (6, 4)).save(source / "images" / name)
        self.args.modes = modes
        runs = []
        for run, cmd in trials(self.args):
            run.mkdir()
            runs.append(run)
            (run / "cmd.json").write_text(json.dumps(cmd))
            (run / "seconds").write_text("5.2")
            (run / "pid").write_text("11")
            (run / "gpu.csv").write_text("t, 11, 10\nt, 22, 999\nt, 11, 20\n")
        return runs

    def test_mrnf_split_sequence_and_dimensions(self):
        runs = self.prepare(["regular", "compressed"])
        split = "set\tid\tname\ntest\t2\ta.jpg\ntrain\t3\tb.jpg\ntrain\t1\tc.jpg\n"
        self.assertEqual(dataset(self.root / "garden/images"), ((6, 4), split))
        for run in runs:
            (run / "split.tsv").write_text(split)
            (run / "training.ckpt").touch()
            (run / "model.ply").touch()
            (run / "train.log").write_text(
                "preset mrnf, total 30000, cap 500000,\n"
                "iteration 1, image 1, loss 0.9, gaussians 42\n"
                "iteration 100, image 3, loss 0.3, gaussians 42\n")
            (run / "curve.csv").write_text("step,seconds,active,capacity,fps\n100,5,42,42,30\n")
            (run / "refine.csv").write_text("step,limit\n")
            (run / "views.csv").write_text("step,id,psnr,ssim,edge_mse\n100,2,30,.9,.1\n")
            Image.new("RGB", (6, 4)).save(run / "holdout.ppm")
            (run / "100").mkdir()
            (run / "100/2.rgb").write_bytes(b"6 4\n" + bytes(6 * 4 * 12))
        (runs[1] / "views.csv").write_text(
            "step,id,psnr,ssim,edge_mse,raw_psnr,raw_ssim\n100,2,32,.95,.1,29,.8\n")
        self.assertFalse(report(self.root, runs))
        curves = rows(self.root / "curves.csv")
        self.assertEqual([(r["psnr"], r["raw_psnr"]) for r in curves],
                         [("30.0", "30.0"), ("32.0", "29.0")])
        self.assertEqual([r["mode"] for r in rows(self.root / "results.csv")],
                         ["regular", "compressed"])
        path = runs[1] / "train.log"
        path.write_text(path.read_text().replace("image 3", "image 1"))
        self.assertTrue(report(self.root, runs))
        self.assertIn("sequence", rows(self.root / "incomplete.csv")[0]["error"])
        (runs[0] / "100/2.rgb").write_bytes(b"6 3\n")
        self.assertTrue(report(self.root, runs[:1]))
        self.assertIn("dimensions", rows(self.root / "incomplete.csv")[0]["error"])

    @staticmethod
    def lf_log(steps, resolution):
        return (f"Initializing trainer with {steps} iterations\n"
                "into scene: 3 train cameras\nStrategy: mrnf\n"
                "MRNF: pre-allocating capacity for 5000000 Gaussians\n"
                "Training dataloader seed: 42\n"
                f"MRNF blur-tolerant SSIM: {resolution} photos, blur sigma 0\n"
                f"Saving final project at iteration {steps}...\n"
                "✓ Training completed in 4000.125s (avg 7.5 iter/s)\n✓ Final splats: 42")

    def test_lf_default_without_holdout_or_config(self):
        run, = self.prepare(["lf-default"])
        (run / "train.log").write_text(self.lf_log(100, "6x4"))
        self.assertFalse(report(self.root, [run]))
        record, = rows(self.root / "results.csv")
        self.assertEqual((record["held"], record["seed"], record["cap"]), ("0", "42", "5000000"))

    def test_lf_default_checks_decoded_resolution_and_final_step(self):
        cmd = ["lf", "--headless", "--iter", "30000"]
        for size, expected in (((5187, 3361), "3840x2488"), ((2594, 1681), "2594x1681"),
                               ((1297, 840), "1297x840"), ((389, 259), "389x259")):
            result = {}
            log = self.lf_log(30000, expected)
            check_lichtfeld(self.root, cmd, log, result, range(3), size)
            self.assertEqual(result["resolution"], expected)
            self.assertEqual(result["lf_elapsed_s"], 4000.125)
        for old, new in (("389x259", "388x259"), ("iteration 30000", "iteration 300001"),
                         ("seed: 42", "seed: 0"), ("5000000", "500000"), ("Strategy:", "")):
            with self.assertRaises(ValueError):
                check_lichtfeld(self.root, cmd, log.replace(old, new), {}, range(3), size)

    def test_failed_run_preserves_pid_peak(self):
        run, = self.prepare(["regular"])
        (run / "exit_code").write_text("1")
        (run / "train.log").write_text("iteration 1, image 1\nOut of memory requesting 42 bytes")
        self.assertEqual(memory(run)["median_mib"], 15)
        self.assertTrue(report(self.root, [run]))
        failure, = rows(self.root / "incomplete.csv")
        self.assertEqual(failure["peak_mib"], "20")
        self.assertEqual(failure["request_bytes"], "42")
        self.assertEqual(failure["last_logged_step"], "1")

    def test_cache_budget_and_reuse(self):
        cache = Cache()
        size = 192 * MIB
        for expected in (0, size, size):
            cache.allocate(size)
            cache.release(size, 170 * MIB, False)
            self.assertEqual(cache.idle, expected)
        self.assertEqual(cache.counters(), (1, 2, 1))
        cache.trim(64 * MIB)
        self.assertEqual(cache.idle, 0)

    def test_bucket_replay_excludes_slab_and_tracks_downshift(self):
        (self.root / "total_bytes").write_text(str(96 * 160 * MIB))
        (self.root / "steps.csv").write_text("step,width,height\n1,4,4\n" +
                                             "".join(f"{s},1,1\n" for s in range(2, 6)))
        size, request = 80 * MIB, 65 * MIB
        (self.root / "events.csv").write_text(
            "step,op,bytes,bucket,capacity,cached\n1,alloc,8,0,0,0\n"
            f"1,acquire,0,{size},0,{size}\n1,alloc,{request},{size},{size},0\n"
            f"1,free,{request},{size},0,{size}\n")
        (self.root / "phases.csv").write_text(
            "step,phase,cached,hits,misses,evictions\n0,load,0,0,0,0\n"
            f"1,end,{size},0,1,0\n" + "".join(f"{s},end,{size},0,0,0\n" for s in range(2, 6)))
        observed, model, fine, strict, down = analyze(self.root)
        self.assertEqual(dict(observed, policy="model"), model)
        self.assertEqual((observed["misses"], observed["waste_peak_mib"]), (1, 15))
        self.assertEqual((fine["waste_peak_mib"], strict["last_idle_mib"]), (3, 0))
        self.assertEqual((down["downshifts"], down["last_idle_mib"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
