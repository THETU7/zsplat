import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_2g import matrix, select_trials
from report_2g import curve, measured, pairs, peak, refine, summarize
from score_2g import prediction, split_views


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_lichtfeld_caption_and_separator(self):
        folder = self.root / "eval_step_7000"
        folder.mkdir()
        for h, band in [(259, 20), (840, 42), (840, 20), (3000, 128)]:
            with self.subTest(height=h, band=band):
                grid = Image.new("RGB", (18, h + band))
                grid.paste("red", (11, band, 18, h + band))
                grid.save(folder / "view.png")
                tile = prediction(self.root, "lf", 7000, 0,
                                  {"name": "view.jpg"}, (7, h))
                self.assertEqual(tile.size, (7, h))
                self.assertEqual(tile.tobytes(), bytes([255, 0, 0]) * 7 * h)
        for size in [(18, 883), (19, 882), (18, 2654)]:
            Image.new("RGB", size).save(folder / "view.png")
            with self.assertRaises(ValueError):
                prediction(self.root, "lf", 7000, 0, {"name": "view.jpg"}, (7, 840))

    def test_matrix(self):
        cases = list(matrix(["room", "bicycle"], [500000, 1000000, 3000000, 0],
                            [0, 1, 2], True))
        self.assertEqual(len(cases), 170)
        self.assertEqual(len(cases), len(set(cases)))
        self.assertEqual([r[3:] for r in cases if r[0] == "graph"], [(0, 0)] * 2)

    def test_remaining_manifest(self):
        manifest = Path(__file__).resolve().parents[1] / "docs/2g/remaining.tsv"
        cases = list(matrix(["room", "bicycle"], [500000, 1000000, 3000000, 0],
                            [0, 1, 2], True))
        remaining = select_trials(cases, manifest, "360_v2")
        first = list(matrix(["room", "bicycle"], [500000], [0], True))
        self.assertEqual(len(remaining), 154)
        self.assertEqual(set(remaining), set(cases) - set(first))

    def test_split_and_incomplete_curve(self):
        path = self.root / "split.tsv"
        entries = [f"{'test' if i % 8 == 0 else 'train'}\t{10-i}\t{i}.jpg\n"
                   for i in range(9)]
        path.write_text("set\tid\tname\n" + "".join(entries))
        self.assertEqual([r["id"] for r in split_views(path)], ["10", "2"])
        path.write_text(path.read_text().replace("train", "test", 1))
        with self.assertRaises(ValueError):
            split_views(path)
        (self.root / "curve.csv").write_text("step,seconds,active,capacity,fps\n1000,1,1,2,3\n")
        (self.root / "views.csv").write_text("step,id,psnr,ssim,edge_mse\n1000,2,30,.9,.1\n")
        with self.assertRaises(ValueError):
            curve(self.root, {"2", "10"})
        (self.root / "views.csv").write_text(
            "step,id,psnr,ssim,edge_mse,raw_psnr\n1000,2,30,.9,.1,28\n")
        with self.assertRaisesRegex(ValueError, "incomplete raw metrics"):
            curve(self.root, {"2"})

    def test_metrics(self):
        (self.root / "pid").write_text("11")
        (self.root / "gpu.csv").write_text("11, 90\n12, 600\n11, 99\n")
        self.assertEqual(peak(self.root), 99)
        rounds = [dict(step=i, ms=i, eligible=i, survived=1, limit="none") for i in range(1, 21)]
        r = refine(rounds, 20)
        self.assertEqual((r["median_ms"], r["p95_ms"]), (10.5, 19))
        self.assertAlmostEqual(r["survival"], 20 / 210)
        out = self.root / "score-7000"
        (out / "metrics").mkdir(parents=True)
        (out / "edges.json").write_text('{"1.png": 0.01}')
        stats = {"images": {"1.png": dict(psnr=30, ssim=.9, lpips=.1)}}
        (out / "metrics/compare.json").write_text(json.dumps(stats))
        self.assertEqual(measured(self.root, 7000, {"1"})[0]["edge_mse"], .01)
        with self.assertRaises(ValueError):
            measured(self.root, 7000, {"1", "2"})

    def test_corrected_curve_and_raw_export_scores(self):
        (self.root / "room.tsv").write_text("set\tid\tname\ntest\t1\ta.jpg\ntrain\t2\tb.jpg\n")
        run = self.root / "trial"
        run.mkdir()
        steps = range(1000, 30001, 1000)
        (run / "seconds").write_text("31")
        (run / "refine.csv").write_text("step,limit\n")
        (run / "curve.csv").write_text("step,seconds,active,capacity,fps\n" + "".join(
            f"{i},{i / 1000},42,42,30\n" for i in steps))
        (run / "views.csv").write_text(
            "step,id,psnr,ssim,edge_mse,camera_psnr,camera_ssim,nearest_psnr,nearest_ssim,"
            "raw_psnr,raw_ssim\n" + "".join(
                f"{i},1,27,.9,.1,24,.8,27,.9,23,.7\n" for i in steps))
        for step in (7000, 30000):
            out = run / f"score-{step}"
            (out / "metrics").mkdir(parents=True)
            (out / "edges.json").write_text('{"1.png": 0.1}')
            data = {"images": {"1.png": dict(psnr=23.1, ssim=.71, lpips=.2)}}
            (out / "metrics/compare.json").write_text(json.dumps(data))
        results, views, history = summarize(self.root, "trial", ("z", "room", "mrnf", 0, 0))
        first = history[0]
        self.assertEqual((first["psnr"], first["ssim"], first["edge_mse"]), (27, .9, .1))
        self.assertEqual((first["raw_psnr"], first["raw_ssim"]), (23, .7))
        self.assertEqual((first["camera_psnr"], first["nearest_ssim"]), (24, .9))
        self.assertEqual(results[0]["time_25db"], 1)
        for row in results + views:
            self.assertEqual((row["score_source"], row["psnr"], row["ssim"]),
                             ("raw_rgb", 23.1, .71))

    def test_pairs_require_same_cap_and_seed(self):
        def record(backend, seed, cap, psnr):
            return dict(backend=backend, scene="room", preset="mrnf", cap=cap,
                        seed=seed, step=7000, psnr=psnr)
        results = list(pairs([record("z", 0, 0, 25), record("lf", 0, 500000, 25),
                              record("lf", 1, 0, 26), record("z", 1, 0, 27)]))
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["psnr"], 1)
        self.assertIsNone(results[0]["psnr_sd"])


if __name__ == "__main__":
    unittest.main()
