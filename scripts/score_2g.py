"""Score rendered holdouts from zsplat, LichtFeld or Graphdeco with one evaluator."""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def split_views(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    names = sorted(row["name"] for row in rows)
    test = [row for row in rows if row["set"] == "test"]
    if (len(names) < 2 or len(names) != len(set(names)) or len({r["id"] for r in rows}) != len(rows)
            or [r["name"] for r in test] != names[::8]
            or [r["name"] for r in rows if r["set"] == "train"] !=
            [name for i, name in enumerate(names) if i % 8]):
        raise ValueError("unexpected training or evaluation split")
    return test


def prediction(run, backend, step, index, row, size):
    if backend == "lf":
        png = Path(row["name"]).with_suffix(".png")
        image = Image.open(run / f"eval_step_{step}" / png).convert("RGB")
        w, h = size
        # LichtFeld caption_band_height scales with tile height. Older
        # comparisons used a fixed 20-pixel band.
        band = image.height - h
        if image.width != 2 * w + 4 or band not in (20, min(128, max(20, h // 20))):
            raise ValueError("unexpected LichtFeld comparison layout")
        return image.crop((w + 4, band, image.width, image.height))
    if backend == "graph":
        path = run / "test" / f"ours_{step}" / "renders"
        return Image.open(path / f"{index:05d}.png").convert("RGB")
    with (run / str(step) / (row["id"] + ".rgb")).open("rb") as stream:
        w, h = map(int, stream.readline().split())
        rgb = np.fromfile(stream, np.float32).reshape(3, h, w).transpose(1, 2, 0)
        if not np.isfinite(rgb).all():
            raise ValueError("non-finite render")
        return Image.fromarray((rgb.clip(0, 1) * 255 + .5).astype(np.uint8))


def score(run, backend, step, split, images, evaluator):
    test = split_views(split)
    if backend == "lf":
        records = json.loads((run / "per_image_metrics.json").read_text())
        if set(records) != {r["name"] for r in test}:
            raise ValueError("LichtFeld split mismatch")
    if backend == "graph":
        cameras = json.loads((run / "cameras.json").read_text())
        with split.open() as stream:
            ordered = [r["name"] for r in csv.DictReader(stream, delimiter="\t")]
        if [c["img_name"] for c in cameras] != ordered:
            raise ValueError("Graphdeco split mismatch")
    out = run / f"score-{step}"
    ref, pred = out / "ref", out / "pred"
    ref.mkdir(parents=True, exist_ok=True)
    pred.mkdir(exist_ok=True)
    edges = {}
    for index, row in enumerate(test):
        target = Image.open(images / row["name"]).convert("RGB")
        image = prediction(run, backend, step, index, row, target.size)
        if image.size != target.size:
            raise ValueError("render dimensions mismatch")
        if backend == "graph":
            gt = run / "test" / f"ours_{step}" / "gt" / f"{index:05d}.png"
            if not np.array_equal(np.asarray(Image.open(gt)), np.asarray(target)):
                raise ValueError("Graphdeco target mismatch")
        name = row["id"] + ".png"
        target.save(ref / name)
        image.save(pred / name)
        x = np.asarray(target, dtype=float) / 255
        edge = np.zeros(x.shape[:2], bool)
        edge[1:] |= np.abs(np.diff(x, axis=0)).mean(2) > .1
        edge[:, 1:] |= np.abs(np.diff(x, axis=1)).mean(2) > .1
        diff = np.asarray(image, dtype=float) / 255 - x
        edges[name] = float(np.square(diff[edge]).mean()) if edge.any() else 0.
    (out / "edges.json").write_text(json.dumps(edges, indent=2))
    with (out / "compare.log").open("w") as log:
        subprocess.run([evaluator, "compare", ref, pred, "-o", out / "metrics"],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("backend", choices=["z", "lf", "graph"])
    parser.add_argument("step", type=int)
    parser.add_argument("split", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("evaluator", type=Path)
    score(**vars(parser.parse_args()))
