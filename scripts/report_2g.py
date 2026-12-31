"""Validate 2G results and summarize only complete runs. No GPU needed."""
import argparse
import csv
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

from score_2g import split_views


# score_2g compares exported RGB8 images independently of the trainer's metrics.
SCORE_SOURCE = {"z": "raw_rgb", "lf": "lf_eval_png", "graph": "graph_render_png"}


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def peak(run):
    if not (run / "pid").exists():
        return None
    pid = (run / "pid").read_text().strip()
    with (run / "gpu.csv").open() as stream:
        return max((int(r[1]) for r in csv.reader(stream, skipinitialspace=True)
                    if len(r) == 2 and r[0] == pid and r[1].isdigit()), default=None)


def curve(run, expected):
    by_step = defaultdict(dict)
    views = rows(run / "views.csv")
    metrics = ["psnr", "ssim", "edge_mse"]
    for prefix in ("raw", "camera", "nearest"):
        pair = [f"{prefix}_psnr", f"{prefix}_ssim"]
        if views and any(key in views[0] for key in pair):
            if not all(key in views[0] for key in pair):
                raise ValueError(f"incomplete {prefix} metrics")
            metrics.extend(pair)
    for row in views:
        step, view = int(row["step"]), row["id"]
        if view in by_step[step]:
            raise ValueError("duplicate view")
        by_step[step][view] = row
    result = {}
    for record in rows(run / "curve.csv"):
        step = int(record["step"])
        if step in result or set(by_step[step]) != expected:
            raise ValueError(f"invalid evaluation at {step}")
        result[step] = dict(step=step, seconds=float(record["seconds"]),
                            active=int(record["active"]), capacity=int(record["capacity"]),
                            fps=float(record["fps"]))
        for metric in metrics:
            result[step][metric] = stats.mean(float(r[metric]) for r in by_step[step].values())
        # Older runs reported raw PSNR/SSIM even when nearest_* was present.
        if "raw_psnr" not in metrics:
            result[step].update(raw_psnr=result[step]["psnr"], raw_ssim=result[step]["ssim"])
    return result


def refine(rounds, step):
    sample = [r for r in rounds if int(r["step"]) <= step]
    times = sorted(float(r["ms"]) for r in sample)
    eligible = sum(int(r["eligible"]) for r in sample)
    alive = sum(int(r["survived"]) for r in sample)
    if any(int(r["survived"]) > int(r["eligible"]) for r in sample):
        raise ValueError("invalid two-round survival")
    return dict(median_ms=stats.median(times) if times else None,
                p95_ms=times[math.ceil(.95 * len(times)) - 1] if times else None,
                survival=alive / eligible if eligible else None,
                limited=sum(r["limit"] != "none" for r in sample))


def measured(run, step, ids):
    out = run / f"score-{step}"
    data = json.loads((out / "metrics/compare.json").read_text())
    edges = json.loads((out / "edges.json").read_text())
    if set(data["images"]) != set(edges) or set(edges) != {i + ".png" for i in ids}:
        raise ValueError("incomplete image comparison")
    values = {key: stats.mean(float(r[key]) for r in data["images"].values())
              for key in ("psnr", "ssim", "lpips")}
    values["edge_mse"] = stats.mean(edges.values())
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("non-finite score")
    views = [dict(id=int(key[:-4]), **{metric: round(stats[metric], 7)
                                      for metric in ("psnr", "ssim", "lpips")},
                  edge_mse=round(edges[key], 9))
             for key, stats in data["images"].items()]
    return values, views


def summarize(root, name, trial):
    backend, scene, preset, cap, seed = trial
    run = root / name
    ids = {r["id"] for r in split_views(root / f"{scene}.tsv")}
    if backend == "z":
        history = curve(run, ids)
        if not set(range(1000, 30001, 1000)).issubset(history):
            raise ValueError("missing curve samples")
        rounds = rows(run / "refine.csv")
    elif backend == "lf":
        counts = {int(r["iteration"]): int(r["num_gaussians"]) for r in rows(run / "metrics.csv")}
    result, views, samples = [], [], []
    identity = dict(backend=backend, scene=scene, preset=preset, cap=cap, seed=seed,
                    score_source=SCORE_SOURCE[backend])
    if backend == "z":
        samples = [dict(scene=scene, preset=preset, seed=seed, cap=cap, **r)
                   for r in history.values()]
    for step in (7000, 30000):
        means, per_view = measured(run, step, ids)
        views.extend(dict(**identity, step=step, **r) for r in per_view)
        record = dict(**identity, step=step, **means)
        if step == 30000:
            record.update(peak_mib=peak(run), wall_s=float((run / "seconds").read_text()))
        if backend == "z":
            sample = history[step]
            for key in ("active", "capacity", "seconds", "fps"):
                record[key] = sample[key]
            record.update(refine(rounds, step))
            record["time_25db"] = next((r["seconds"] for k, r in sorted(history.items())
                                         if k <= step and k % 1000 == 0 and r["psnr"] >= 25),
                                        "unreached")
        elif backend == "lf":
            record["active"] = counts[step]
        else:
            path = run / "point_cloud" / f"iteration_{step}" / "point_cloud.ply"
            with path.open("rb") as stream:
                record["active"] = next(int(line.split()[2]) for line in stream
                                        if line.startswith(b"element vertex "))
        result.append(record)
    return result, views, samples


def by_seed(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["backend"], r["scene"], r["preset"], r["cap"], r["step"]].append(r)
    for (backend, scene, preset, cap, step), group in groups.items():
        summary = dict(backend=backend, scene=scene, preset=preset, cap=cap, step=step,
                       seeds=" ".join(str(r["seed"]) for r in group),
                       score_source=SCORE_SOURCE[backend])
        for key in ("psnr", "ssim", "lpips", "edge_mse", "active", "peak_mib",
                    "wall_s", "seconds", "fps", "median_ms", "p95_ms", "survival"):
            sample = [r[key] for r in group if r.get(key) is not None]
            if sample:
                summary[key] = stats.mean(sample)
                summary[key + "_sd"] = stats.stdev(sample) if len(sample) > 1 else None
        yield summary


def pairs(records):
    index = {(r["backend"], r["scene"], r["preset"], r["cap"], r["seed"], r["step"]): r
             for r in records}
    groups = defaultdict(list)
    for (backend, scene, preset, cap, seed, step), current in index.items():
        if backend != "z":
            continue
        ref = "graph" if preset == "vanilla" else "lf"
        baseline = index.get((ref, scene, preset, cap, seed, step))
        if baseline:
            groups[ref, scene, preset, cap, step].append((current, baseline))
    for (ref, scene, preset, cap, step), group in groups.items():
        summary = dict(reference=ref, scene=scene, preset=preset, cap=cap, step=step,
                       seeds=" ".join(str(a["seed"]) for a, _ in group),
                       score_source=SCORE_SOURCE["z"], reference_source=SCORE_SOURCE[ref])
        for key in ("psnr", "ssim", "lpips", "edge_mse", "active", "peak_mib", "wall_s"):
            delta = [a[key] - b[key] for a, b in group
                     if a.get(key) is not None and b.get(key) is not None]
            if delta:
                summary[key] = stats.mean(delta)
                summary[key + "_sd"] = stats.stdev(delta) if len(delta) > 1 else None
        yield summary


def write(path, records):
    with path.open("w", newline="") as stream:
        fields = dict.fromkeys(key for r in records for key in r)
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def report(root):
    plan = json.loads((root / "plan.json").read_text())
    records, pending, views, samples = [], [], [], []
    for name, item in plan.items():
        run = root / name
        status = (run / "status").read_text().strip() if (run / "status").exists() else "pending"
        if status == "complete":
            try:
                result, images, history = summarize(root, name, item["trial"])
                records.extend(result)
                views.extend(images)
                samples.extend(history)
                continue
            except (ValueError, KeyError, TypeError, OSError, StopIteration) as exc:
                status = f"invalid: {exc}"
        pending.append(dict(name=name, status=status, peak_mib=peak(run)))
    paired = list(pairs(records))
    worst = {}
    for row in paired:
        key = row["reference"], row["preset"], row["cap"], row["step"]
        if key not in worst or row["psnr"] < worst[key]["psnr"]:
            worst[key] = row
    write(root / "results.csv", records)
    write(root / "views.csv", views)
    write(root / "curves.csv", samples)
    write(root / "summary.csv", list(by_seed(records)))
    write(root / "paired.csv", paired)
    write(root / "worst.csv", list(worst.values()))
    write(root / "incomplete.csv", pending)
    print(f"{len(records)//2}/{len(plan)} complete, {len(pending)} incomplete")
    return bool(pending)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    raise SystemExit(report(parser.parse_args().root))
