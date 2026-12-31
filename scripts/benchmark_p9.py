"""Run the P9 training matrix serially, or validate existing monitor directories.

Each run keeps its command, log, PID, 10 ms nvidia-smi samples and output files.
--report-only never launches training. Add --score to run missing 7k/30k scores
with score_2g after all timed processes exit. Use a fresh output for each batch.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import statistics as stats
import struct
import subprocess
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from PIL import Image

from benchmark_2g import STEPS, executable_digest, fp32_flags
from report_2g import SCORE_SOURCE, curve, measured, rows, write
from score_2g import score


CASES = {"full": ("garden", "images"), "half": ("garden", "images_2"),
         "small": ("garden", "images_4"), "room": ("room", "images_8")}
MODES = ("default", "fp32", "regular", "compressed", "lf-default", "lf")


def trials(args):
    for case in args.cases:
        scene, images = CASES[case]
        source = args.data / scene
        for mode in args.modes:
            if mode.startswith("lf"):
                run = args.output / f"{case}-{mode}"
                cmd = [args.lf, "--headless", "-d", source, "-o", run,
                       "--images", images, "--iter", args.steps]
                if mode == "lf":
                    cmd += ["-r", 1, "--max-width", 0, "--seed", 0, "--strategy",
                            "mrnf", "--eval", "--test-every", 8, "--max-cap", 500000]
                yield run, list(map(str, cmd))
                continue
            order = "ABBA" if args.abba else "AB" if args.baseline else "B"
            for n, variant in enumerate(order, 1):
                run = args.output / f"{case}-{mode}-{n}{variant}"
                exe = args.baseline if variant == "A" else args.train
                cmd = [exe, "colmap", source, source / images, run, args.steps]
                # The legacy preset rejects --benchmark and holds out one view.
                if mode != "default":
                    cmd += ["--benchmark", "--preset", "mrnf", "--seed", 0,
                            "--max-gaussians", 500000]
                if mode == "fp32":
                    cmd += fp32_flags(exe)
                if mode in ("regular", "compressed"):
                    cmd += ["--compact-sh", "--sparse-sh"]
                if mode == "compressed":
                    cmd.append("--compact-adam")
                yield run, list(map(str, cmd))


def environment(exe):
    def git(path, *args):
        return subprocess.check_output(["git", "-C", path, *args], text=True).strip()

    root = Path(__file__).resolve().parents[1]
    cache = exe.resolve().parent / "CMakeCache.txt"
    repository = exe.resolve().parents[1]
    fields = ("CMAKE_BUILD_TYPE:", "CMAKE_CXX_COMPILER:", "CMAKE_CUDA_COMPILER:",
              "CMAKE_CUDA_ARCHITECTURES:", "CMAKE_CUDA_FLAGS", "CMAKE_CXX_FLAGS")
    return dict(workspace_head=git(root, "rev-parse", "HEAD"),
                workspace_changes=git(root, "status", "--short"),
                ztensor=git(root / "third_party/ztensor", "rev-parse", "HEAD"),
                binary_checkout_head=git(repository, "rev-parse", "HEAD")
                if (repository / ".git").exists() else None,
                sha256=executable_digest(exe),
                cmake=[s for s in cache.read_text().splitlines()
                       if s.startswith(fields)] if cache.exists() else [],
                jpeg={k: v for k, v in os.environ.items() if k.startswith("ZSPLAT_JPEG_")},
                gpu_before=subprocess.check_output([
                    "nvidia-smi", "--query-gpu=name,driver_version,memory.used,utilization.gpu",
                    "--format=csv"], text=True).strip())


def run_trial(run, cmd):
    run.mkdir(parents=True)
    (run / "cmd.json").write_text(json.dumps(cmd))
    (run / "environment.json").write_text(json.dumps(environment(Path(cmd[0])), indent=2))
    with (run / "gpu.csv").open("w") as gpu, (run / "train.log").open("wb") as log:
        monitor = subprocess.Popen([
            "nvidia-smi", "--query-compute-apps=timestamp,pid,used_memory",
            "--format=csv,noheader,nounits", "-lms", "10"], stdout=gpu)
        try:
            start = time.monotonic()
            with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as proc:
                (run / "pid").write_text(str(proc.pid))
                status = proc.wait()
            (run / "seconds").write_text(str(time.monotonic() - start))
            (run / "exit_code").write_text(str(status))
        finally:
            monitor.terminate()
            monitor.wait()


def memory(run):
    pid = (run / "pid").read_text().strip()
    with (run / "gpu.csv").open() as stream:
        samples = sorted(int(r[-1]) for r in csv.reader(stream, skipinitialspace=True)
                         if len(r) in (2, 3) and r[-2] == pid and r[-1].isdigit())
    if not samples:
        raise ValueError(f"no GPU samples for PID {pid}")
    return dict(samples=len(samples), median_mib=stats.median(samples),
                p99_mib=samples[math.ceil(.99 * len(samples)) - 1], peak_mib=samples[-1])


@lru_cache(None)
def cameras(source):
    # Read the COLMAP ID/name pairs even for a standalone LF run. Skip poses
    # and variable-length 2D point tracks, they aren't needed for the split.
    path = source / "sparse/0/images.bin"
    views = []
    with path.open("rb") as stream:
        count, = struct.unpack("<Q", stream.read(8))
        for _ in range(count):
            image_id, = struct.unpack("<i60x", stream.read(64))
            name = bytearray()
            while (c := stream.read(1)) != b"\0":
                if not c:
                    raise ValueError(f"truncated image name in {path}")
                name.extend(c)
            views.append((name.decode(), image_id))
            points, = struct.unpack("<Q", stream.read(8))
            stream.seek(points * 24, 1)
        if stream.tell() != path.stat().st_size:
            raise ValueError(f"invalid COLMAP images in {path}")
    return sorted(views)


@lru_cache(None)
def dataset(images):
    views = cameras(images.parent)
    sizes = set()
    for name, _ in views:
        with Image.open(images / name) as image:
            sizes.add(image.size)
    if len(sizes) != 1:
        raise ValueError(f"expected one source resolution in {images}")
    lines = [f"{group}\t{key}\t{name}\n" for group in ("test", "train")
             for i, (name, key) in enumerate(views) if (i % 8 == 0) == (group == "test")]
    return sizes.pop(), "set\tid\tname\n" + "".join(lines)


def check_zsplat(run, cmd, log, result, split, views, size):
    steps = int(cmd[5])
    preset, cap = re.search(r"preset (\w+), .*? cap (\d+),", log).groups()
    result.update(steps=steps, preset=preset, cap=int(cap), seed=0)
    entries = re.findall(r"iteration (\d+), image (\d+), loss [^,]+, gaussians (\d+)", log)
    sequence = [(int(i), int(view)) for i, view, _ in entries]
    if not entries or sequence[0][0] != 1 or sequence[-1][0] != steps:
        raise ValueError("expected an uninterrupted fresh zsplat run")
    if any(int(n) > int(cap) for _, _, n in entries):
        raise ValueError("Gaussian count exceeds cap")
    limits = re.findall(r"append_limit (\w+)", log)
    result.update(active=int(entries[-1][2]), logged_views=len(sequence),
                  sequence=hashlib.sha256(str(sequence).encode()).hexdigest()[:16],
                  refines=len(limits), limited=sum(v != "none" for v in limits))
    with Image.open(run / "holdout.ppm") as image:
        if image.size != size:
            raise ValueError("preview and JPEG dimensions differ")
    # File timestamps bound the host transfer and PLY write only approximately.
    result["ply_after_ckpt_s"] = ((run / "model.ply").stat().st_mtime -
                                  (run / "training.ckpt").stat().st_mtime)
    if preset == "legacy":
        if cmd[6:] or int(cap) != 1000000:
            raise ValueError("expected unmodified legacy defaults")
        rate = float(re.search(r"Training throughput: ([\d.]+)", log)[1])
        held = min(view_id for _, view_id in views)
        if any(view == held for _, view in sequence) or f"held-out image {held}," not in log:
            raise ValueError("legacy holdout mismatch")
        result.update(mode="default", train=len(views) - 1, held=1, train_s=steps / rate)
        return {}
    if (preset != "mrnf" or int(cap) != 500000 or "--benchmark" not in cmd
            or cmd[cmd.index("--seed") + 1] != "0" or (run / "split.tsv").read_text() != split):
        raise ValueError("unexpected MRNF preset, cap, seed or split")
    flags = set(cmd) & {"--compact-sh", "--sparse-sh", "--compact-adam"}
    if flags and not {"--compact-sh", "--sparse-sh"} <= flags:
        raise ValueError("expected compact and sparse SH together")
    mode = "compressed" if "--compact-adam" in flags else "regular" if flags else "fp32"
    held = views[::8]
    train = {i for n, (_, i) in enumerate(views) if n % 8}
    rounds = rows(run / "refine.csv")
    expected = list(range(163, min(28500, steps + 1), 163))
    if ([int(r["step"]) for r in rounds] != expected or
            [r["limit"] for r in rounds] != limits):
        raise ValueError("missing or inconsistent MRNF refinement records")
    logged = sorted({1, steps, *range(100, steps + 1, 100), *expected})
    if [i for i, _ in sequence] != logged or any(v not in train for _, v in sequence):
        raise ValueError("missing progress or invalid training image ID")
    history = curve(run, {str(i) for _, i in held})
    evaluations = {steps, *range(1000, steps + 1, 1000)}
    evaluations.update(i for i in (27500, 28500) if i <= steps)
    if history.keys() != evaluations or history[steps]["active"] != result["active"]:
        raise ValueError("incomplete evaluation or final active count mismatch")
    for step in {steps, 7000} & evaluations:
        for _, key in held:
            with (run / str(step) / f"{key}.rgb").open("rb") as stream:
                if tuple(map(int, stream.readline().split())) != size:
                    raise ValueError("render and JPEG dimensions differ")
                if os.fstat(stream.fileno()).st_size - stream.tell() != 12 * size[0] * size[1]:
                    raise ValueError("unexpected number of bytes in FP32 render")
    result.update(mode=mode, train=len(train), held=len(held), train_s=history[steps]["seconds"],
                  eval_fps=history[steps]["fps"])
    return history


def check_lichtfeld(run, cmd, log, result, views, size):
    # LF writes training_config.json only for evaluations. The MRNF blur
    # message reports the actual decoded target shape once per resolution.
    def field(pattern):
        values = set(re.findall(pattern, log))
        if len(values) != 1:
            raise ValueError(f"missing or inconsistent LF log field {pattern}")
        return values.pop()

    aligned = "--eval" in cmd
    steps = int(field(r"Initializing trainer with (\d+) iterations"))
    train, held = field(r"(\d+) train(?: \+ (\d+) val)? cameras")
    train, held = int(train), int(held or 0)
    result.update(mode="lf" if aligned else "lf-default", steps=steps, train=train, held=held,
                  preset=field(r"Strategy: (\w+)"),
                  cap=int(field(r"MRNF: pre-allocating capacity for (\d+) Gaussians")),
                  seed=int(field(r"Training dataloader seed: (\d+)")),
                  resolution=field(r"MRNF blur-tolerant SSIM: (\d+x\d+) photos"),
                  active=int(field(r"Final splats: (\d+)")),
                  lf_elapsed_s=float(field(r"Training completed in (\d+(?:\.\d+)?)s")))
    if (steps != int(cmd[cmd.index("--iter") + 1]) or train + held != len(views)
            or steps != int(field(r"Saving final project at iteration (\d+)"))
            or result["preset"] != "mrnf" or result["active"] > result["cap"]):
        raise ValueError("inconsistent LF schedule, strategy or counts")
    if not aligned:
        w, h = size
        if max(size) > 3840:
            w, h = (max(1, side * 3840 // max(size)) for side in size)
        if (held or result["seed"] != 42 or result["cap"] != 5000000
                or result["resolution"] != f"{w}x{h}"):
            raise ValueError("unexpected LF default split, seed, cap or resolution")
        return {}
    config = json.loads((run / "training_config.json").read_text())
    data, opt = config["dataset"], config["optimization"]
    test = {name for name, _ in views[::8]}
    if (held != len(test) or set(json.loads((run / "per_image_metrics.json").read_text())) != test
            or result["resolution"] != result["source_resolution"] or data["resize_factor"] != 1
            or data["test_every"] != 8 or data["dataloader_seed"] != 0 or result["seed"] != 0
            or opt["strategy"] != "mrnf" or opt["iterations"] != steps
            or opt["max_cap"] != 500000 or result["cap"] != 500000):
        raise ValueError("LF dimensions, preset, seed, cap or split mismatch")
    history = {int(r["iteration"]): r for r in rows(run / "metrics.csv")}
    if steps not in history or int(history[steps]["num_gaussians"]) != result["active"]:
        raise ValueError("missing LF metrics or inconsistent final count")
    w, h = size
    for step in {steps, 7000} & history.keys():
        for name in test:
            with Image.open(run / f"eval_step_{step}" / Path(name).with_suffix(".png")) as grid:
                if grid.size != (2 * w + 4, h + min(128, max(20, h // 20))):
                    raise ValueError("LF render and JPEG dimensions differ")
    result["lf_eval_s_per_image"] = float(history[steps]["time_per_image"])
    return history


def summarize(run, result, log, evaluator, sequences):
    cmd = json.loads((run / "cmd.json").read_text())
    lf = cmd[1] == "--headless"
    images = (Path(cmd[cmd.index("-d") + 1]) / cmd[cmd.index("--images") + 1]
              if lf else Path(cmd[3]))
    views = cameras(images.parent)
    size, split = dataset(images)
    resolution = f"{size[0]}x{size[1]}"
    result.update(scene=images.parent.name, images=images.name, backend="lf" if lf else "z",
                  source_resolution=resolution, resolution=resolution, executable=cmd[0],
                  wall_s=float((run / "seconds").read_text()))
    if (run / "environment.json").exists():
        result["binary"] = json.loads((run / "environment.json").read_text())["sha256"][:16]
    if lf:
        history = check_lichtfeld(run, cmd, log, result, views, size)
    else:
        history = check_zsplat(run, cmd, log, result, split, views, size)
        key = images.parent, result["preset"], result["steps"]
        if sequences.setdefault(key, result["sequence"]) != result["sequence"]:
            raise ValueError("sampled view sequence differs between runs")
        result["steps_s"] = result["steps"] / result["train_s"]
    result["wall_steps_s"] = result["steps"] / result["wall_s"]
    result["samples_per_s"] = result["samples"] / result["wall_s"]
    scores, per_view = [], []
    if history:
        names = {str(i): name for name, i in views[::8]}
        for step in STEPS:
            if step > result["steps"]:
                continue
            if step not in history:
                raise ValueError(f"missing evaluation at {step}")
            if not (run / f"score-{step}/metrics/compare.json").exists():
                if not evaluator:
                    continue
                split_file = run / ("p9-split.tsv" if lf else "split.tsv")
                if lf:
                    split_file.write_text(split)
                score(run, result["backend"], step, split_file, images, evaluator)
            values, records = measured(run, step, set(names))
            identity = dict(run=result["run"], step=step,
                            score_source=SCORE_SOURCE[result["backend"]])
            scores.append(dict(**identity, **values))
            for row in records:
                per_view.append(dict(**identity, file=names[str(row["id"])], **row))
    return scores, per_view, history


def repeated(results):
    groups = defaultdict(list)
    key = ("scene", "images", "mode", "steps", "executable", "binary")
    for row in results:
        groups[tuple(row.get(k) for k in key)].append(row)
    for group, records in groups.items():
        if len(records) < 2:
            continue
        summary = dict(zip(key, group), repeats=len(records))
        if "train_s" in records[0]:
            summary["pooled_steps_s"] = (sum(r["steps"] for r in records) /
                                         sum(r["train_s"] for r in records))
        for name in ("train_s", "steps_s", "wall_s", "median_mib", "peak_mib", "eval_fps"):
            if name in records[0]:
                values = [r[name] for r in records]
                summary[name] = stats.mean(values)
                summary[name + "_sd"] = stats.stdev(values)
        yield summary


def report(output, runs, evaluator=None):
    results, scores, views, curves, failures = [], [], [], [], []
    sequences = {}
    for run in runs:
        result = dict(run=run.name)
        log = ""
        try:
            log = (run / "train.log").read_text(errors="replace")
            result.update(memory(run))
            if (run / "exit_code").exists() and int((run / "exit_code").read_text()):
                raise ValueError("training exited with an error")
            metrics, records, history = summarize(run, result, log, evaluator, sequences)
            scores.extend(metrics)
            views.extend(records)
            for step, record in history.items():
                curves.append(dict(record, run=run.name, step=step))
            results.append(result)
        except (OSError, ValueError, IndexError, KeyError, TypeError, AttributeError,
                ZeroDivisionError, struct.error, subprocess.CalledProcessError) as exc:
            progress = re.findall(r"iteration (\d+), image| (\d+)/\d+ \|", log)
            failure = next((line for line in reversed(log.splitlines())
                            if re.search(r"out of memory|alloc.*fail|\boom\b", line, re.I)), "")
            request = re.search(r"(\d+) (?:bytes|B)\b", failure)
            failed_step = re.search(r"(?:step|iteration) (\d+)", failure, re.I)
            failures.append(dict(**result, error=str(exc), allocation_error=failure,
                                 request_bytes=request[1] if request else "",
                                 failed_step=failed_step[1] if failed_step else "",
                                 last_logged_step="".join(progress[-1]) if progress else ""))
            print(run, exc, flush=True)
    for name, data in (("results", results), ("scores", scores), ("views", views), ("curves", curves),
                       ("repeats", list(repeated(results))), ("incomplete", failures)):
        write(output / f"{name}.csv", data)
    print(f"{len(results)}/{len(runs)} runs validated, {len(scores)} offline evaluations")
    return bool(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path.home() / "data/3dgs/360_v2")
    parser.add_argument("--lf", type=Path,
                        default=Path.home() / "git/LichtFeld-Studio/build/LichtFeld-Studio")
    parser.add_argument("--train", type=Path, default=Path("build-cuda-rel/zsplat_train"))
    parser.add_argument("--baseline", type=Path, help="Run A before --train B in each zsplat case")
    parser.add_argument("--abba", action="store_true", help="Run A B B A instead of A B")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["full"])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["regular"])
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--score", action="store_true", help="Run missing offline evaluations")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan-only", action="store_true")
    group.add_argument("--report-only", type=Path, nargs="+", metavar="RUN")
    args = parser.parse_args()
    if not 1 <= args.steps <= 30000 or (args.abba and not args.baseline):
        parser.error("--steps must be in [1, 30000] and --abba requires --baseline")
    args.data, args.output = args.data.resolve(), args.output.resolve()
    runs = args.report_only
    if not runs:
        plan = list(trials(args))
        runs = [run for run, _ in plan]
        if args.plan_only:
            for _, cmd in plan:
                print(shlex.join(cmd))
            return
        if any(run.exists() for run in runs):
            parser.error("run directory exists, use --report-only or a fresh output")
    if len({p.name for p in runs}) != len(runs):
        parser.error("run directory names must be unique")
    if (args.output / "cmd.json").exists():
        parser.error("output must be separate from individual run directories")
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        for run, cmd in plan:
            print(shlex.join(cmd), flush=True)
            run_trial(run, cmd)
    raise SystemExit(report(args.output, runs, args.lf if args.score else None))


if __name__ == "__main__":
    main()
