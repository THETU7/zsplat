"""Short MRNF comparison using the same training commands as benchmark_2g."""
import argparse
import csv
import json
import re
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

from benchmark_2g import commands
from score_2g import split_views


def measure(cmd, run):
    run.mkdir(parents=True)
    (run / "cmd.json").write_text(json.dumps(cmd))
    with ((run / "gpu.csv").open("w") as gpu,
          (run / "train.log").open("wb") as log,
          (run / "events.csv").open("w") as events):
        monitor = subprocess.Popen([
            "nvidia-smi", "--query-compute-apps=timestamp,pid,used_memory",
            "--format=csv,noheader,nounits", "-lms", "100"], stdout=gpu)
        try:
            start = time.monotonic()
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
                (run / "pid").write_text(str(p.pid))
                pending = b""
                while data := p.stdout.read1(65536):
                    log.write(data)
                    pending += data
                    consumed = 0
                    for match in re.finditer(rb"iteration (\d+), image| (\d+)/3000 \|", pending):
                        print(time.time(), int(match[1] or match[2]), sep=",", file=events)
                        consumed = match.end()
                    pending = pending[consumed:][-32:]
                if p.wait():
                    raise subprocess.CalledProcessError(p.returncode, cmd)
            (run / "seconds").write_text(str(time.monotonic() - start))
        finally:
            monitor.terminate()
            monitor.wait()


def summarize(run):
    backend, scene, _, repeat = run.name.split("-")
    lf = backend == "lf"
    wall = float((run / "seconds").read_text())
    pid = (run / "pid").read_text()
    samples = []
    with (run / "gpu.csv").open() as stream:
        for row in csv.reader(stream, skipinitialspace=True):
            if len(row) in (2, 3) and row[-2] == pid and row[-1].isdigit():
                stamp = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").timestamp() if len(row) == 3 else None
                samples.append((stamp, int(row[-1])))
    split = run.parent / f"z-{scene}-3000-1" / "split.tsv"
    expected = {row["name"] for row in split_views(split)}
    if lf:
        views = json.loads((run / "per_image_metrics.json").read_text())
        if set(views) != expected:
            raise ValueError(f"holdout mismatch in {run}")
        with (run / "metrics.csv").open() as stream:
            active = next(r["num_gaussians"] for r in csv.DictReader(stream) if r["iteration"] == "3000")
    else:
        if split.read_bytes() != (run / "split.tsv").read_bytes():
            raise ValueError(f"split changed in {run}")
        with (run / "curve.csv").open() as stream:
            active = next(r["active"] for r in csv.DictReader(stream) if r["step"] == "3000")
    if not samples:
        raise ValueError(f"no GPU samples for PID {pid} in {run}")
    mem = [m for _, m in samples]
    result = dict(scene=scene, backend=backend, repeat=repeat, active=active,
                  wall_s=round(wall, 4), steps_s=round(3000 / wall, 2),
                  samples=len(mem), median_mib=statistics.median(mem), peak_mib=max(mem),
                  late_steps_s=None, late_median_mib=None, late_peak_mib=None)
    if (run / "events.csv").exists():
        # LichtFeld sets the progress bar postfix AFTER printing the previous one.
        with (run / "events.csv").open() as stream:
            times = {int(i) + (100 if lf else 0): float(t)
                     for t, i in csv.reader(stream) if i.isdigit()}
        start, end = times[2100], times[2900]
        late = [m for t, m in samples if start <= t < end]
        result.update(late_steps_s=round(800 / (end - start), 2),
                      late_median_mib=statistics.median(late), late_peak_mib=max(late))
    return result


def trial(args, backend, scene, repeat):
    run = args.output.resolve() / f"{backend}-{scene}-3000-{repeat}"
    if not args.report_only:
        args.images = "images_4" if scene == "garden" else "images_8"
        command = commands(args, (backend, scene, "mrnf", 500000, 0), run)[0]
        command[command.index(30000)] = 3000
        print(run, flush=True)
        measure(list(map(str, command)), run)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=Path, default=Path("build-cuda-rel/zsplat_train"))
    parser.add_argument("--lf", type=Path, required=True)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    runs = [trial(args, backend, scene, repeat)
            for repeat in range(1, 4)
            for scene in ("garden", "room")
            for backend in ("lf", "z")]
    results = [summarize(run) for run in runs]
    with (args.output / "results.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
