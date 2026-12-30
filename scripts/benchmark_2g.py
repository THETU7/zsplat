"""Run paired densification trials serially. Each trial owns its output directory."""
import argparse
import csv
import hashlib
import itertools
import json
import shutil
import subprocess
import time
from functools import lru_cache
from pathlib import Path

from score_2g import score, split_views
from report_2g import report

STEPS = (7000, 30000)
PRESETS = ("vanilla", "mrnf", "mcmc", "igs+")


def matrix(scenes, caps, seeds, references):
    for cap, seed, preset, scene in itertools.product(caps, seeds, PRESETS, scenes):
        yield "z", scene, preset, cap, seed
        if references and preset != "vanilla":
            yield "lf", scene, preset, cap, seed
    if references:
        # Upstream safe_state fixes seed 0. There is no native growth cap.
        for scene in scenes:
            yield "graph", scene, "vanilla", 0, 0


def select_trials(trials, manifest, dataset):
    with manifest.open() as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        allowed = {(r["backend"], r["scene"], r["preset"], int(r["cap"]), int(r["seed"]))
                   for r in rows if r["dataset"] == dataset}
    return [trial for trial in trials if trial in allowed]


@lru_cache(None)
def fp32_flags(exe):
    # P8 and the original P9 binary default to FP32 and lack the opt-out.
    if Path(exe).is_file():
        usage = subprocess.run([exe, "--help"], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True).stdout
        if "usage: zsplat_train" in usage and "--no-compact-sh" not in usage:
            return []
    return ["--no-compact-sh"]


def commands(args, trial, run):
    backend, scene, preset, cap, seed = trial
    source = args.data / scene
    if backend == "z":
        return [[args.train, "colmap", source, source / args.images, run, 30000,
                 "--benchmark", "--preset", preset, "--seed", seed] +
                (fp32_flags(args.train) if preset == "mrnf" else []) +
                (["--max-gaussians", cap] if cap else [])]
    if backend == "lf":
        return [[args.lf, "--headless", "-d", source, "-o", run, "--images", args.images,
                 "-r", 1, "--seed", seed, "--strategy", preset, "--eval", "--test-every", 8,
                 "--iter", 30000] + (["--max-cap", cap] if cap else [])]
    return [[args.python, args.graph / "train.py", "-s", run / "scene", "-i", args.images,
             "-r", 1, "-m", run, "--disable_viewer", "--eval", "--iterations", 30000],
            *[[args.python, args.graph / "render.py", "-m", run, "--iteration", step,
               "--skip_train"] for step in STEPS]]


def executable_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance(args):
    def revision(directory):
        return subprocess.check_output(["git", "-C", directory, "rev-parse", "HEAD"],
                                       text=True).strip()

    root = Path(__file__).resolve().parents[1]
    return dict(zsplat=revision(root), ztensor=revision(root / "third_party/ztensor"),
                train_sha256=executable_digest(args.train), lf_sha256=executable_digest(args.lf),
                graph=revision(args.graph) if args.graph else None,
                gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version",
                                             "--format=csv,noheader"], text=True).strip())


def measured(command, run):
    with (run / "gpu.csv").open("w") as gpu, (run / "train.log").open("w") as log:
        monitor = subprocess.Popen(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                    "--format=csv,noheader,nounits", "-lms", "100"], stdout=gpu)
        try:
            start = time.monotonic()
            with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as process:
                (run / "pid").write_text(str(process.pid))
                status = process.wait()
            (run / "seconds").write_text(str(time.monotonic() - start))
            if status:
                raise subprocess.CalledProcessError(status, command)
        finally:
            monitor.terminate()
            monitor.wait()


def execute(args, trial, run, cmds):
    backend, scene, preset, cap, seed = trial
    images = args.data / scene / args.images
    if backend == "graph":
        # Graphdeco creates points3D.ply alongside the sparse reconstruction.
        sparse = run / "scene/sparse/0"
        sparse.mkdir(parents=True)
        for name in ("cameras.bin", "images.bin", "points3D.bin"):
            shutil.copyfile(images.parent / "sparse/0" / name, sparse / name)
        (run / "scene" / args.images).symlink_to(images, target_is_directory=True)
    measured(cmds[0], run)
    (run / "trained").touch()


def evaluate(args, trial, run, cmds):
    backend, scene, *_ = trial
    images = args.data / scene / args.images
    split = args.output / f"{scene}.tsv"
    if backend == "z":
        current = run / "split.tsv"
        split_views(current)
        if not split.exists():
            shutil.copyfile(current, split)
        if split.read_bytes() != current.read_bytes():
            raise ValueError("scene split changed between trials")
    for cmd in cmds[1:]:
        with (run / "render.log").open("a") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    for step in STEPS:
        score(run, backend, step, split, images, args.lf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--images", default="images_8")
    parser.add_argument("--scenes", nargs="+", default=["room", "bicycle"])
    parser.add_argument("--caps", type=int, nargs="+", default=[500000, 1000000, 3000000, 0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--lf", type=Path, required=True)
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--python", default="python3")
    parser.add_argument("--manifest", type=Path, help="Restrict trials to rows in a TSV file")
    parser.add_argument("--dataset", help="Manifest dataset ID (defaults to data directory name)")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--retry-evaluation", action="store_true",
                        help="Retry failed postprocessing only, without launching training")
    args = parser.parse_args()
    args.data = args.data.resolve()
    args.output = args.output.resolve()
    if any(Path(x).name != x or x in ("", "..") for x in [args.images, *args.scenes]):
        parser.error("supply scene and image directory names")
    if any(n < 0 or n > 2147483647 for n in args.seeds + args.caps):
        parser.error("invalid cap or seed")
    args.output.mkdir(parents=True, exist_ok=True)
    trials = list(matrix(args.scenes, args.caps, args.seeds, True))
    if not args.graph:
        trials = [t for t in trials if t[0] != "graph"]
    if args.manifest:
        trials = select_trials(trials, args.manifest, args.dataset or args.data.name)
        if not trials:
            parser.error("no matching trials in manifest")
    plan = {}
    for trial in trials:
        name = "-".join(map(str, trial))
        cmds = commands(args, trial, args.output / name)
        plan[name] = dict(trial=trial, commands=[list(map(str, cmd)) for cmd in cmds])
    path = args.output / "plan.json"
    payload = json.dumps(plan, indent=2)
    if path.exists() and path.read_text() != payload:
        parser.error("use a fresh directory for a changed plan")
    path.write_text(payload)
    if args.plan_only:
        return
    metadata = args.output / "environment.json"
    current = provenance(args)
    if metadata.exists() and json.loads(metadata.read_text()) != current:
        parser.error("environment changed, use a fresh output directory")
    metadata.write_text(json.dumps(current, indent=2))
    failed = False
    for name, item in plan.items():
        run = args.output / name
        status = run / "status"
        if status.exists() and status.read_text().strip() == "complete":
            continue
        if args.retry_evaluation:
            if not status.exists() or not status.read_text().startswith("failed:"):
                continue
            if not (run / "trained").exists():
                continue
            with (run / "failures.log").open("a") as log:
                print(status.read_text(), file=log)
        elif run.exists():
            print("Preserving incomplete run", name, flush=True)
            failed = True
            continue
        else:
            run.mkdir()
        print("Starting", name, flush=True)
        status.write_text("running")
        try:
            if not args.retry_evaluation:
                execute(args, item["trial"], run, item["commands"])
            evaluate(args, item["trial"], run, item["commands"])
            status.write_text("complete")
        except Exception as exc:
            failed = True
            status.write_text(f"failed: {exc}")
            print(name, exc, flush=True)
    incomplete = report(args.output)
    raise SystemExit(int(failed or incomplete))


if __name__ == "__main__":
    main()
