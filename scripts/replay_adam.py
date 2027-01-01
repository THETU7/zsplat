"""Compare training binaries from one full-degree sparse SH MRNF checkpoint.

Run the binaries in the given order, then in reverse (A B B A for two).
--profile-steps separately profiles each executable once with Nsight Systems.
--steps 0 skips the timed runs. Every process restores the same checkpoint.
"""
import argparse
import hashlib
import json
import math
import re
import sqlite3
import statistics
import struct
import subprocess
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from benchmark_2g import executable_digest
from benchmark_p9 import memory, repeated, run_trial
from report_2g import write


def summarize(run, steps):
    if int((run / "exit_code").read_text()):
        raise RuntimeError(f"training failed, see {run / 'train.log'}")
    log = (run / "train.log").read_text()
    entries = re.findall(r"iteration (\d+), image (\d+), loss [^,]+, gaussians (\d+)", log)
    sequence = [(int(i), int(view)) for i, view, _ in entries]
    if not sequence or sequence[-1][0] - sequence[0][0] + 1 != steps:
        raise ValueError(f"incomplete replay in {run}")
    config = re.search(r"preset mrnf, density mrnf, .*?cap (\d+),", log)
    if not config:
        raise ValueError(f"expected an MRNF checkpoint in {run}")
    limits = re.findall(r"append_limit (\w+)", log)
    timings = re.findall(r"refine_ms ([\deE+.-]+)", log)
    if len(timings) != len(limits):
        raise ValueError(f"missing refinement timings in {run}")
    rate = float(re.search(r"Training throughput: ([\d.]+)", log)[1])
    return dict(run=run.name, cap=int(config[1]), first=sequence[0][0], last=sequence[-1][0],
                sequence=hashlib.sha256(str(sequence).encode()).hexdigest()[:16],
                logged_views=len(sequence), active=int(entries[-1][2]),
                refines=len(limits), limited=sum(v != "none" for v in limits),
                refine_ms=round(sum(map(float, timings)), 4),
                train_s=round(steps / rate, 6), steps_s=rate,
                wall_s=round(float((run / "seconds").read_text()), 6),
                **memory(run))


def kernels(path, steps):
    # A resumed CLI run only evaluates after the final training step.
    # The flush specialization has ages but no shared SH coefficient tile.
    groups = defaultdict(list)
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT value, registersPerThread, staticSharedMemory, (end-start)/1e3
            FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName=id
            WHERE value IN ('color_kernel', 'fused_sh', 'update_bf16', 'update')
            ORDER BY start
        """)
        colors = 0
        for name, registers, shared, elapsed in rows:
            if name == "color_kernel":
                if shared <= 64 * 4:
                    name = "flush"
                else:
                    colors += 1
                    if colors > steps:
                        name = "holdout"
            groups[name, registers].append(elapsed)
    if colors != steps + 1 or sum(len(v) for (k, _), v in groups.items()
                                  if k == "fused_sh") != steps:
        raise ValueError(f"expected degree-three fused training and one holdout in {path}")
    for (name, registers), values in groups.items():
        yield dict(kernel=name, registers=registers, launches=len(values),
                   mean_us=round(statistics.mean(values), 3),
                   median_us=round(statistics.median(values), 3),
                   total_ms=round(sum(values) / 1000, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="COLMAP scene's image directory")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("binaries", nargs="+", type=Path)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--profile-steps", type=int, default=0)
    args = parser.parse_args()
    if min(args.steps, args.profile_steps) < 0 or not (args.steps or args.profile_steps):
        parser.error("provide a positive step count for timing or profiling")
    with args.checkpoint.open("rb") as stream:
        prefix = stream.read(12)
        if prefix.startswith((b"ZSTRAI20", b"ZSTRAI21")):
            if len(prefix) != 12:
                parser.error("truncated loss weight in training checkpoint")
            if prefix.startswith(b"ZSTRAI21"):
                weight, = struct.unpack("=f", prefix[8:])
                if not math.isfinite(weight) or weight <= 0:
                    parser.error("invalid log_radius weight in training checkpoint")
            header = stream.read(9)
        else:
            header = prefix[:9]
    if header not in (b"ZSTRAI15\x01", b"ZSTRAI16\x01"):
        parser.error("expected a sparse SH checkpoint with BF16 or packed moments")
    args.output.mkdir(parents=True)
    common = dict(scene=args.images.parent.name, images=args.images.name,
                  mode="compressed" if header.startswith(b"ZSTRAI16") else "regular",
                  checkpoint=executable_digest(args.checkpoint)[:16])
    variants = [(exe, executable_digest(exe)[:16]) for exe in args.binaries]

    def command(exe, run, steps):
        return list(map(str, [exe.resolve(), "colmap", args.images.parent, args.images,
                              run, steps, args.checkpoint]))

    results = []
    if args.steps:
        for index, (exe, digest) in enumerate(variants + variants[::-1], 1):
            run = args.output / f"run-{index}"
            run_trial(run, command(exe, run, args.steps))
            row = dict(**common, executable=exe.name, binary=digest, steps=args.steps,
                       **summarize(run, args.steps))
            if results and row["sequence"] != results[0]["sequence"]:
                raise ValueError(f"logged view sequence changed in {run}")
            results.append(row)
            write(args.output / "replay.csv", results)
            print(run, exe, row["steps_s"], flush=True)
        write(args.output / "repeats.csv", list(repeated(results)))
    profiles = []
    if args.profile_steps:
        for index, (exe, digest) in enumerate(variants, 1):
            run = args.output / f"profile-{index}"
            run.mkdir()
            cmd = ["nsys", "profile", "-s", "none", "--cpuctxsw=none",
                   "-t", "cuda", "--export=sqlite", "-o", str(run / "trace"),
                   *command(exe, run, args.profile_steps)]
            (run / "cmd.json").write_text(json.dumps(cmd))
            with (run / "train.log").open("w") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            profiles.extend(dict(**common, binary=digest, **row)
                            for row in kernels(run / "trace.sqlite", args.profile_steps))
            write(args.output / "kernels.csv", profiles)


if __name__ == "__main__":
    main()
