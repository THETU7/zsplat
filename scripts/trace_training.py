"""Plan matched resolution replays and aggregate zsplat_training_probe traces.

Trace runs synchronize every phase. --nsys runs a second process with the
same plan and only NVTX markers. Neither run is a throughput measurement.
"""
import argparse
import csv
import sqlite3
import subprocess
from collections import defaultdict
from pathlib import Path

from report_2g import write


def plan(pattern, steps, rounds, fixed, trim, eval_every):
    action = "fixed" if fixed else "train"
    scales = {"small": "4", "half": "2", "full": "1",
              "mix": "4212", "group": "4212"}[pattern]
    # Sort the (sample, scale) tuples, never the scales alone. Keep the
    # second group of half-size views after the full-resolution group.
    order = list(range(steps))
    if pattern == "group":
        order.sort(key=lambda i: i % 4)
    for r in range(rounds):
        offset = 0 if fixed else r * (steps + 16)
        for i, sample in enumerate(order, 1):
            yield action, offset + sample, scales[sample % len(scales)]
            if eval_every and i % eval_every == 0:
                yield "eval", i // eval_every - 1, "1"
        for i in range(16):
            if i == 8 and trim != "none":
                yield "driver_trim", 0, 0
                if trim == "both":
                    yield "tensor_trim", 0, 0
            yield action, offset + steps + i, "4"


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def profile(run):
    # Attribute kernels by their launching thread and correlation ID.
    # Summed GPU durations can overlap and don't measure wall time.
    with sqlite3.connect((run / "trace.sqlite").resolve().as_uri() + "?mode=ro",
                         uri=True) as db:
        db.execute("""CREATE TEMP TABLE calls AS
                      SELECT globalTid, start, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME""")
        db.execute("CREATE INDEX calls_idx ON calls(globalTid,start)")
        db.execute("""CREATE TEMP TABLE launches AS
                      SELECT r.text AS phase, c.correlationId AS id
                      FROM NVTX_EVENTS r JOIN calls c
                      ON r.globalTid = c.globalTid AND c.start >= r.start AND c.start < r.end
                      WHERE r.text IS NOT NULL AND r.end IS NOT NULL""")
        db.execute("CREATE UNIQUE INDEX launch_idx ON launches(id)")
        # Track net device bytes on the GPU timeline, including allocations
        # outside marked ranges. Sample at each allocation and kernel start.
        # Do not assign a delayed GPU event to the host range open at that time.
        events = """
            SELECT m.start, phase, m.memoryOperationType, m.bytes
            FROM CUDA_GPU_MEMORY_USAGE_EVENTS m LEFT JOIN launches ON m.correlationId=id
            WHERE m.memKind=2
            UNION ALL
            SELECT k.start, phase, 2, k.end-k.start
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN launches ON k.correlationId=id
            ORDER BY 1, 3
        """
        live = 0
        totals = defaultdict(lambda: dict(kernels=0, gpu_ns=0, allocation_events=0,
                                          allocated_bytes=0, net_peak_bytes=0))
        for _, phase, operation, value in db.execute(events):
            if operation == 0:
                live += value
            elif operation == 1:
                live -= value
                continue
            if not phase:
                continue
            row = totals[phase]
            row["net_peak_bytes"] = max(row["net_peak_bytes"], live)
            if operation == 0:
                row["allocation_events"] += 1
                row["allocated_bytes"] += value
            else:
                row["kernels"] += 1
                row["gpu_ns"] += value
        for name, row in sorted(totals.items()):
            row["gpu_ms"] = round(row.pop("gpu_ns") / 1.e6, 4)
            yield dict(run=run.name, phase=name, **row)


def summarize(run, steps, rounds):
    trace = read(run / "phases.csv")
    views = read(run / "steps.csv")
    ends = {int(row["step"]): row for row in trace if row["phase"] == "end"}
    active = [r for r in views if r["action"] != "eval"]
    if len(active) != rounds * (steps + 16) or not ends:
        raise ValueError(f"incomplete trace in {run}")
    for i in range(rounds):
        batch = active[i * (steps+16):(i+1) * (steps+16)]
        numbers = [int(r["step"]) for r in batch]
        phases = [r for r in trace if numbers[0] <= int(r["step"]) <= numbers[-1]]
        peak = max((r for r in phases if int(r["step"]) < numbers[steps]),
                   key=lambda r: int(r["used_high"]))
        result = dict(run=run.name, cycle=i+1, peak_phase=peak["phase"],
                      peak_step=peak["step"], used_high=peak["used_high"],
                      reserved_high=max(int(r["reserved_high"]) for r in phases
                                        if int(r["step"]) < numbers[steps]),
                      refines=sum(int(r["refine"]) for r in batch))
        for col, index in (("return", -9), ("restart", -1)):
            for key in ("live", "capacity", "cached", "used", "reserved"):
                result[f"{col}_{key}"] = ends[numbers[index]][key]
        for name in ("driver_trim", "tensor_trim"):
            result[name] = next((r["reserved"] for r in phases if r["phase"] == name), "")
        yield result
    groups = defaultdict(list)
    for row in trace:
        if int(row["step"]):
            groups[row["phase"]].append(row)
    records = []
    for name, rows in sorted(groups.items()):
        record = dict(run=run.name, phase=name, count=len(rows))
        for key in ("live_high", "capacity_high", "cached", "used_high",
                    "reserved_high", "visible", "scratch_floats"):
            record[key] = max(int(r[key]) for r in rows)
        for key in ("hits", "misses", "evictions"):
            record[key] = sum(int(r[key]) for r in rows)
        records.append(record)
    write(run / "summary.csv", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--patterns", choices=["small", "half", "full", "mix", "group"],
                        nargs="+", default=["small", "half", "full", "mix", "group"])
    parser.add_argument("--trim", nargs="+", choices=["none", "driver", "both"],
                        default=["both"])
    parser.add_argument("--steps", type=int, default=32, help="plus 16 small steps per round")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--nsys", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.rounds, args.repeats) <= 0 or args.eval_every < 0:
        parser.error("steps, rounds and repeats must be positive and eval-every nonnegative")
    args.output.mkdir(parents=True)
    cycles, gpu, phases = [], [], []
    for n in range(args.repeats):
        for trim in args.trim:
            for name in args.patterns:
                run = args.output / f"{name}-{trim}-{n}"
                run.mkdir()
                jobs = plan(name, args.steps, args.rounds, args.fixed, trim, args.eval_every)
                (run / "plan.txt").write_text("".join(f"{op} {sample} {scale}\n"
                                                      for op, sample, scale in jobs))
                cmd = [args.probe.resolve(), args.scene, args.checkpoint, run]
                print(run, flush=True)
                with (run / "log").open("w") as f:
                    subprocess.run([*cmd, "trace"], check=True, stdout=f, stderr=subprocess.STDOUT)
                cycles.extend(summarize(run, args.steps, args.rounds))
                phases.extend(read(run / "summary.csv"))
                write(args.output / "cycles.csv", cycles)
                write(args.output / "phases.csv", phases)
                if args.nsys:
                    # Preserve the synchronized run's per-view records too.
                    with (run / "nsys.log").open("w") as f:
                        subprocess.run(["nsys", "profile", "-s", "none", "--cpuctxsw=none",
                                        "-t", "cuda,nvtx", "--cuda-memory-usage=true",
                                        "--export=sqlite", "-o", run / "trace", *cmd, "nvtx"],
                                       check=True, stdout=f, stderr=subprocess.STDOUT)
                    gpu.extend(profile(run))
                    write(args.output / "nsys.csv", gpu)


if __name__ == "__main__":
    main()
