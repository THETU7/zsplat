"""Offline replay of single-stream ztensor bucket requests. No allocator changes.

Only 'observed' is measured. Estimates cover block traffic and storage. CUDA
reservation, process memory, synchronization cost and speed are outside scope. Exclude
slabs and checkpoint loading. Count explicit tensor trims, but report idle
bytes at the ends of image steps only, before any following manual trim.

model follows SizeBucketedPool at e321e1f. fine4 rounds requests above 16 MiB
to 4 MiB. strict64 enforces a hard 64 MiB ceiling even for a single block.
down4 switches to that ceiling after four consecutive lower-resolution images
and restores the original policy on the next increase.
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

MIB = 1 << 20


class Cache:
    def __init__(self):
        self.count = Counter()
        self.misses = Counter()
        self.last_hit = Counter()
        self.hits = self.evictions = self.idle = 0

    def allocate(self, size):
        if self.count[size]:
            self.count[size] -= 1
            self.idle -= size
            self.hits += 1
            self.last_hit[size] = self.hits
        else:
            self.misses[size] += 1

    def release(self, size, budget, strict):
        cap = 1 + sum(size <= n * MIB for n in (16, 64, 256))
        if ((size > budget // 2 and not self.last_hit[size] and self.misses[size] < 2)
                or self.count[size] >= cap):
            self.evictions += 1
            return
        self.count[size] += 1
        self.idle += size
        self.trim(budget, strict)

    def trim(self, budget, strict=True):
        while self.idle > budget and (strict or sum(self.count.values()) > 1):
            victim = min((s for s, n in self.count.items() if n),
                         key=lambda s: (self.last_hit[s], -s))
            self.count[victim] -= 1
            self.evictions += 1
            self.idle -= victim

    def counters(self):
        return self.hits, sum(self.misses.values()), self.evictions


def replay(policy, budget, events, phases, images):
    pool = Cache()
    waste = capacity = requested = peak = active_peak = 0
    tier = lower = transitions = 0
    ends = []
    measured = policy == "observed"
    strict = policy == "strict64"
    for step, last in sorted(phases.items()):
        if step in images and policy == "down4":
            area = images[step]
            if area > tier:
                tier, strict = area, False
            lower = lower + 1 if area < tier else 0
            if lower == 4:
                tier, strict, lower = area, True, 0
                transitions += 1
        limit = min(budget, 64 * MIB) if strict else budget
        if strict:
            pool.trim(limit)
        for op, request, bucket, actual, cached in events[step]:
            if op in ("alloc", "free"):
                size = bucket
                if policy == "fine4" and request > 16 * MIB:
                    quantum = 4 * MIB
                    size = ((request + quantum - 1) // quantum) * quantum
                if op == "alloc":
                    if not measured:
                        pool.allocate(size)
                    requested += request
                    capacity += size
                else:
                    if not measured:
                        pool.release(size, limit, strict)
                    requested -= request
                    capacity -= size
            if step:
                peak = max(peak, actual + cached if measured else capacity + pool.idle)
                waste = max(waste, capacity - requested)
                active_peak = max(active_peak, capacity)
        if not step or last["trim"]:
            pool.trim(0)
        if not step:
            initial = pool.counters()
        if step in images:
            ends.append(last["cached"] if measured else pool.idle)
    if measured:
        hits, misses, evictions = (sum(p[k] for i, p in phases.items() if i)
                                   for k in ("hits", "misses", "evictions"))
    else:
        hits, misses, evictions = (a - b for a, b in zip(pool.counters(), initial))
    return dict(policy=policy, base_budget_mib=round(budget / MIB, 3), downshifts=transitions,
                hits=hits, misses=misses, evictions=evictions,
                active_peak_mib=round(active_peak / MIB, 3), waste_peak_mib=round(waste / MIB, 3),
                total_peak_mib=round(peak / MIB, 3), mean_idle_mib=round(sum(ends) / len(ends) / MIB, 3),
                last_idle_mib=round(ends[-1] / MIB, 3))


def analyze(run, budget_mib=None):
    total = run / "total_bytes"
    budget = 170 * MIB
    if total.exists():
        budget = min(256 * MIB, max(64 * MIB, int(total.read_text()) // 96))
    if budget_mib is not None:
        budget = int(budget_mib * MIB)
    with (run / "steps.csv").open() as stream:
        images = {int(r["step"]): int(r["width"]) * int(r["height"])
                  for r in csv.DictReader(stream)}
    phases = defaultdict(Counter)
    with (run / "phases.csv").open() as stream:
        for r in csv.DictReader(stream):
            p = phases[int(r["step"])]
            p["cached"] = int(r["cached"])
            p["trim"] |= r["phase"] == "tensor_trim"
            for k in ("hits", "misses", "evictions"):
                p[k] += int(r[k])
    events = defaultdict(list)
    with (run / "events.csv").open() as stream:
        for r in csv.DictReader(stream):
            if int(r["bucket"]):
                events[int(r["step"])].append((r["op"], int(r["bytes"]), int(r["bucket"]),
                                               int(r["capacity"]), int(r["cached"])))
    if not images or 0 not in phases or (events.keys() | images.keys()) - phases.keys():
        raise ValueError(f"incomplete trace in {run}")
    for policy in ("observed", "model", "fine4", "strict64", "down4"):
        yield dict(run=run.name, **replay(policy, budget, events, phases, images))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--budget-mib", type=float, help="override total_bytes/96 (fallback 170 MiB)")
    args = parser.parse_args()
    if args.budget_mib is not None and args.budget_mib <= 0:
        parser.error("budget must be positive")
    writer = None
    for directory in args.runs:
        for row in analyze(directory, args.budget_mib):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
