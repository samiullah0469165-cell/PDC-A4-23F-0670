"""Timing harness for Part A: serial vs parallel Monte Carlo pi.

For every problem size n it runs the serial baseline (T_S) RUNS times. For
every (n, p) pair it runs the parallel version (T_P) RUNS times. Each run is
written to results/raw_timings.csv with columns
    workload, n, p, run, time_sec
where workload is "serial" (always p = 1) or "parallel". Metrics later use
the median of the RUNS repetitions, which is also printed here.

Timing notes:
  * time.perf_counter() (monotonic, high resolution) wraps only the pi
    computation.
  * One warm pool of p workers is created per p, outside the timed region,
    and reused for every n and run. T_P therefore includes task dispatch,
    pickling, the parallel compute and collecting results, but not the
    one-off process start-up (about 50-400 ms here).
  * Each pool, and the serial baseline in each round, gets one untimed
    warm-up call first, so imports, page faults and cold caches don't land
    in a timed run.
  * Runs are interleaved round-robin: round r runs every configuration
    once (serial for all n, then each p for all n) before round r+1 starts.
    On a laptop with background load, a burst of other activity then
    affects different configurations in different rounds instead of all 5
    repetitions of one configuration, and the median filters it out.
"""

import csv
import math
import statistics
import time
from pathlib import Path

from montecarlo import DEFAULT_SEED, make_pool, parallel_pi, serial_pi

WORKLOAD_SERIAL = "serial"
WORKLOAD_PARALLEL = "parallel"
NS = [10**6, 10**7, 10**8]
PS = [1, 2, 4, 8]
RUNS = 5
# About 0.2 s of work: long enough for the CPU to reach full clock speed
# before a timed run. A tiny warm-up left the first large run ~2.5x slow.
WARMUP_N = 2 * 10**7

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = REPO_ROOT / "results" / "raw_timings.csv"
FIELDS = ["workload", "n", "p", "run", "time_sec"]


def _time_call(fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - t0


def _report(workload, n, p, times, pi):
    print(f"  {workload:<8s} n={n:<10,d} p={p}  median={statistics.median(times):8.4f} s"
          f"  (min {min(times):.4f}, max {max(times):.4f})  pi={pi:.6f}"
          f"  |err|={abs(pi - math.pi):.1e}", flush=True)


def run_timings(out_csv=RAW_CSV, ns=NS, ps=PS, runs=RUNS, seed=DEFAULT_SEED):
    """Run every timing experiment and write out_csv. Returns the rows."""
    rows = []
    times = {}  # (workload, n, p) -> list of run times
    last_pi = {}

    for run in range(1, runs + 1):
        print(f"Round {run}/{runs} ...", flush=True)
        # Untimed warm-up at the start of every round: the first serial run
        # otherwise follows the previous round's pool shutdown, starting
        # with cold caches.
        serial_pi(WARMUP_N, seed)
        for n in ns:
            pi, dt = _time_call(serial_pi, n, seed)
            rows.append([WORKLOAD_SERIAL, n, 1, run, dt])
            times.setdefault((WORKLOAD_SERIAL, n, 1), []).append(dt)
            last_pi[(WORKLOAD_SERIAL, n, 1)] = pi
        for p in ps:
            with make_pool(p) as pool:
                parallel_pi(WARMUP_N, p, seed, pool=pool)
                for n in ns:
                    pi, dt = _time_call(parallel_pi, n, p, seed, pool=pool)
                    rows.append([WORKLOAD_PARALLEL, n, p, run, dt])
                    times.setdefault((WORKLOAD_PARALLEL, n, p), []).append(dt)
                    last_pi[(WORKLOAD_PARALLEL, n, p)] = pi

    print(f"\nPer-configuration summary ({runs} runs each):")
    for key, ts in times.items():
        _report(*key, ts, last_pi[key])

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for workload, n, p, run, dt in rows:
            writer.writerow([workload, n, p, run, f"{dt:.6f}"])
    shown = out_csv.resolve()
    if shown.is_relative_to(REPO_ROOT):
        shown = shown.relative_to(REPO_ROOT)
    print(f"Wrote {len(rows)} rows to {shown}")
    return rows


def print_median_table(rows):
    """Print the median time for each (workload, n, p)."""
    groups = {}
    for workload, n, p, _run, dt in rows:
        groups.setdefault((workload, n, p), []).append(dt)
    print()
    print(f"{'workload':<10}{'n':>13}{'p':>4}{'median time (s)':>18}")
    print("-" * 45)
    for (workload, n, p), times in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0] != WORKLOAD_SERIAL, kv[0][2])):
        print(f"{workload:<10}{n:>13,d}{p:>4}{statistics.median(times):>18.4f}")
