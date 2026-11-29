"""PDC Assignment 4, Q3: Parallel Performance Analyzer (Option 3: Monte Carlo pi).

Runs the whole pipeline with one command, from the repo root:

    python src/main.py

Part A: time the serial and parallel pi estimators for every (n, p) and
write results/raw_timings.csv.
"""

import os
import platform
import time

import benchmark


def main():
    print("Monte Carlo pi: serial vs multiprocessing.Pool")
    print(f"Python {platform.python_version()} on {platform.system()} {platform.release()}, "
          f"{os.cpu_count()} logical CPUs")
    print(f"n = {benchmark.NS}, p = {benchmark.PS}, {benchmark.RUNS} runs each\n")

    t0 = time.perf_counter()
    rows = benchmark.run_timings()
    benchmark.print_median_table(rows)
    print(f"\nPart A finished in {time.perf_counter() - t0:.1f} s")


# The guard is required: with the "forkserver"/"spawn" start methods, worker
# processes import this module, and must not start the benchmark again.
if __name__ == "__main__":
    main()
