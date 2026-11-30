"""PDC Assignment 4, Q3: Parallel Performance Analyzer (Option 3: Monte Carlo pi).

Runs the whole pipeline with one command, from the repo root:

    python src/main.py

  1. Part A: time the serial and parallel pi estimators for every (n, p)
     and write results/raw_timings.csv
  2. Part B: compute speedup, efficiency, cost, overhead and serial fraction
     and write results/metrics.csv
  3. Part C: draw the plots into figures/

`python src/main.py --skip-benchmark` reuses the existing raw_timings.csv
and only redoes steps 2 and 3.
"""

import argparse
import os
import platform
import time

import benchmark

# metrics and plot (pandas, matplotlib) are imported only after timing
# finishes, so the timed serial runs happen in a lean main process.


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-benchmark", action="store_true",
                        help="reuse results/raw_timings.csv instead of re-timing")
    args = parser.parse_args()

    print("Monte Carlo pi: serial vs multiprocessing.Pool")
    print(f"Python {platform.python_version()} on {platform.system()} {platform.release()}, "
          f"{os.cpu_count()} logical CPUs")
    t0 = time.perf_counter()

    print("\n=== Part A: timing ===")
    if args.skip_benchmark:
        print(f"Skipped; using existing {benchmark.RAW_CSV.relative_to(benchmark.REPO_ROOT)}")
    else:
        print(f"n = {benchmark.NS}, p = {benchmark.PS}, {benchmark.RUNS} runs each")
        rows = benchmark.run_timings()
        benchmark.print_median_table(rows)

    import metrics
    import plot

    print("\n=== Part B: metrics ===")
    metrics.run()

    print("\n=== Part C: plots ===")
    plot.make_plots()

    print(f"\nDone in {time.perf_counter() - t0:.1f} s")


# The guard is required: with the "forkserver"/"spawn" start methods, worker
# processes import this module, and must not start the pipeline again.
if __name__ == "__main__":
    main()
