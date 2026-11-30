# PDC Assignment 4: Parallel Performance Analyzer

Parallel and Distributed Computing, Assignment 4, Question 3.
Roll number: 23F-0670.

This project measures how well a CPU-bound problem scales when it is split
across multiple worker processes. It times a serial and a parallel version
of the same computation over several problem sizes and process counts,
computes the standard parallel performance metrics (speedup, efficiency,
cost, total overhead and the Karp–Flatt serial fraction), and plots them,
all from one command.

## Chosen workload: Option 3, Monte Carlo estimation of π

Draw *n* random points (x, y) uniformly in the unit square and count how many
land inside the quarter circle x² + y² ≤ 1. That fraction approaches π/4, so
π ≈ 4 · hits / n. The samples are independent, so the work splits into
parts that need no communication until the final sum.

- **Serial version (T_S)** in `src/montecarlo.py`, `serial_pi`. This is the
  fastest single-threaded version measured: numpy-vectorized, using float32
  samples and preallocated buffers with in-place operations. It processes
  the samples in chunks of 2¹⁶, sized to fit the per-core L2 cache, so
  memory use stays constant and n = 10⁸ fits easily in RAM. Fixed seed (42).
- **Parallel version (T_P)** in `src/montecarlo.py`, `parallel_pi`. It uses
  `multiprocessing.Pool` with p worker processes. n is split into p
  near-equal parts. Each worker runs the same kernel on its own independent
  random stream, created with numpy's `SeedSequence(42).spawn(p)`. The
  parent sums the hit counts.
- **Experiment.** p ∈ {1, 2, 4, 8} and n ∈ {10⁶, 10⁷, 10⁸}, 5 runs for every
  configuration, using the median. Every run is saved to
  `results/raw_timings.csv` (`workload, n, p, run, time_sec`), where
  `workload` is `serial` or `parallel`.

## Machine specifications

| | |
|---|---|
| CPU | Intel Core i5-7200U @ 2.50 GHz (Kaby Lake, 3.1 GHz max turbo) |
| Cores / threads | **2 physical cores, 4 hardware threads** (Hyper-Threading) |
| Cache | L1d 32 KiB/core, L2 256 KiB/core, L3 3 MiB shared |
| RAM | 7.9 GB installed; 3.8 GiB available to WSL2 |
| Host OS | Windows 11 Pro (build 10.0.26200) |
| Linux environment | WSL2 3.0.5, Ubuntu 26.04.1 LTS, kernel 6.18.58.1-microsoft-standard-WSL2 |
| Python | 3.14.4, numpy 2.5.5, pandas 3.1.1, matplotlib 3.11.2 |

The machine has only 2 physical cores, so p = 4 relies on Hyper-Threading
and p = 8 is **oversubscribed** (8 processes on 4 hardware threads). This
sets the scalability limits discussed in the analysis.

## How to install and run

Requires Python 3.10+ on Linux, WSL2 or macOS.

```bash
git clone https://github.com/samiullah0469165-cell/PDC-A4-23F-0670.git
cd PDC-A4-23F-0670
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/main.py
```

`python src/main.py` runs the whole pipeline (about 40 s on this machine):

1. **Benchmark** (Part A): times all (n, p) configurations and writes
   `results/raw_timings.csv`
2. **Metrics** (Part B): writes `results/metrics.csv`, prints the metrics
   table and the E ≥ 0.6 problem-size estimate
3. **Plots** (Part C): writes the five figures to `figures/`

To recompute metrics and plots from the existing CSV without re-timing,
run `python src/main.py --skip-benchmark`.

For stable timings, run on an otherwise idle machine. Background work (an
IDE indexing files, for example) can easily double a 1-second
measurement.

## Repository structure

```
PDC-A4-23F-0670/
├── src/
│   ├── main.py          ← runs everything end-to-end
│   ├── montecarlo.py    ← serial and parallel π estimators
│   ├── benchmark.py     ← timing loop → raw_timings.csv
│   ├── metrics.py       ← metrics engine → metrics.csv
│   └── plot.py          ← figures
├── results/
│   ├── raw_timings.csv
│   └── metrics.csv
├── figures/             ← all generated plots
├── README.md
├── requirements.txt
└── .gitignore
```
