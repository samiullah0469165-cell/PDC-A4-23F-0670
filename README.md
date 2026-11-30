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

Requires Python 3.12+ (numpy 2.5 needs it; tested with 3.14.4) on Linux, WSL2 or macOS.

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

## Results

Median of 5 runs per configuration, from the final run of
`python src/main.py` on an idle machine. T_S is the serial median for the
same n. The raw runs are in [`results/raw_timings.csv`](results/raw_timings.csv)
and the full metrics in [`results/metrics.csv`](results/metrics.csv).

### Metrics table (terminal output)

```
            n   p   T_S (s)   T_P (s)  Speedup  Effic.  Cost (s)   T_o (s)  Serial f
------------------------------------------------------------------------------------
    1,000,000   1    0.0108    0.0111    0.976   0.976    0.0111    0.0003         -
    1,000,000   2    0.0108    0.0115    0.941   0.471    0.0231    0.0122    1.1246
    1,000,000   4    0.0108    0.0128    0.851   0.213    0.0510    0.0402    1.2339
    1,000,000   8    0.0108    0.0157    0.693   0.087    0.1252    0.1144    1.5057
------------------------------------------------------------------------------------
   10,000,000   1    0.1010    0.0989    1.021   1.021    0.0989   -0.0021         -
   10,000,000   2    0.1010    0.0591    1.709   0.854    0.1183    0.0172    0.1705
   10,000,000   4    0.1010    0.0587    1.720   0.430    0.2350    0.1340    0.4420
   10,000,000   8    0.1010    0.0655    1.541   0.193    0.5244    0.4234    0.5986
------------------------------------------------------------------------------------
  100,000,000   1    0.8958    0.9370    0.956   0.956    0.9370    0.0412         -
  100,000,000   2    0.8958    0.6237    1.436   0.718    1.2474    0.3516    0.3925
  100,000,000   4    0.8958    0.5124    1.748   0.437    2.0497    1.1539    0.4294
  100,000,000   8    0.8958    0.5767    1.553   0.194    4.6132    3.7175    0.5929
```

Columns: Speedup S = T_S / T_P, Efficiency E = S / p, Cost C = p · T_P,
Total overhead T_o = p · T_P − T_S, Serial f = Karp–Flatt serial fraction
(1/S − 1/p) / (1 − 1/p), which is undefined at p = 1.

### Bonus: problem size needed to keep E ≥ 0.6 (terminal output)

```
Bonus: problem size needed to keep E >= 0.6 as p doubles
  model: T_S = a*n, T_o = c_p + d_p*n, need n >= c_p / ((1/E - 1)*a - d_p)
  a = 9.970e-09 s/sample (serial cost per sample)
    p   c_p (s)  d_p (s/sample)  E_inf     n needed for E>=0.6  measured E at n = 1e6 / 1e7 / 1e8
    2    0.0099       2.137e-09   0.82                2.20e+06  0.47 / 0.85 / 0.72
    4    0.0292       1.088e-08   0.48             unreachable  0.21 / 0.43 / 0.44
        p 2 -> 4: E_inf = 0.48 < 0.6, so no problem size keeps E >= 0.6
    8    0.0788       3.547e-08   0.22             unreachable  0.09 / 0.19 / 0.19
        p 4 -> 8: E_inf = 0.22 < 0.6, so no problem size keeps E >= 0.6
  Note: this machine has 2 physical cores (4 hardware threads). Beyond p = 2, workers share cores,
  so the per-sample overhead d_p grows with p and caps efficiency no matter how large n is.
```

### Figures

#### (i) Execution time vs. p

![Execution time vs number of workers, one line per n](figures/time_vs_p.png)

#### (ii) Speedup vs. p

![Speedup vs number of workers with the ideal linear speedup line](figures/speedup_vs_p.png)

#### (iii) Efficiency vs. p

![Efficiency vs number of workers, one line per n](figures/efficiency_vs_p.png)

#### (iv) Total overhead vs. p

![Total overhead vs number of workers, one line per n](figures/overhead_vs_p.png)

#### (v) Dashboard

![Dashboard with all four plots as subplots](figures/dashboard.png)

## Analysis

**Serial baseline and overhead sources.** The serial kernel costs about
10 ns per sample (a = 9.97 × 10⁻⁹ s), so T_S grows linearly from 10.8 ms
(n = 10⁶) to 0.896 s (n = 10⁸). With one worker, the parallel version
matches it closely: S = 0.98, 1.02 and 0.96. The pool machinery therefore
adds only about 5 % at n = 10⁸ (T_o = 0.041 s). Process start-up, which is
the largest overhead (50–400 ms per pool on this machine), is deliberately
excluded from T_P: the pool is created once per p, outside the timed region,
and reused. If it were included, every n = 10⁶ run would be dominated by
process creation. The overheads that remain in T_P are distributing tasks
(pickling each (n_i, seed) pair and sending it through a pipe), waking the
workers, collecting the p results, and hardware contention once workers
share cores. Because Turbo Boost runs a single busy core faster than two,
the parallel runs may also execute at a lower clock than T_S was measured
at.

**Efficiency trends across n.** Efficiency falls as p grows for every n, and
is higher for larger problems. At n = 10⁶ the 11 ms of work is so small that
fixed per-task costs dominate: adding workers only slows the program down
(S = 0.94, 0.85 and 0.69 for p = 2, 4 and 8), and T_o grows from 12 ms to
114 ms. At n = 10⁷ and 10⁸ the fixed costs are amortized, and p = 2 reaches
E = 0.85 and 0.72. Cost C = p·T_P rises steeply with p (0.94 s to 4.61 s at
n = 10⁸), so the program is cost-optimal only up to p = 2.

**Scalability limit at p = 4 and p = 8.** The CPU has 2 physical cores.
Going from p = 2 to p = 4 adds only Hyper-Threading siblings, which share
each core's execution units and caches. The vectorized kernel is
floating-point-bound, so the extra threads mainly fill idle pipeline slots:
speedup at n = 10⁸ rises only from 1.44 to 1.75 (E drops to 0.44). At p = 8,
eight processes compete for four hardware threads, and the OS time-slices
them. Context switches and cache pollution then reduce speedup to 1.55
(E = 0.19). The speedup curve flattens near 2 regardless of n: the hardware
ceiling, not the algorithm, limits scaling.

**What the speedup curve and serial fraction say.** Algorithmically, the
program is almost entirely parallel: the only serial steps are splitting n
and summing p integers, which take microseconds. Yet the Karp–Flatt serial
fraction at n = 10⁸ is 0.39, 0.43 and 0.59 for p = 2, 4 and 8. Under Amdahl's
law a true serial fraction is constant. Here f grows with p, which shows
that the limit comes from overhead that increases with p (shared cores,
oversubscription, coordination) rather than from inherently serial code.
Read as an Amdahl fraction, f ≈ 0.4 caps speedup at 1/f ≈ 2.5, close to the
two-core ceiling observed. The lowest value, f = 0.17 at n = 10⁷ and p = 2,
is the best estimate of the program's effective parallel fraction (≈ 0.83)
on this hardware.

**Isoefficiency estimate (bonus).** Modeling T_S = a·n and
T_o = c_p + d_p·n, E ≥ 0.6 holds when n ≥ c_p / (⅔·a − d_p). For p = 2 this
gives n ≈ 2.2 × 10⁶, which matches the measurements (E = 0.47 at 10⁶,
0.85 at 10⁷). For p = 4 and p = 8 the per-sample overhead d_p is as large as or larger than
the useful work itself. The asymptotic efficiency is then only 0.48 and
0.22, so **no problem size** keeps E ≥ 0.6 when p doubles beyond 2. Growing
n cannot compensate for missing cores. On a machine with ≥ 8 physical
cores, d_p would be small, and the required n would grow roughly in
proportion to the fixed overhead c_p, i.e. with p.

*Measurement note:* timings on a laptop under WSL2 vary from run to run
(individual runs occasionally take 1.5–2× the median). The 5-run median,
round-robin interleaving of configurations and an untimed warm-up per
round keep the reported values stable. Trends visible only at n = 10⁶ are
the least reliable.
