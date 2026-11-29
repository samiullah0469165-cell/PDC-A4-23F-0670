"""Part B: metrics engine.

Reads results/raw_timings.csv, takes the median of the repeated runs for
each configuration, and computes for every (n, p):

    Speedup                 S   = T_S / T_P
    Efficiency              E   = S / p
    Cost                    C   = p * T_P
    Total overhead          T_o = p * T_P - T_S
    Serial fraction         f   = (1/S - 1/p) / (1 - 1/p)   (Karp-Flatt)

T_S is the median time of the serial baseline for the same n. T_P is the
median time of the parallel version with p workers. The serial fraction is
undefined at p = 1 (the denominator 1 - 1/p is 0), so it is left empty
there.

Writes results/metrics.csv, prints a formatted table, and (bonus) estimates
how large n must be to keep E >= 0.6 as p doubles.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = REPO_ROOT / "results" / "raw_timings.csv"
METRICS_CSV = REPO_ROOT / "results" / "metrics.csv"

TARGET_EFFICIENCY = 0.6
COLUMNS = ["n", "p", "T_S_sec", "T_P_sec", "speedup", "efficiency",
           "cost_sec", "overhead_sec", "serial_fraction"]


# Metric functions

def speedup(t_s, t_p):
    return t_s / t_p


def efficiency(s, p):
    return s / p


def cost(p, t_p):
    return p * t_p


def total_overhead(p, t_p, t_s):
    return p * t_p - t_s


def serial_fraction(s, p):
    """Karp-Flatt experimentally determined serial fraction.

    Undefined (NaN) at p = 1, where 1 - 1/p = 0.
    """
    if p == 1:
        return math.nan
    return (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)


# Pipeline

def load_medians(raw_csv=RAW_CSV):
    """Return (T_S per n, T_P per (n, p)) as median times over the runs."""
    raw = pd.read_csv(raw_csv)
    expected = {"workload", "n", "p", "run", "time_sec"}
    missing = expected - set(raw.columns)
    if missing:
        raise ValueError(f"{raw_csv} is missing columns: {sorted(missing)}")

    med = raw.groupby(["workload", "n", "p"], as_index=False)["time_sec"].median()
    t_s = med[med.workload == "serial"].set_index("n")["time_sec"]
    t_p = med[med.workload == "parallel"][["n", "p", "time_sec"]]
    if t_s.empty or t_p.empty:
        raise ValueError(f"{raw_csv} needs both 'serial' and 'parallel' rows")
    return t_s, t_p


def compute_metrics(raw_csv=RAW_CSV):
    """Compute every metric for every measured (n, p). Returns a DataFrame."""
    t_s_by_n, t_p = load_medians(raw_csv)
    rows = []
    for n, p, tp in t_p.sort_values(["n", "p"]).itertuples(index=False):
        if n not in t_s_by_n.index:
            raise ValueError(f"no serial baseline for n = {n}")
        ts = float(t_s_by_n[n])
        s = speedup(ts, tp)
        rows.append({
            "n": int(n),
            "p": int(p),
            "T_S_sec": ts,
            "T_P_sec": tp,
            "speedup": s,
            "efficiency": efficiency(s, p),
            "cost_sec": cost(p, tp),
            "overhead_sec": total_overhead(p, tp, ts),
            "serial_fraction": serial_fraction(s, p),
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def write_metrics(df, out_csv=METRICS_CSV):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, float_format="%.6f")


def format_table(df):
    """Return the metrics as a fixed-width text table."""
    header = (f"{'n':>13} {'p':>3} {'T_S (s)':>9} {'T_P (s)':>9} {'Speedup':>8} "
              f"{'Effic.':>7} {'Cost (s)':>9} {'T_o (s)':>9} {'Serial f':>9}")
    rule = "-" * len(header)
    lines = [header, rule]
    prev_n = None
    for r in df.itertuples(index=False):
        if prev_n is not None and r.n != prev_n:
            lines.append(rule)
        prev_n = r.n
        f = "-" if math.isnan(r.serial_fraction) else f"{r.serial_fraction:.4f}"
        lines.append(f"{r.n:>13,d} {r.p:>3d} {r.T_S_sec:>9.4f} {r.T_P_sec:>9.4f} "
                     f"{r.speedup:>8.3f} {r.efficiency:>7.3f} {r.cost_sec:>9.4f} "
                     f"{r.overhead_sec:>9.4f} {f:>9}")
    return "\n".join(lines)


# Bonus: problem size needed for E >= 0.6

def estimate_isoefficiency(df, target=TARGET_EFFICIENCY):
    """Estimate the smallest n with E(n, p) >= target, for each p > 1.

    Model (fitted to the measurements):
        T_S(n)    = a * n               serial work is linear in n
        T_o(n, p) = c_p + d_p * n       fixed + per-sample overhead
    Since E = T_S / (T_S + T_o), E >= target is equivalent to
        T_o <= k * T_S   with   k = 1/target - 1   (= 2/3 for E = 0.6),
    which gives
        n >= c_p / (k*a - d_p)      if k*a > d_p,
    and no n at all if k*a <= d_p. In that case even infinite n leaves
    E below target: the asymptotic efficiency is E_inf = a / (a + d_p).
    The fits are weighted by 1/n so that the small sizes count as much as
    the large ones. A negative intercept (noise) is treated as 0.

    Returns a list of dicts, one per p.
    """
    k = 1.0 / target - 1.0
    serial = df.drop_duplicates("n")[["n", "T_S_sec"]]
    ns_s = serial.n.to_numpy(dtype=float)
    # Serial cost per sample: mean of T_S/n over the sizes, each size
    # counted equally.
    a = float(np.sum(serial.T_S_sec.to_numpy() / ns_s) / len(ns_s))

    results = []
    for p in sorted(df.p.unique()):
        if p == 1:
            continue
        sub = df[df.p == p].sort_values("n")
        ns = sub.n.to_numpy(dtype=float)
        to = sub.overhead_sec.to_numpy()
        d_p, c_p = np.polyfit(ns, to, 1, w=1.0 / ns)
        c_p = max(float(c_p), 0.0)
        e_inf = a / (a + d_p) if a + d_p > 0 else 1.0
        if k * a > d_p:
            n_req = c_p / (k * a - d_p)
        else:
            n_req = math.inf
        results.append({
            "p": int(p),
            "measured_E": dict(zip(sub.n.astype(int), sub.efficiency)),
            "c_p": c_p, "d_p": float(d_p), "a": a,
            "E_inf": e_inf, "n_required": n_req,
        })
    return results


def format_isoefficiency(results, target=TARGET_EFFICIENCY):
    lines = [f"Bonus: problem size needed to keep E >= {target} as p doubles",
             f"  model: T_S = a*n, T_o = c_p + d_p*n, need n >= c_p / ((1/E - 1)*a - d_p)"]
    if results:
        lines.append(f"  a = {results[0]['a']:.3e} s/sample (serial cost per sample)")
    lines.append(f"  {'p':>3} {'c_p (s)':>9} {'d_p (s/sample)':>15} {'E_inf':>6}  "
                 f"{'n needed for E>=' + str(target):>22}  measured E at n = 1e6 / 1e7 / 1e8")
    prev = None
    for r in results:
        if math.isinf(r["n_required"]):
            need = "unreachable"
        elif r["n_required"] < 1:
            need = "any n"
        else:
            need = f"{r['n_required']:.2e}"
        measured = " / ".join(f"{e:.2f}" for e in r["measured_E"].values())
        lines.append(f"  {r['p']:>3} {r['c_p']:>9.4f} {r['d_p']:>15.3e} "
                     f"{r['E_inf']:>6.2f}  {need:>22}  {measured}")
        if prev is not None:
            if math.isinf(r["n_required"]):
                lines.append(f"        p {prev['p']} -> {r['p']}: E_inf = {r['E_inf']:.2f} < {target}, "
                             f"so no problem size keeps E >= {target}")
            elif not math.isinf(prev["n_required"]) and prev["n_required"] >= 1:
                lines.append(f"        p {prev['p']} -> {r['p']}: n must grow "
                             f"x{r['n_required'] / prev['n_required']:.1f}")
        prev = r
    lines.append("  Note: this machine has 2 physical cores (4 hardware threads). Beyond p = 2,"
                 " workers share cores,\n  so the per-sample overhead d_p grows with p and caps"
                 " efficiency no matter how large n is.")
    return "\n".join(lines)


def run(raw_csv=RAW_CSV, out_csv=METRICS_CSV):
    """Compute metrics, write metrics.csv, print the table and the bonus."""
    df = compute_metrics(raw_csv)
    write_metrics(df, out_csv)
    print(format_table(df))
    print(f"\nWrote {len(df)} rows to {out_csv.relative_to(REPO_ROOT)}\n")
    print(format_isoefficiency(estimate_isoefficiency(df)))
    return df


if __name__ == "__main__":
    run()
