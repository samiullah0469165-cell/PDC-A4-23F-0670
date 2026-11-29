"""Part C: automated visualization.

Reads results/metrics.csv and saves to figures/:
    time_vs_p.png         (i)   execution time vs p, one line per n
    speedup_vs_p.png      (ii)  speedup vs p, with the ideal linear line dashed
    efficiency_vs_p.png   (iii) efficiency vs p, one line per n
    overhead_vs_p.png     (iv)  total overhead T_o vs p, one line per n
    dashboard.png         (v)   all four as subplots of one figure

Each problem size n keeps the same color in every chart. Lines also differ
by marker shape and carry a direct label at their right end, so identity
never depends on color alone.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, ScalarFormatter  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
METRICS_CSV = REPO_ROOT / "results" / "metrics.csv"
FIG_DIR = REPO_ROOT / "figures"

# Colorblind-checked categorical slots 1-3 (blue, orange, aqua), assigned to
# n in ascending order, never cycled.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894"]
MARKERS = ["o", "s", "^"]
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e4e4e4"
REFERENCE = "#8a8a8a"  # ideal / threshold lines

PHYSICAL_CORES = 2
HW_THREADS = 4
TARGET_EFFICIENCY = 0.6

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "axes.titleweight": "bold",
    "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT_MUTED,
    "legend.frameon": False,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def n_label(n):
    exp = int(round(np.log10(n)))
    return f"n = 10$^{{{exp}}}$" if 10**exp == n else f"n = {n:,}"


def _series(df):
    """Yield (n, sub-DataFrame sorted by p, color, marker) for each n."""
    for i, n in enumerate(sorted(df.n.unique())):
        yield n, df[df.n == n].sort_values("p"), SERIES_COLORS[i], MARKERS[i]


def _style_axes(ax, ps):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ps))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlim(min(ps) / 1.25, max(ps) * 1.9)  # room for end labels
    ax.set_xlabel("Number of worker processes p (count)")
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _draw_lines(ax, df, column):
    """One 2px line per n with >=8px markers; returns the end points."""
    ends = []
    for n, sub, color, marker in _series(df):
        ax.plot(sub.p, sub[column], color=color, linewidth=2, marker=marker,
                markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                label=n_label(n), zorder=3)
        ends.append((sub.p.iloc[-1], sub[column].iloc[-1], n_label(n)))
    return ends


def _end_labels(ax, ends, min_gap_px=13):
    """Label each line at its right end, nudging labels apart vertically
    (in screen space) so they never overlap."""
    fig = ax.figure
    fig.canvas.draw()
    to_px = ax.transData.transform
    pts = sorted(((to_px((x, y))[1], x, y, text) for x, y, text in ends))
    placed = []
    for py, x, y, text in pts:
        if placed and py - placed[-1][0] < min_gap_px:
            py = placed[-1][0] + min_gap_px
        placed.append((py, x, y, text))
    inv = ax.transData.inverted()
    for py, x, y, text in placed:
        px = to_px((x, y))[0]
        _, ly = inv.transform((px, py))
        ax.annotate(text, xy=(x, y), xytext=(x * 1.12, ly), color=TEXT,
                    fontsize=9, va="center", ha="left", annotation_clip=False)


def _legend_below(ax):
    """Put the legend under the plot area, where it can't cover any data."""
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.14),
              ncol=len(labels), fontsize=8.5, handlelength=2.4,
              columnspacing=1.2)


def _core_markers(ax):
    """Mark the hardware limits: 2 physical cores and 4 hardware threads."""
    for p, text in ((PHYSICAL_CORES, "2 physical cores"), (HW_THREADS, "4 hw threads")):
        ax.axvline(p, color=REFERENCE, linewidth=0.8, linestyle=":", zorder=1)
        ax.annotate(text, xy=(p, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(4, -4), textcoords="offset points",
                    va="top", ha="left", fontsize=8, color=TEXT_MUTED)


# The four charts. Each draws onto a given Axes, so the dashboard reuses them.

def plot_time(ax, df):
    ps = sorted(df.p.unique())
    _style_axes(ax, ps)
    ends = _draw_lines(ax, df, "T_P_sec")
    ax.set_yscale("log")
    ax.set_ylabel("Parallel execution time T_P (s, log scale)")
    ax.set_title("(i) Execution time vs. p")
    _legend_below(ax)
    _end_labels(ax, ends)


def plot_speedup(ax, df):
    ps = sorted(df.p.unique())
    _style_axes(ax, ps)
    ax.plot(ps, ps, color=REFERENCE, linestyle="--", linewidth=1.5,
            label="Ideal linear speedup (S = p)", zorder=2)
    ends = _draw_lines(ax, df, "speedup")
    _core_markers(ax)
    # Log-2 on both axes, so ideal linear speedup is a straight diagonal.
    ax.set_yscale("log", base=2)
    lo = min(0.25, 2 ** np.floor(np.log2(df.speedup.min())))
    yt = [2.0**k for k in range(int(np.log2(lo)), int(np.log2(max(ps))) + 1)]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(lo / 1.15, max(ps) * 1.15)
    ax.set_ylabel("Speedup S = T_S / T_P (×, log scale)")
    ax.set_title("(ii) Speedup vs. p")
    _legend_below(ax)
    _end_labels(ax, ends)


def plot_efficiency(ax, df):
    ps = sorted(df.p.unique())
    _style_axes(ax, ps)
    ax.axhline(1.0, color=REFERENCE, linestyle="--", linewidth=1.5,
               label="Ideal efficiency (E = 1)", zorder=2)
    ax.axhline(TARGET_EFFICIENCY, color=REFERENCE, linestyle=":", linewidth=1.2,
               label=f"E = {TARGET_EFFICIENCY} target", zorder=2)
    ends = _draw_lines(ax, df, "efficiency")
    _core_markers(ax)
    # Headroom above E = 1 keeps the core labels at the top clear of the data.
    ax.set_ylim(0, max(1.3, df.efficiency.max() * 1.18))
    ax.set_ylabel("Efficiency E = S / p (fraction, 1 = ideal)")
    ax.set_title("(iii) Efficiency vs. p")
    _legend_below(ax)
    _end_labels(ax, ends)


def plot_overhead(ax, df):
    ps = sorted(df.p.unique())
    _style_axes(ax, ps)
    ax.axhline(0, color=REFERENCE, linewidth=1, zorder=2)
    ends = _draw_lines(ax, df, "overhead_sec")
    # Overheads span ~3 orders of magnitude and can be slightly negative at
    # p = 1 (timing noise), so use a symmetric log scale. The scale is linear
    # within +/-10 ms, so that noise sits flat near zero instead of looking
    # like a large swing.
    ax.set_yscale("symlog", linthresh=1e-2)
    ax.set_ylabel("Total overhead T_o = p·T_P − T_S (s, symlog scale)")
    ax.set_title("(iv) Total overhead vs. p")
    _legend_below(ax)
    _end_labels(ax, ends)


CHARTS = [
    ("time_vs_p.png", plot_time, "Monte Carlo π: execution time vs. number of workers"),
    ("speedup_vs_p.png", plot_speedup, "Monte Carlo π: speedup vs. number of workers"),
    ("efficiency_vs_p.png", plot_efficiency, "Monte Carlo π: efficiency vs. number of workers"),
    ("overhead_vs_p.png", plot_overhead, "Monte Carlo π: total overhead vs. number of workers"),
]


def make_plots(metrics_csv=METRICS_CSV, fig_dir=FIG_DIR):
    df = pd.read_csv(metrics_csv)
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    for filename, draw, title in CHARTS:
        fig, ax = plt.subplots(figsize=(7.5, 5.6), layout="constrained")
        draw(ax, df)
        ax.set_title(title)
        out = fig_dir / filename
        fig.savefig(out)
        plt.close(fig)
        saved.append(out)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11.5), layout="constrained")
    for ax, (_, draw, _) in zip(axes.flat, CHARTS):
        draw(ax, df)
    fig.suptitle("Monte Carlo π: parallel performance dashboard "
                 "(multiprocessing.Pool, 2 cores / 4 threads)",
                 fontsize=14, fontweight="bold", color=TEXT)
    out = fig_dir / "dashboard.png"
    fig.savefig(out)
    plt.close(fig)
    saved.append(out)

    for path in saved:
        print(f"Saved {path.relative_to(REPO_ROOT)}")
    return saved


if __name__ == "__main__":
    make_plots()
