"""Monte Carlo estimation of pi (Option 3).

Draw n points (x, y) uniformly in the unit square and count how many fall
inside the quarter circle x^2 + y^2 <= 1. That fraction approaches pi/4, so
pi ~= 4 * hits / n.
"""

import multiprocessing as mp

import numpy as np

DEFAULT_SEED = 42

# Worker start method. "forkserver" is the Linux default since Python 3.14.
# It was cheaper than "fork" for p >= 4 on this machine and avoids forking a
# process that may already have threads running. Set explicitly so results
# don't depend on the Python version.
START_METHOD = "forkserver"

# Samples per chunk. Two float32 buffers of 2^16 elements are 256 KiB each,
# small enough to stay in the per-core L2 cache. This was the fastest size
# measured on this machine (2^16..2^22 tried); it also keeps memory use
# constant, so n = 1e8 needs no more RAM than n = 1e6.
CHUNK = 1 << 16


def count_hits(n, seed, chunk=CHUNK):
    """Count how many of n random points land inside the quarter circle.

    This is the fastest single-threaded kernel we found. It is vectorized
    with numpy and reuses preallocated buffers through ``out=``, so the hot
    loop allocates no new arrays. It also uses float32 samples, which are
    about 2x faster to generate and process than float64. The float32
    rounding error (~1e-7) is far below the Monte Carlo sampling error
    (~1.6e-4 at n = 1e8), so the estimate is just as good.
    """
    rng = np.random.default_rng(seed)
    x = np.empty(chunk, dtype=np.float32)
    y = np.empty(chunk, dtype=np.float32)
    inside = np.empty(chunk, dtype=bool)

    hits = 0
    remaining = n
    while remaining > 0:
        m = min(chunk, remaining)
        xs, ys, ins = x[:m], y[:m], inside[:m]
        rng.random(out=xs, dtype=np.float32)
        rng.random(out=ys, dtype=np.float32)
        np.multiply(xs, xs, out=xs)        # x^2
        np.multiply(ys, ys, out=ys)        # y^2
        np.add(xs, ys, out=xs)             # x^2 + y^2
        np.less_equal(xs, 1.0, out=ins)    # inside the quarter circle?
        hits += int(np.count_nonzero(ins))
        remaining -= m
    return hits


def serial_pi(n, seed=DEFAULT_SEED):
    """Serial baseline (T_S): estimate pi from n samples in one process."""
    return 4.0 * count_hits(n, seed) / n


def split_work(n, p):
    """Split n samples into p near-equal parts (the first n % p get +1)."""
    base, rem = divmod(n, p)
    return [base + (1 if i < rem else 0) for i in range(p)]


def _worker(task):
    """Pool task: count hits for (n_i, seed_i). Defined at module level so it
    can be pickled and sent to worker processes."""
    n_i, seed_i = task
    return count_hits(n_i, seed_i)


def make_pool(p):
    """Create a pool of p worker processes."""
    return mp.get_context(START_METHOD).Pool(processes=p)


def parallel_pi(n, p, seed=DEFAULT_SEED, pool=None):
    """Parallel version (T_P): split n samples across p workers.

    Each worker gets its own statistically independent random stream,
    created from one root seed with numpy's SeedSequence.spawn. Results are
    reproducible for a given (seed, p), and the workers' streams don't
    overlap. The workers' hit counts are summed in the parent process.

    If ``pool`` is given (a warm pool with p workers) it is reused, so the
    measured time excludes process start-up. Otherwise a temporary pool is
    created and shut down here.
    """
    seeds = np.random.SeedSequence(seed).spawn(p)
    tasks = list(zip(split_work(n, p), seeds))
    if pool is None:
        with make_pool(p) as own_pool:
            hits = own_pool.map(_worker, tasks, chunksize=1)
    else:
        hits = pool.map(_worker, tasks, chunksize=1)
    return 4.0 * sum(hits) / n
