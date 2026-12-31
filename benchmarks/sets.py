"""Compare benchmarks/sets.blood with NumPy on 1,048,576 values. Median of 5 calls in ms.

    blood build --release --frozen benchmarks.sets.main -o build/sets
    python benchmarks/sets.py
"""

import subprocess
import time

import numpy as np

N = 1 << 20
NAMES = ["unique", "unique_counts", "intersect1d", "union1d", "setdiff1d", "isin, as many", "isin, 100", "histogram, 100 bins", "histogram_edges, 101", "isin, 10", "isin, 1"]


def median(call):
    times = []
    for _ in range(5):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return sorted(times)[2] * 1e3


def numpy_times():
    rng = np.random.default_rng(142)
    out = {}
    for size, kind in ((4, "f4"), (8, "f8")):
        for data in range(2):
            a, b = ((rng.normal(size=N) if data == 0 else rng.integers(0, 1000, N)).astype(kind) for _ in range(2))
            edges = np.linspace(-4, 4, 101).astype(kind)
            calls = [lambda: np.unique(a), lambda: np.unique(a, return_counts=True), lambda: np.intersect1d(a, b), lambda: np.union1d(a, b),
                     lambda: np.setdiff1d(a, b), lambda: np.isin(a, b), lambda: np.isin(a, b[:100]), lambda: np.histogram(a, 100),
                     lambda: np.histogram(a, edges), lambda: np.isin(a, b[:10]), lambda: np.isin(a, b[:1])]
            for job, call in enumerate(calls):
                out[job, data, size] = median(call)
    return out


def main():
    # First, so that a missing program is noticed at once.
    lines = subprocess.run(["build/sets"], check=True, capture_output=True, text=True).stdout.splitlines()
    reference = numpy_times()
    print("| Call | Values | Type | Hematite | NumPy | Ratio |\n|---|---|---|---:|---:|---:|")
    for line in lines:
        job, data, size, ns = map(int, line.split())
        ours, theirs = ns / 1e6, reference[job, data, size]
        print(f"| {NAMES[job]} | {['normal', '1,000 distinct'][data]} | f{8 * size} | {ours:.1f} | {theirs:.1f} | {ours / theirs:.2f} |")


if __name__ == "__main__":
    main()
