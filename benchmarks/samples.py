"""Compare benchmarks/samples.blood with NumPy. Median of 25 calls in ms.

    blood build --release --frozen benchmarks.samples.main -o build/samples
    python benchmarks/samples.py
"""

import subprocess
import time

import numpy as np

NAMES = ["`convolve`, 100,000 by 101", "`convolve`, 1,000 by 1,000", "`correlate`, 100,000 by 101", "`interp`, random", "`interp`, sorted",
         "`average_axis(0)`, 1,024 weights", "`average_axis(1)`, 1,024 weights", "`average_axis(0)`, a weight for each value",
         "`average_axis(1)`, a weight for each value", "`average`", "`trapezoid_axis(0)`", "`trapezoid_axis(1)`", "`trapezoid_axis_at(0)`",
         "`trapezoid_axis_at(1)`"]


def median(call):
    times = []
    for _ in range(25):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return sorted(times)[12] * 1e3


def numpy_times(kind):
    rng = np.random.default_rng(160)
    normal = lambda *shape: rng.normal(size=shape).astype(kind)
    uniform = lambda *shape: rng.random(shape).astype(kind)
    long, short, left, right = normal(100000), normal(101), normal(1000), normal(1000)
    known, mixed = np.linspace(0, 1, 1000).astype(kind), uniform(1000000)
    ordered, table, weights, line = np.sort(mixed), normal(1024, 1024), uniform(1024, 1024), uniform(1024)
    return [median(call) for call in (
        lambda: np.convolve(long, short), lambda: np.convolve(left, right), lambda: np.correlate(long, short),
        lambda: np.interp(mixed, known, known), lambda: np.interp(ordered, known, known),
        lambda: np.average(table, 0, line), lambda: np.average(table, 1, line), lambda: np.average(table, 0, weights),
        lambda: np.average(table, 1, weights), lambda: np.average(table, weights=weights), lambda: np.trapezoid(table, dx=0.5, axis=0),
        lambda: np.trapezoid(table, dx=0.5, axis=1), lambda: np.trapezoid(table, line, axis=0), lambda: np.trapezoid(table, line, axis=1))]


def main():
    # First, so that a missing program is noticed at once.
    lines = subprocess.run(["build/samples"], check=True, capture_output=True, text=True).stdout.splitlines()
    reference = {4: numpy_times("f4"), 8: numpy_times("f8")}
    print("| Call | Type | Hematite | NumPy | Ratio |\n|---|---|---:|---:|---:|")
    for line in lines:
        job, size, ns = map(int, line.split())
        ours, theirs = ns / 1e6, reference[size][job]
        print(f"| {NAMES[job]} | f{8 * size} | {ours:.3f} | {theirs:.3f} | {ours / theirs:.2f} |")


if __name__ == "__main__":
    main()
