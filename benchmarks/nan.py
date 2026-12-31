"""Compare benchmarks/nan.blood with NumPy on 1024 x 1024 values. Median of 9 calls in µs.

    blood build --release --frozen benchmarks.nan.main -o build/nan
    python benchmarks/nan.py
"""

import subprocess
import time
import warnings

import numpy as np

JOBS = [("nan_reduce(.Sum)", np.nansum), ("nan_reduce(.Mean)", np.nanmean), ("nan_reduce(.Min)", np.nanmin), ("nan_variance", np.nanvar),
        ("product", np.prod), ("any", np.any), ("all", np.all), ("count_true", np.count_nonzero),
        ("nan_median", np.nanmedian)]
AXES = ["0", "1", "whole"]


def median(call):
    times = []
    for _ in range(9):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return sorted(times)[4] * 1e6


def main():
    # First, so that a missing program is noticed at once.
    lines = subprocess.run(["build/nan"], check=True, capture_output=True, text=True).stdout.splitlines()
    rng = np.random.default_rng(153)
    inputs = {}
    for size in (4, 8):
        a = rng.normal(size=(1024, 1024)).astype(f"f{size}")
        b = a.copy()
        b[rng.random(a.shape) < 0.01] = np.nan
        inputs[size, 0], inputs[size, 1] = a, b
    warnings.simplefilter("ignore")
    print("| Call | Axis | NaN | Type | Hematite | NumPy | Ratio |\n|---|---|---|---|---:|---:|---:|")
    for line in lines:
        job, data, axis, size, ns = map(int, line.split())
        name, call = JOBS[job]
        x = inputs[size, data]
        if 4 < job < 8:
            # A mask does not depend on the type of the values.
            if size == 4 or data:
                continue
            x = x > 0
        ours, theirs = ns / 1e3, median(lambda: call(x, axis=None if axis == 2 else axis))
        kind = "bool" if 4 < job < 8 else f"f{8 * size}"
        print(f"| `{name}` | {AXES[axis]} | {['none', '1%'][data]} | {kind} | {ours:.1f} | {theirs:.1f} | {ours / theirs:.2f} |")


if __name__ == "__main__":
    main()
