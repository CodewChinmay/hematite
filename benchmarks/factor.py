"""Compare benchmarks/factor.blood with NumPy on one thread. Best and median of 5 to 15 samples in µs.

    blood build --release --frozen benchmarks.factor.main -o build/factor
    python benchmarks/factor.py [output.json] [older program]

The older program is the same benchmark built from another version of Hematite.
"""

import json
import os
import subprocess
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402

JOBS = ["solve", "inverse", "cholesky", "eigen_symmetric", "svd", "qr"]
SIZES = [4, 8, 16, 32, 64, 128, 256, 512]


def program(path):
    out = {}
    for line in subprocess.run([path], check=True, capture_output=True, text=True).stdout.splitlines():
        job, n, size, best, median = map(int, line.split())
        out[job, n, size] = [best / 1e3, median / 1e3]
    return out


def sample(call, n):
    calls = 200 if n <= 16 else 10 if n <= 64 else 1
    times = []
    for _ in range(6 if n == 512 else 16):
        start = time.perf_counter_ns()
        for _ in range(calls):
            call()
        times.append((time.perf_counter_ns() - start) / calls / 1e3)
    times = sorted(times[1:])
    return [times[0], times[len(times) // 2]]


def numpy_times():
    out = {}
    for size in (8, 4):
        for n in SIZES:
            rng = np.random.default_rng(5)
            wide = rng.standard_normal((n, n))
            a, s = wide.astype(f"f{size}"), (wide.T @ wide).astype(f"f{size}")
            b = rng.standard_normal(n).astype(f"f{size}")
            calls = [lambda: np.linalg.solve(a, b), lambda: np.linalg.inv(a), lambda: np.linalg.cholesky(s),
                     lambda: np.linalg.eigh(s), lambda: np.linalg.svd(a, full_matrices=False), lambda: np.linalg.qr(a)]
            for job, call in enumerate(calls):
                out[job, n, size] = sample(call, n)
    return out


def main():
    ours = program("build/factor")
    older = program(sys.argv[2]) if len(sys.argv) > 2 else {}
    reference = numpy_times()
    rows = []
    print("| Call | Rows | Type | Before | Now | NumPy | Now / NumPy |\n|---|---:|---|---:|---:|---:|---:|")
    for job, n, size in sorted(ours, key=lambda k: (-k[2], k[0], k[1])):
        now, then, theirs = ours[job, n, size], older.get((job, n, size)), reference[job, n, size]
        before = f"{then[1]:,.1f}" if then else ""
        print(f"| {JOBS[job]} | {n} | f{8 * size} | {before} | {now[1]:,.1f} | {theirs[1]:,.1f} | {now[1] / theirs[1]:.2f} |")
        rows.append({"call": JOBS[job], "rows": n, "bytes": size, "before": then, "now": now, "numpy": theirs})
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump({"numpy": np.__version__, "blas": np.show_config("dicts")["Build Dependencies"]["blas"]["name"],
                       "unit": "microseconds, best and median", "rows": rows}, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
