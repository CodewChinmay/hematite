"""Time einsum against np.einsum and print a table of medians. Both use the same BLAS and one thread.

Build first: blood build --release benchmarks.einsum.main -o build/einsum
"""

import os

os.environ.update(VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import json
import statistics
import subprocess
import time

import numpy as np

SPAN, SAMPLES = 5_000_000, 9


def filled(shape, seed, dtype):
    n = int(np.prod(shape))
    return ((1 + (np.arange(n) * 7919 + seed) % 1240) / 100.0).astype(dtype).reshape(shape)


def timed(f, calls):
    start = time.perf_counter_ns()
    for _ in range(calls):
        f()
    return time.perf_counter_ns() - start


def numpy(text, a, b, bits):
    dtype = {32: np.float32, 64: np.float64}[bits]
    arrays = [filled(a, 0, dtype)] + ([filled(b, 611, dtype)] if b else [])
    best = []
    # NumPy only uses BLAS for some texts with optimize=True, so take the faster of the two.
    for optimize in (False, True):
        def f():
            out = np.einsum(text, *arrays, optimize=optimize)
            # A transpose is only a view in NumPy.
            return out if out.base is None else out.copy()
        calls = 1
        while timed(f, calls) < SPAN:
            calls *= 2
        best.append(statistics.median(timed(f, calls) / calls for _ in range(SAMPLES)))
    return min(best) / 1000


def main():
    rows = {}
    for line in subprocess.check_output(["build/einsum"], text=True).splitlines():
        text, a, b, bits, calls, ns = line.split("|")
        rows.setdefault((text, a, b, int(bits)), []).append(int(ns) / int(calls) / 1000)
    print("| Text | Shapes | Type | Hematite | NumPy | Hematite / NumPy |\n|---|---|---|---:|---:|---:|")
    for (text, a, b, bits), samples in rows.items():
        ours, theirs = statistics.median(samples), numpy(text, json.loads(a), json.loads(b), bits)
        print(f"| `{text}` | {a}{', ' + b if json.loads(b) else ''} | f{bits} | {ours:,.2f} | {theirs:,.2f} | {ours / theirs:.2f} |")


if __name__ == "__main__":
    main()
