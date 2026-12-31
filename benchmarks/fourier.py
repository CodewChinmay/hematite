"""Compare benchmarks/fourier.blood with numpy.fft on normal values. Median of 15 samples in microseconds.

    blood build --release --frozen benchmarks.fourier.main -o build/fourier
    python benchmarks/fourier.py
"""

import subprocess
import time

import numpy as np

NAMES = ["rfft", "irfft", "fft", "ifft"]


def median(call):
    start = time.perf_counter()
    call()
    calls = max(1, int(2e-3 / (time.perf_counter() - start)))
    times = []
    for _ in range(15):
        start = time.perf_counter()
        for _ in range(calls):
            call()
        times.append((time.perf_counter() - start) / calls)
    return sorted(times)[7] * 1e6


def reference(job, shape, axis, size):
    rng = np.random.default_rng(159)
    x, y = (rng.normal(size=shape).astype(f"f{size}") for _ in range(2))
    z = (x + 1j * y).astype(f"c{2 * size}")
    half = np.fft.rfft(x, axis=axis)
    n = shape[axis]
    return median([lambda: np.fft.rfft(x, axis=axis), lambda: np.fft.irfft(half, n, axis=axis),
                   lambda: np.fft.fft(z, axis=axis), lambda: np.fft.ifft(z, axis=axis)][job])


def main():
    lines = subprocess.run(["build/fourier"], check=True, capture_output=True, text=True).stdout.splitlines()
    print("| Shape | Axis | Type | Call | Hematite | NumPy | Ratio |\n|---|---:|---|---|---:|---:|---:|")
    for line in lines:
        job, name, axis, size, ns = line.split()
        shape = tuple(map(int, name.split("x")))
        ours, theirs = int(ns) / 1e3, reference(int(job), shape, int(axis), int(size))
        print(f"| {name.replace('x', ' × ')} | {axis} | f{8 * int(size)} | {NAMES[int(job)]} | {ours:,.1f} | {theirs:,.1f} | {ours / theirs:.2f} |")


if __name__ == "__main__":
    main()
