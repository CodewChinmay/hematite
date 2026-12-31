"""Time reading and writing a table of 100,000 rows and 10 columns against np.loadtxt and np.savetxt. Medians of 9 samples.

Build first: blood build --release benchmarks.text.main -o build/text
"""

import io
import statistics
import subprocess
import time

import numpy as np

ROWS, COLUMNS, SAMPLES = 100_000, 10, 9


def median_ms(f):
    times = []
    for _ in range(SAMPLES):
        start = time.perf_counter_ns()
        f()
        times.append(time.perf_counter_ns() - start)
    return statistics.median(times) / 1e6


def main():
    rng = np.random.default_rng(149)
    x = rng.normal(size=(ROWS, COLUMNS))
    texts = {
        "all digits": "\n".join(",".join(map(repr, row)) for row in x.tolist()) + "\n",
        "4 decimals": "\n".join(",".join(f"{v:.4f}" for v in row) for row in x.tolist()) + "\n",
    }
    print("| Text | Type | Read | np.loadtxt | Write | np.savetxt |\n|---|---|---:|---:|---:|---:|")
    for name, text in texts.items():
        raw = text.encode()
        lines = subprocess.check_output(["build/text"], input=raw, text=False).decode().split()
        for bits in (32, 64):
            ours = [tuple(map(int, line.split("|")[1:])) for line in lines if line.startswith(f"{bits}|")]
            read, write = (statistics.median(column) / 1e6 for column in zip(*ours))
            dtype = f"f{bits // 8}"
            # Both sources are in memory, as for Hematite. Take the faster of the two.
            theirs = min(median_ms(lambda: np.loadtxt(io.StringIO(text), delimiter=",", dtype=dtype)),
                         median_ms(lambda: np.loadtxt(text.splitlines(), delimiter=",", dtype=dtype)))
            values = np.loadtxt(io.StringIO(text), delimiter=",", dtype=dtype)
            digits = "%.9g" if bits == 32 else "%.17g"
            saved = median_ms(lambda: np.savetxt(io.StringIO(), values, delimiter=",", fmt=digits))
            print(f"| {name} | f{bits} | {read:.1f} | {theirs:.1f} | {write:.1f} | {saved:.1f} |", flush=True)


if __name__ == "__main__":
    main()
