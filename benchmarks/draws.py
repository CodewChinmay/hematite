"""Compare benchmarks/draws.blood with NumPy's Generator. Median of 25 calls in ms.

    blood build --release --frozen benchmarks.draws.main -o build/draws
    python benchmarks/draws.py
"""

import subprocess
import time

import numpy as np

N = 1_000_000
NAMES = ["`integers`, 0 to 99", "`exponential`", "`gamma`, alpha 0.5", "`gamma`, alpha 2.5", "`poisson`, mean 3", "`poisson`, mean 100",
         "`binomial`, 20 tries at 0.3", "`binomial`, 1,000 tries at 0.4", "`permutation`", "`choice`, `.Allow`", "`choice`, 1,000 of them, `.Never`",
         "`choice`, half of them, `.Never`", "`weighted_choice` from 1,000, `.Allow`", "`weighted_choice`, `.Allow`", "`weighted_choice`, 1,000 of them, `.Never`",
         "`weighted_choice`, a tenth of them, `.Never`"]


def median(call):
    times = []
    for _ in range(25):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return sorted(times)[12] * 1e3


def main():
    # First, so that a missing program is noticed at once.
    lines = subprocess.run(["build/draws"], check=True, capture_output=True, text=True).stdout.splitlines()
    rng = np.random.default_rng(164)
    few, many = rng.random(1000), rng.random(N)
    few, many = few / few.sum(), many / many.sum()
    double = [lambda: rng.integers(0, 100, N), lambda: rng.exponential(2, N), lambda: rng.gamma(0.5, 2, N), lambda: rng.gamma(2.5, 2, N),
              lambda: rng.poisson(3, N), lambda: rng.poisson(100, N), lambda: rng.binomial(20, 0.3, N), lambda: rng.binomial(1000, 0.4, N),
              lambda: rng.permutation(N), lambda: rng.choice(N, N), lambda: rng.choice(N, 1000, replace=False), lambda: rng.choice(N, N // 2, replace=False),
              lambda: rng.choice(1000, N, p=few), lambda: rng.choice(N, N, p=many), lambda: rng.choice(N, 1000, replace=False, p=many),
              lambda: rng.choice(N, N // 10, replace=False, p=many)]
    # NumPy draws whole numbers as integers, so only these have an f32 version.
    single = {1: lambda: rng.standard_exponential(N, "f4"), 2: lambda: rng.standard_gamma(0.5, N, "f4"), 3: lambda: rng.standard_gamma(2.5, N, "f4")}
    reference = {8: [median(call) for call in double], 4: {job: median(call) for job, call in single.items()}}
    print("| Call | Type | Hematite | NumPy | Ratio |\n|---|---|---:|---:|---:|")
    for line in lines:
        job, size, ns = map(int, line.split())
        ours, theirs = ns / 1e6, reference[8 if size == 4 and job not in single else size][job]
        print(f"| {NAMES[job]} | {'' if job >= 8 else f'f{8 * size}'} | {ours:.3f} | {theirs:.3f} | {ours / theirs:.2f} |")


if __name__ == "__main__":
    main()
