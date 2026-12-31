"""Time exp, log, sin and cos of two commits, of plain Blood loops and of NumPy on this machine. Writes every sample as JSON.

Both commits run benchmarks/functions.blood of the current checkout. Commit your work first.
"""

import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import time

from run import metadata
from pull_request import unpack
import numpy as np

NAMES = ("exp", "log", "sin", "cos")
PROGRAM = "benchmarks/functions.blood"


def blood(binary):
    rows = {}
    for line in subprocess.check_output([binary], text=True).splitlines():
        job, n, size, ns = map(int, line.split())
        rows.setdefault((NAMES[job % 4], n, 8 * size, "plain" if job >= 4 else "hematite"), []).append(ns / 1000)
    return rows


def numpy():
    """The same values, warm-up, number of calls and samples as the Blood program."""
    rows = {}
    for n in (128, 1024):
        rounds = 128 if n == 128 else 8
        for name in NAMES:
            f = getattr(np, name)
            for bits, dtype in ((32, np.float32), (64, np.float64)):
                x = ((1 + np.arange(n * n) % 1240) / 100.0).astype(dtype).reshape(n, n)
                for _ in range(4):
                    z = f(x)
                samples = []
                for _ in range(9):
                    start = time.perf_counter_ns()
                    for _ in range(rounds):
                        z = f(x)
                    samples.append((time.perf_counter_ns() - start) / rounds / 1000)
                assert z.dtype == dtype
                rows[name, n, bits, "hematite"] = samples
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="v0.5.0")
    parser.add_argument("--passes", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    info = metadata()
    revisions = {"base": args.base, "head": "HEAD"}
    samples = {}
    load = [os.getloadavg()]
    with tempfile.TemporaryDirectory() as folder:
        sides = {"numpy": numpy}
        for side, revision in revisions.items():
            tree = Path(folder) / side
            unpack(revision, tree)
            shutil.copy(PROGRAM, tree / PROGRAM)
            subprocess.run(["blood", "pkg", "fetch"], cwd=tree, check=True)
            subprocess.run(["blood", "build", "--release", "benchmarks.functions.main", "-o", "functions"], cwd=tree, check=True)
            sides[side] = lambda binary=tree / "functions": blood(binary)
        order = ("base", "numpy", "head")
        for i in range(args.passes):
            for side in order if i % 2 == 0 else order[::-1]:
                for (*key, kind), values in sides[side]().items():
                    # Both binaries hold the plain loops. They do not use Hematite, so one is enough.
                    if kind == "plain" and side == "base":
                        continue
                    samples.setdefault(tuple(key), {}).setdefault("plain" if kind == "plain" else side, []).extend(values)
    load.append(os.getloadavg())
    results = [dict(function=name, n=n, bits=bits, **{f"{side}_us": [round(x, 3) for x in values] for side, values in sides.items()})
               for (name, n, bits), sides in samples.items()]
    commits = {side: subprocess.check_output(["git", "rev-parse", f"{r}^{{commit}}"], text=True).strip() for side, r in revisions.items()}
    report = dict(date=datetime.date.today().isoformat(), base=args.base, commits=commits, load=load, environment=info, results=results)
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print("Median µs per call\n")
    print(f"| Function | n | Type | {args.base} | New | Plain Blood | NumPy | Plain Blood / New | NumPy / New |\n|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in results:
        old, new, plain, other = (statistics.median(r[f"{side}_us"]) for side in ("base", "head", "plain", "numpy"))
        print(f"| `{r['function']}` | {r['n']} | f{r['bits']} | {old:,.1f} | {new:,.1f} | {plain:,.1f} | {other:,.1f} | {plain / new:.2f} | {other / new:.2f} |")


if __name__ == "__main__":
    main()
