"""Measure full digit training runs on macOS. Run from the repository root."""

import json
import os
import platform
import re
from statistics import median
import subprocess
import tempfile


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def measure(command, mode):
    args = [*command, "manual"] if mode == "manual" else command
    result = subprocess.run(["/usr/bin/time", "-l", *args], text=True, capture_output=True, check=True)
    rss = re.search(r"(\d+)\s+maximum resident set size", result.stderr)
    data = json.loads(result.stdout)
    if not data["held_out_accuracy"] >= 325 / 360:
        raise ValueError(data)
    return dict(data, peak_rss_bytes=int(rss[1]))


def main():
    if platform.system() != "Darwin":
        raise SystemExit("Requires macOS /usr/bin/time -l (RSS in bytes)")
    threads = {key: "1" for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
                                    "MKL_NUM_THREADS", "OMP_NUM_THREADS")}
    os.environ.update(threads)
    build = ["blood", "build", "--release", "--frozen", "digits.network.main", "-o", "build/network"]
    os.makedirs("build", exist_ok=True)
    commit = output("git", "rev-parse", "HEAD")
    modified = bool(output("git", "status", "--porcelain", "--untracked-files=no"))
    subprocess.run(build, check=True, stdout=subprocess.DEVNULL)
    report = dict(commit=commit, tracked_changes=modified, build=build,
                  cpu=output("sysctl", "-n", "machdep.cpu.brand_string"),
                  system=platform.platform(), python=platform.python_version(),
                  blood=output("blood", "--version"), clang=output("clang", "--version").splitlines()[0],
                  threads=threads, provider="hematite.Portable", pairs=[])
    with tempfile.TemporaryDirectory() as tmp:
        command = ["build/network", "examples/digits/data/digits.csv", tmp]
        errors = json.loads(output(*command, "check"))
        if not (0 <= errors["f32"] <= 1e-5 and 0 <= errors["f64"] <= 1e-12):
            raise ValueError(errors)
        report["first_max_abs_error"] = errors
        modes = ("manual", "graph")
        for order, count in ((modes, 4), (modes[::-1], 5)):
            for mode in order:
                for _ in range(4):  # correctness run and three warm-ups
                    measure(command, mode)
            for _ in range(count):
                report["pairs"].append({mode: measure(command, mode) for mode in order})
    pairs = report["pairs"]
    report["medians"] = {
        mode: {key: median(pair[mode][key] for pair in pairs)
               for key in ("nanoseconds", "peak_rss_bytes")} for mode in modes
    }
    report["median_paired_ratio"] = median(
        pair["graph"]["nanoseconds"] / pair["manual"]["nanoseconds"] for pair in pairs
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
