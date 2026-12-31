"""Run both programs and save the raw times. Usage: python3 run.py RESULT.json (after the build commands in docs/GPU.md)."""
import json
import os
import platform
import statistics
import subprocess
import sys

SIZES = ["64", "128", "256", "512", "1024", "2048", "4096"]


def rows(*command):
    lines = subprocess.run(command, check=True, capture_output=True, text=True).stdout.splitlines()
    return [json.loads(line) for line in lines]


def text(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


result = {
    "machine": text("sysctl", "-n", "machdep.cpu.brand_string"),
    "system": "macOS " + platform.mac_ver()[0],
    "blood": text("blood", "--version"),
    "power": text("pmset", "-g", "batt").splitlines()[0],
    "load_before": os.getloadavg(),
    "products": rows("./build/product", "4", *SIZES),
    "load_between": os.getloadavg(),
    "training": rows("./build/training", "5"),
    "load_after": os.getloadavg(),
}
with open(sys.argv[1], "w", encoding="utf-8") as out:
    out.write(json.dumps(result, indent=1) + "\n")

for table, name, unit in (("products", ("n", "route", "data"), "calls"), ("training", ("provider",), None)):
    times = {}
    for row in result[table]:
        per = row[unit] if unit else 1
        times.setdefault(tuple(row[k] for k in name), []).extend(t / per / 1e6 for t in row["ns"])
    for key, values in times.items():
        print(*key, f"median {statistics.median(values):.4f} ms", f"({min(values):.4f} to {max(values):.4f}, {len(values)} samples)")
