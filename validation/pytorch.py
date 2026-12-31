"""Compare attention and batch normalization with saved numbers from PyTorch.

pytorch_make.py made pytorch.npz with PyTorch, which this check does not need. It covers values, slopes and second derivatives, the mean
and variance of a batch, and whole modules whose weights were moved. Errors are relative to the largest number of an array, or to 1.
"""

import io
from pathlib import Path
import subprocess

import numpy as np

LIMITS = {"f64": 1e-11, "f32": 1e-4}
RESULTS = ("y", "slope_", "bend_", "saved", "mean", "variance", "later_y")


def main():
    raw = Path("validation/pytorch.npz").read_bytes()
    want = np.load(io.BytesIO(raw))
    run = subprocess.run(["build/pytorch"], input=raw, check=True, capture_output=True, timeout=60)
    got = np.load(io.BytesIO(run.stdout))
    names = [n for n in want.files if n.split("/")[1].startswith(RESULTS)]
    assert len(names) > 80 and sorted(got.files) == sorted(f"{kind}/{n}" for kind in LIMITS for n in names)
    worst = dict.fromkeys(LIMITS, (0.0, ""))
    for kind, limit in LIMITS.items():
        for name in names:
            x, y = got[f"{kind}/{name}"], want[name]
            assert x.shape == y.shape and np.isfinite(x).all(), (kind, name, x.shape, y.shape)
            error = float(np.abs(x - y).max() / max(1.0, np.abs(y).max()))
            worst[kind] = max(worst[kind], (error, name))
            assert error <= limit, (kind, name, error)
    print(f"pytorch: {len(names)} arrays agree with PyTorch in both types; "
          + ", ".join(f"{kind} {error:.1e} in {name}" for kind, (error, name) in worst.items()))


if __name__ == "__main__":
    main()
