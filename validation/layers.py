"""Compare layer normalization and dropout with closed formulas in NumPy.

For one group of n elements let r = sqrt(variance + epsilon), y = (x - mean(x)) / r, and for weights w and v
P = mean(w y), Q = mean(v y) and C = mean(v w) - mean(v) mean(w). The slope of sum(w y) for x is
(w - mean(w) - P y) / r, and the slope of sum(v slope) is
-(C y + P (v - mean(v)) + Q (w - mean(w)) - 3 P Q y) / r^2.
NumPy works in f64 for both types. Errors are relative to the sum of the absolute terms.
"""

import io
import subprocess

import numpy as np

SPREADS = 4
SHAPES = 6
EPSILONS = (1e-5, 0.1)
RATES = (0.0, 0.25, 0.9)
LIMITS = {np.dtype("f8"): 1e-12, np.dtype("f4"): 1e-5}


def arrays(raw):
    while raw:
        size = int.from_bytes(raw[:8], "little")
        yield np.load(io.BytesIO(raw[8:8 + size]))
        raw = raw[8 + size:]


def judge(got, want, size, worst, name):
    assert got.shape == want.shape, (name, got.shape, want.shape)
    assert np.isfinite(got).all(), name
    # A term this small is zero for the formula too.
    error = float(np.max(np.abs(got.astype("f8") - want) / np.maximum(size, 1e-300)))
    worst[name, got.dtype] = max(worst.get((name, got.dtype), 0), error)
    assert error <= LIMITS[got.dtype], (name, got.dtype, got.shape, error)


def mean(x):
    return x.mean(axis=-1, keepdims=True)


def norms(x, w, v, epsilon):
    """The value and both slopes for groups in the last axis, each with the sum of its absolute terms."""
    d = x - mean(x)
    d = d - mean(d)
    r = np.sqrt(mean(d * d) + epsilon)
    y = d / r
    p, q = mean(w * y), mean(v * y)
    c = mean(v * w) - mean(v) * mean(w)
    slope = (w - mean(w) - p * y) / r
    bend = -(c * y + p * (v - mean(v)) + q * (w - mean(w)) - 3 * p * q * y) / r**2
    wants = y, slope, bend
    x, y, w, v = abs(x), abs(y), abs(w), abs(v)
    p, q = mean(w * y), mean(v * y)
    c = mean(v * w) + mean(v) * mean(w)
    sizes = ((x + mean(x)) / r, (w + mean(w) + p * y) / r,
             (c * y + p * (v + mean(v)) + q * (w + mean(w)) + 3 * p * q * y) / r**2)
    return sizes, wants


def main():
    out = arrays(subprocess.run(["build/layers"], check=True, capture_output=True).stdout)
    worst = {}
    groups = 0
    for case in range(2 * SPREADS * SHAPES):
        x = next(out)
        assert x.dtype == (np.float32 if case % 2 else np.float64)
        for axes in range(1, x.ndim + 1):
            lead = x.shape[:x.ndim - axes] + (-1,)
            for epsilon in EPSILONS:
                y, w, slope, v, bend = (a.reshape(lead) for a in shaped(out, x.shape))
                sizes, wants = norms(*(a.reshape(lead).astype("f8") for a in (x, w, v)), epsilon)
                for name, got, want, size in zip(("value", "slope", "second derivative"), (y, slope, bend), wants, sizes):
                    judge(got, want, size, worst, name)
                groups += y.size // y.shape[-1]
        for rate in RATES:
            y, w, slope, v, bend = shaped(out, x.shape)
            tight = 4 * np.finfo(x.dtype).eps
            kept = y != 0
            assert kept.all() or rate > 0
            scale = np.where(kept, 1 / (1 - rate), 0)
            # The slopes belong to the sum of w y^2. Dropped elements must be exactly zero.
            for got, want in ((y, x * scale), (slope, 2.0 * w * x * scale**2), (bend, 2.0 * w * v * scale**2)):
                assert not got[~kept].any()
                np.testing.assert_allclose(got, want, rtol=2 * tight, atol=0)
    assert next(out, None) is None
    print(f"layers: {groups} groups and {2 * SPREADS * SHAPES * len(RATES)} dropout cases agree with NumPy; "
          + ", ".join(f"{name} {dtype} {error:.1e}" for (name, dtype), error in worst.items()))


def shaped(out, shape):
    """The next five arrays, which all have the shape of the input."""
    five = [next(out) for _ in range(5)]
    assert all(a.shape == shape for a in five)
    return five


if __name__ == "__main__":
    main()
