"""Compare log-softmax, cross-entropy and relu with 50-digit decimal arithmetic.

The values follow the definition, log(exp(x) / sum(exp(x))), without any shift. The slopes
come from closed formulas for one group with probabilities p, weights w and W = sum(w):
w - p W for sum(w log_softmax(x)), and -W (p v - p sum(p v)) for the slope of sum(v slope).
Cross-entropy is the case where w is -1 / rows at the class and zero elsewhere.
Slopes are judged relative to the sum of the absolute terms.
"""

from decimal import Decimal as D, localcontext
import io
import subprocess

import numpy as np

SCALES = (0.1, 1, 10, 1000)
SHAPES = 5
VALUES = {np.dtype("f8"): 1e-14, np.dtype("f4"): 1.2e-7}
SLOPES = {np.dtype("f8"): 1e-12, np.dtype("f4"): 1e-5}


def arrays(raw):
    while raw:
        size = int.from_bytes(raw[:8], "little")
        yield np.load(io.BytesIO(raw[8:8 + size]))
        raw = raw[8 + size:]


def decimals(x):
    out = np.empty(x.shape, dtype=object)
    for at in np.ndindex(x.shape):
        out[at] = D(float(x[at]))
    return out


def judge(got, want, size, limits, worst, name):
    assert got.shape == want.shape, (name, got.shape, want.shape)
    for at in np.ndindex(got.shape):
        gap = abs(D(float(got[at])) - want[at])
        error = float(gap / size[at]) if size[at] else (0.0 if gap == 0 else float("inf"))
        key = (name, got.dtype)
        worst[key] = max(worst.get(key, 0), error)
        assert error <= limits[got.dtype], (name, got.dtype, at, error, got[at], want[at])


def group(x, w, v):
    """Log-softmax of one group, then both slopes with the sums of their absolute terms."""
    powers = [D(t).exp() for t in x]
    total = sum(powers)
    p = np.array([e / total for e in powers], dtype=object)
    logs = np.array([t - total.ln() for t in x], dtype=object)
    weight, mixed = sum(w), sum(p * v)
    slope, bend = w - p * weight, -weight * (p * v - p * mixed)
    sizes = abs(w) + p * sum(abs(w)), sum(abs(w)) * (p * abs(v) + p * sum(p * abs(v)))
    return logs, slope, bend, *sizes


def lines(x, w, v):
    """`group` for each row, as five matrices."""
    rows = [group(*row) for row in zip(decimals(x), w, decimals(v))]
    return [np.stack([row[k] for row in rows]) for k in range(5)]


def slopes(got, bend, want, worst, name):
    # Terms this small can underflow.
    least = D("1e-30")
    judge(got, want[1], np.maximum(want[3], least), SLOPES, worst, name + " slope")
    judge(bend, want[2], np.maximum(want[4], least), SLOPES, worst, name + " second derivative")


def main():
    out = arrays(subprocess.run(["build/scores"], check=True, capture_output=True).stdout)
    worst = {}
    for scale in SCALES:
        for case in range(2 * SHAPES):
            x = next(out)
            assert x.dtype == (np.float32 if case % 2 else np.float64)
            # A relative limit for ordinary scores, down to the rounding of the decimals themselves. Large scores also
            # allow an absolute error of the same size.
            floor = D("1e-30") if scale <= 10 else D(1)
            for axis in range(2):
                logs, w, got, v, bend = (np.moveaxis(next(out), axis, -1) for _ in range(5))
                want = lines(np.moveaxis(x, axis, -1), decimals(w), v)
                judge(logs, want[0], np.maximum(abs(want[0]), floor), VALUES, worst, "log_softmax")
                slopes(got, bend, want, worst, "log_softmax")
            classes, loss, w, got, v, bend = (next(out) for _ in range(6))
            rows = len(x)
            picks = (np.arange(rows), classes.astype(int))
            hot = np.full(x.shape, D(0), dtype=object)
            hot[picks] = -D(float(w)) / rows
            want = lines(x, hot, v)
            mean = np.array(-sum(want[0][picks]) / rows, dtype=object)
            judge(loss, mean, np.array(max(abs(mean[()]), floor), dtype=object), VALUES, worst, "cross_entropy")
            slopes(got, bend, want, worst, "cross_entropy")
            z, kept = next(out), next(out)
            np.testing.assert_array_equal(kept, np.maximum(z, 0), strict=True)
            w, got, v, bend = (next(out) for _ in range(4))
            np.testing.assert_array_equal(got, np.where(z > 0, w, 0), strict=True)
            assert not bend.any()
            w, got, v, bend = (next(out) for _ in range(4))
            np.testing.assert_allclose(got, np.where(z > 0, 2 * z * w, 0), rtol=1e-15 if x.dtype == np.float64 else 1e-6)
            np.testing.assert_allclose(bend, np.where(z > 0, 2 * w * v, 0), rtol=1e-15 if x.dtype == np.float64 else 1e-6)
    assert next(out, None) is None
    print(f"scores: {len(SCALES) * SHAPES} matrices in each type agree with 50-digit decimals and NumPy; "
          + ", ".join(f"{name} {dtype} {error:.1e}" for (name, dtype), error in worst.items()))


if __name__ == "__main__":
    with localcontext() as context:
        context.prec = 50
        main()
