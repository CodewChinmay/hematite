"""Compare f32 results with exact arithmetic rounded once, and with NumPy.

Arithmetic must match NumPy bit for bit. Sums, means, variances and covariances
are compared with exact fractions. Math functions are compared with NumPy's f64
functions rounded once. Limits are in units in the last place (ulp) of f32.
"""

from fractions import Fraction
import io
import math
import subprocess

import numpy as np

F = np.float32
LIMIT = 1


def probe(x):
    out = io.BytesIO()
    np.save(out, x)
    raw = subprocess.run(["build/single"], check=True, capture_output=True, input=out.getvalue()).stdout
    while raw:
        size = int.from_bytes(raw[:8], "little")
        yield np.load(io.BytesIO(raw[8:8 + size]))
        raw = raw[8 + size:]


def nearest(q):
    """Round a fraction to f32 once. Rounding through f64 can be wrong near ties."""
    x = F(float(q))
    near = [np.nextafter(x, F(-np.inf)), x, np.nextafter(x, F(np.inf))]
    return min((y for y in near if np.isfinite(y)), key=lambda y: abs(Fraction(float(y)) - q))


def ulps(got, want):
    assert got.dtype == F and got.shape == want.shape, (got.dtype, got.shape, want.shape)
    assert np.array_equal(np.isfinite(got), np.isfinite(want))
    ok = np.isfinite(want)
    if not ok.any():
        return 0.0
    a, b = got[ok].astype(np.float64), want[ok].astype(np.float64)
    return float(np.max(np.abs(a - b) / np.spacing(np.abs(want[ok])).astype(np.float64)))


def exact(rows):
    """Exact sum, mean, sample variance, its root, and running sums of each row."""
    out = [[], [], [], [], []]
    for row in rows:
        q = [Fraction(float(v)) for v in row]
        total = sum(q)
        mean = total / len(q)
        var = sum((v - mean) ** 2 for v in q) / (len(q) - 1)
        out[0].append(nearest(total))
        out[1].append(nearest(mean))
        out[2].append(nearest(var))
        # 200 fractional bits make the root exact enough to round once.
        scale = 1 << 200
        out[3].append(nearest(Fraction(math.isqrt(var.numerator * scale * scale // var.denominator), scale)))
        running, part = [], Fraction(0)
        for v in q:
            part += v
            running.append(nearest(part))
        out[4].append(running)
    return [np.array(v, dtype=F) for v in out]


def main():
    rng = np.random.default_rng(20261230)
    worst, count = {}, 0

    def record(name, error):
        worst[name] = max(worst.get(name, 0.0), error)

    for m, n, spread, offset in ((2, 2, 0, 0), (9, 13, 0, 0), (40, 7, 3, 0), (31, 33, 1, 1000), (64, 17, 2, -5), (200, 8, 0, 1e6)):
        x = (rng.standard_normal((m, n)) * np.exp(rng.uniform(-spread, spread, (m, n))) + offset).astype(F)
        results = probe(x)
        with np.errstate(all="ignore"):
            y = x[::-1]
            for want in (x + y, x - y, x * y, x / y, np.maximum(x, y), np.minimum(x, y)):
                got = next(results)
                assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), "arithmetic bits"
            wide, size = x.astype(np.float64), np.abs(x.astype(np.float64))
            power = float(F(1.7))
            for name, want in (("sqrt", np.sqrt(size)), ("exp", np.exp(wide)), ("expm1", np.expm1(wide)),
                               ("log", np.log(size)), ("log1p", np.log1p(size)), ("sin", np.sin(wide)),
                               ("cos", np.cos(wide)), ("tan", np.tan(wide)), ("tanh", np.tanh(wide)),
                               ("sinh", np.sinh(wide)), ("cosh", np.cosh(wide)),
                               ("asin", np.arcsin(wide)), ("acos", np.arccos(wide)),
                               ("atan", np.arctan(wide)), ("pow", size ** power)):
                record(name, ulps(next(results), want.astype(F)))
        for axis in (0, 1):
            rows = x.T if axis == 0 else x
            total, mean, var, sd, running = exact(rows)
            for name, want in (("sum", total), ("mean", mean), ("variance", var), ("stddev", sd),
                               ("cumsum", running.T if axis == 0 else running)):
                record(name, ulps(next(results), want))
        total, mean, var, sd, _ = exact([x.ravel()])
        record("whole sum", ulps(next(results), total.reshape(())))
        record("whole mean", ulps(next(results), mean.reshape(())))
        record("whole variance", ulps(next(results), var.reshape(())))
        record("whole stddev", ulps(next(results), sd.reshape(())))
        q = [[Fraction(float(v)) for v in column] for column in x.T]
        centered = [[v - sum(c) / m for v in c] for c in q]
        want = np.array([[nearest(sum(a * b for a, b in zip(r, s)) / (m - 1)) for s in centered] for r in centered], dtype=F)
        # A covariance can cancel, so measure it against the two spreads.
        got = next(results)
        sd = np.sqrt(np.diag(want).astype(np.float64))
        record("covariance", float(np.max(np.abs(got.astype(np.float64) - want) / (np.outer(sd, sd) * np.finfo(F).eps))))
        assert next(results, None) is None
        count += 1
    print("f32, worst error in ulp:", ", ".join(f"{k} {v:g}" for k, v in worst.items()))
    print(f"f32: {count} matrices passed, limit {LIMIT} ulp, arithmetic bit for bit")
    assert max(worst.values()) <= LIMIT


if __name__ == "__main__":
    main()
