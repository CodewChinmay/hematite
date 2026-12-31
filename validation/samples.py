"""Compare interpolation, convolution, weighted averages and the trapezoid rule with NumPy.

NumPy gets the values in f64, also for f32 arrays, because Hematite computes those in f64 and rounds once. Results may
differ by a few units in the last place of the sum of the absolute terms.
"""

import io
import subprocess

import numpy as np

CASES = 80


def npy(x):
    out = io.BytesIO()
    np.save(out, x)
    raw = out.getvalue()
    return len(raw).to_bytes(8, "little") + raw


def arrays(raw):
    while raw:
        size = int.from_bytes(raw[:8], "little")
        yield np.load(io.BytesIO(raw[8:8 + size]))
        raw = raw[8 + size:]


def odd(rng, x):
    """Put NaN and infinities among the values."""
    where = rng.random(x.shape) < 0.05
    x[where] = rng.choice([np.nan, np.inf, -np.inf], where.sum())
    return x


def main():
    rng = np.random.default_rng(160)
    cases = []
    for case in range(CASES):
        for kind in ("f8", "f4"):
            special = case % 4 == 3
            a, b = (rng.normal(size=rng.integers(1, 300 if case % 5 == 4 else 40)) for _ in range(2))
            known = rng.integers(1, 60)
            positions = np.cumsum(rng.random(known) + 0.01) - 5
            values = rng.normal(size=known)
            x = rng.uniform(positions[0] - 1, positions[-1] + 1, tuple(rng.integers(1, 40, 2)))
            table = rng.normal(size=rng.integers(1, 80, 2)) + (case % 3) * 100
            weights = rng.random(table.shape) + 0.01
            lines = [rng.random(n) + 0.01 for n in table.shape]
            if special:
                a, b, values, x, table = (odd(rng, y) for y in (a, b, values, x, table))
            cases.append([np.ascontiguousarray(y, dtype=kind) for y in (a, b, x, positions, values, table, weights, *lines)])

    def sent(c):
        """The same values in another layout. The program turns them back."""
        return [c[0][::-1], c[1][::-1], c[2].T, c[3][::-1], c[4][::-1], c[5].T, c[6].T, c[7][::-1], c[8][::-1]]

    raw = b"".join(npy(np.ascontiguousarray(x)) for c in cases for x in sent(c))
    out = arrays(subprocess.run(["build/samples-check"], check=True, capture_output=True, input=raw).stdout)
    worst = {}

    def near(name, kind, want, size):
        """`size` is the sum of the absolute terms, in the units of the result."""
        got = next(out)
        want = np.asarray(want)
        assert got.dtype == kind and got.shape == want.shape, (name, got.shape, want.shape)
        finite = np.isfinite(want)
        np.testing.assert_array_equal(got[~finite], want[~finite].astype(kind))
        if finite.any():
            size = np.broadcast_to(size, want.shape)[finite]
            # One rounding to the element type, and the rounding errors of a sum in f64.
            unit = np.spacing(np.abs(want[finite]).astype(kind)) / 2 + size * 2.0 ** -52
            error = float((np.abs(got[finite].astype("f8") - want[finite]) / unit).max())
            worst[name] = max(worst.get(name, 0), error)

    with np.errstate(all="ignore"):
        for c in cases:
            kind = c[0].dtype
            a, b, x, positions, values, table, weights, *lines = (y.astype("f8") for y in c)
            for mode in ("full", "same", "valid"):
                for name, call in (("convolve", np.convolve), ("correlate", np.correlate)):
                    near(name, kind, call(a, b, mode), call(np.abs(a), np.abs(b), mode))
            want = np.interp(x, positions, values)
            if len(positions) == 1:
                # NumPy ignores a NaN here.
                want[np.isnan(x)] = np.nan
            size = np.nan_to_num(np.abs(values), posinf=0)
            right = np.clip(np.searchsorted(positions, x), 0, len(values) - 1)
            near("interp", kind, want, size[right] + size[np.maximum(right, 1) - 1])
            step = float(kind.type(0.3))
            near("average", kind, np.average(table, weights=weights), np.average(np.abs(table), weights=weights))
            for axis in (0, 1):
                line = lines[axis]
                near("average", kind, np.average(table, axis, line), np.average(np.abs(table), axis, line))
                near("average", kind, np.average(table, axis, weights, keepdims=True), np.average(np.abs(table), axis, weights, keepdims=True))
                size = np.abs(table).sum(axis) * 2
                near("trapezoid", kind, np.trapezoid(table, dx=step, axis=axis), size)
                near("trapezoid", kind, np.expand_dims(np.trapezoid(table, line, axis=axis), axis), np.expand_dims(size, axis))
                near("trapezoid", kind, np.trapezoid(table, weights, axis=axis), size)
    assert next(out, None) is None
    # For ordinary values the bound grows with the number of terms, but the errors of single steps mostly cancel.
    assert max(worst.values()) <= 8, worst
    print(f"samples: {len(cases)} cases agree with NumPy; largest differences in units of rounding: " + ", ".join(f"{k} {v:.2f}" for k, v in worst.items()))


if __name__ == "__main__":
    main()
