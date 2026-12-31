"""Compare unique values, set operations and histograms with NumPy.

Sets must be equal, except that NumPy may return either zero where Hematite returns +0. Edges of a histogram may differ in the
last digits, so NumPy counts again with the edges that Hematite returned, and those counts must be equal.
"""

import io
import subprocess

import numpy as np

CASES = 60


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


def values(rng, shape, kind, case):
    """Many ties, normal values or random bits, some with NaN, infinities and both zeros."""
    if case % 3 == 0:
        x = rng.integers(-20, 20, shape) / 8
    elif case % 3 == 1:
        x = rng.normal(size=shape)
    else:
        whole = {"f8": "u8", "f4": "u4"}[kind]
        x = rng.integers(0, 2 ** (8 * int(kind[1])), shape, dtype=whole).view(kind)
    x = np.array(x, dtype=kind)
    if case % 2:
        odd = rng.random(shape) < 0.1
        x[odd] = rng.choice(np.array([np.nan, np.inf, -np.inf, 0.0, -0.0], dtype=kind), odd.sum())
    return x


def main():
    rng = np.random.default_rng(142)
    cases = []
    for case in range(CASES):
        for kind in ("f8", "f4"):
            top = 2000 if case % 10 == 9 else 30
            a = values(rng, tuple(rng.integers(0, 40, 2)) if case % 10 else (0, 3), kind, case)
            b = values(rng, tuple(rng.integers(0, top, 1)), kind, case)
            edges = np.sort(rng.integers(-24, 24, rng.integers(2, 12)) / 8).astype(kind)
            edges[-1] = edges[0] + 3 if edges[0] == edges[-1] else edges[-1]
            cases.append((a, b, edges))
    raw = b"".join(npy(x) for case in cases for x in case)
    out = arrays(subprocess.run(["build/sets-check"], check=True, capture_output=True, input=raw).stdout)

    def same(want):
        got = next(out)
        assert got.dtype == want.dtype or want.dtype.kind in "ib", (got.dtype, want.dtype)
        np.testing.assert_array_equal(got, want)
        assert not np.signbit(got[got == 0]).any()

    worst = {}

    def histogram(x, bins, span):
        counts, edges = next(out), next(out)
        want = np.histogram(x, bins, span)[1]
        assert edges.dtype == x.dtype and edges.shape == want.shape
        assert edges[0] == want[0] and edges[-1] == want[-1]
        np.testing.assert_array_equal(counts, np.histogram(x, edges)[0])
        size = np.spacing(np.abs(want).max().astype(x.dtype))
        worst[x.dtype.name] = max(worst.get(x.dtype.name, 0), float(np.abs(edges.astype("f8") - want).max() / size))

    for x, b, edges in cases:
        a = x.T
        same(np.unique(a))
        unique, counts = np.unique(a, return_counts=True)
        same(unique)
        same(counts)
        same(np.intersect1d(a, b))
        same(np.union1d(a, b))
        same(np.setdiff1d(a, b))
        same(np.isin(a, b))
        for bins in (1, 10, 37):
            histogram(a, bins, (edges[0], edges[-1]))
        got = next(out)
        np.testing.assert_array_equal(got, np.histogram(a, edges)[0])
        np.testing.assert_array_equal(next(out), edges)
        kept = a[np.isfinite(a)]
        with np.errstate(over="ignore", invalid="ignore"):
            wide = kept.size and not np.isfinite(kept.max() - kept.min())
        if wide:
            # NumPy refuses a range that is wider than the largest number.
            counts, edges = next(out), next(out)
            assert np.isfinite(edges).all() and counts.sum() == kept.size
            np.testing.assert_array_equal(counts, np.histogram(kept, edges)[0])
        else:
            histogram(kept, 10, None)
    assert next(out, None) is None
    # Both round the edges, in different orders.
    assert max(worst.values()) <= 4, worst
    print(f"sets: {len(cases)} pairs of arrays agree with NumPy; largest difference between edges, in last places of the largest: {worst}")


if __name__ == "__main__":
    main()
