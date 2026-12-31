"""Compare reductions and quantiles that skip NaN, products, and masks along an axis with NumPy.

NumPy computes in f64 for both types. Extremes, quantiles, masks and counts must be equal. A quantile is left out where NumPy gives
NaN because of an infinity in the group. Sums, means, spreads and products may differ by the
rounding error of a plain sum or product, and f32 results by one rounding to f32 more.
"""

import io
import subprocess
import warnings

import numpy as np

CASES = 60
FRACTIONS = (0, 0.3, 0.5, 1)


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
    """Ties, normal values or values near one, with few or many NaN, and infinities in some cases."""
    x = [rng.integers(-3, 4, shape) / 2, rng.normal(size=shape), rng.choice([-1, 1], shape) * rng.uniform(0.8, 1.25, shape)][case % 3]
    x = np.array(x, dtype=kind)
    x[rng.random(shape) < [0, 0.02, 0.5, 0.95][case % 4]] = np.nan
    if case % 5 == 0:
        x[rng.random(shape) < 0.01] = rng.choice([np.inf, -np.inf])
    return x


def main():
    rng = np.random.default_rng(153)
    cases = []
    for case in range(CASES):
        for kind in ("f8", "f4"):
            cases.append(values(rng, (rng.integers(2, 6), rng.integers(2, 60), rng.integers(2, 60)), kind, case))
    raw = b"".join(npy(x) for x in cases)
    out = arrays(subprocess.run(["build/nan-check"], check=True, capture_output=True, input=raw).stdout)
    compared = 0

    def same(want, slack, skip=False):
        nonlocal compared
        got = next(out)
        assert got.shape == np.shape(want), (got.shape, np.shape(want))
        if got.dtype == np.float32:
            want = np.float32(want)
            slack = slack + np.spacing(np.abs(want))
        equal = (got == want) | (np.isnan(got) & np.isnan(want))
        assert np.all(equal | skip | (np.abs(got - want) <= slack)), (got, want)
        compared += got.size - np.count_nonzero(skip)

    def quantiles(wanted, x, axis):
        unsure = np.isinf(x).any(axis)
        for want in wanted:
            # Zero slack, or any difference where NumPy gives up.
            same(want, 0, unsure & np.isnan(want))

    np.seterr(all="ignore")
    warnings.simplefilter("ignore")
    for case in cases:
        x = case[::-1].swapaxes(1, 2).astype("f8")
        for axis in (None, 0, 1, 2):
            size = x.size if axis is None else x.shape[axis]
            unit = size * 2.0 ** -52
            finite = np.where(np.isfinite(x), x, 0)
            same(np.nansum(x, axis), unit * np.abs(finite).sum(axis))
            same(np.nanmean(x, axis), unit * np.abs(finite).max(axis))
            same(np.nanmin(x, axis), 0)
            same(np.nanmax(x, axis), 0)
            for ddof in (0, 1):
                spread = np.nanvar(x, axis, ddof=ddof)
                same(spread, 4 * unit * (finite ** 2).max(axis))
                # The root of a tiny rounding error is not tiny.
                same(np.sqrt(spread), np.where(spread > 1e-20, 4 * unit * (finite ** 2).max(axis) / np.sqrt(spread), 1e-7))
            product = np.prod(x, axis)
            same(product, unit * np.abs(product))
            if axis is None:
                quantiles(np.nanmedian(x)[None], x, axis)
            quantiles(np.nanquantile(x, FRACTIONS, axis), x, axis)
            if axis is not None:
                nan = np.isnan(x)
                same(nan.any(axis), 0)
                same(nan.all(axis), 0)
                same(np.count_nonzero(nan, axis), 0)
    assert next(out, None) is None
    print(f"nan: {compared} results for {len(cases)} arrays agree with NumPy")


if __name__ == "__main__":
    main()
