"""Compare convolution and its derivatives with NumPy sums over sliding windows.

The values are an einsum over `sliding_window_view` of the padded images. The slope for the
filters is another einsum over the same windows. The slope for the images adds one weight of
the filter at a time to the padded images and then cuts the padding off. The second derivatives
are the same three sums with other arrays. Whole numbers must agree exactly, and other values
relative to the same sum over absolute values. NumPy computes in f64 for both element types.
"""

import io
import subprocess

import numpy as np

LIMITS = {np.dtype("f8"): 1e-12, np.dtype("f4"): 1e-5}


def arrays(raw):
    while raw:
        size = int.from_bytes(raw[:8], "little")
        yield np.load(io.BytesIO(raw[8:8 + size]))
        raw = raw[8 + size:]


def windows(x, rows, cols, stride, padding):
    wide = np.pad(x, [(0, 0), (0, 0), (padding, padding), (padding, padding)])
    return np.lib.stride_tricks.sliding_window_view(wide, (rows, cols), axis=(2, 3))[:, :, ::stride, ::stride]


def values(x, f, stride, padding):
    return np.einsum("nchwrk,ocrk->nohw", windows(x, *f.shape[2:], stride, padding), f)


def for_filters(x, w, shape, stride, padding):
    return np.einsum("nchwrk,nohw->ocrk", windows(x, *shape[2:], stride, padding), w)


def for_images(f, w, shape, stride, padding):
    batch, channels, height, width = shape
    wide = np.zeros((batch, channels, height + 2 * padding, width + 2 * padding))
    down, across = w.shape[2:]
    for r in range(f.shape[2]):
        for k in range(f.shape[3]):
            # In the order of the library, NumPy rounds the same way and every f64 bit agrees. Add the outputs from the last.
            part = np.einsum("oc,nohw->nchw", f[::-1, :, r, k], w[:, ::-1])
            wide[:, :, r:r + down * stride:stride, k:k + across * stride:stride] += part
    return wide[:, :, padding:padding + height, padding:padding + width]


def main():
    out = arrays(subprocess.run(["build/images"], check=True, capture_output=True).stdout)
    worst, exact, count = {}, 0, 0
    for plan in out:
        stride, padding, whole = map(int, plan)
        raw = [next(out) for _ in range(12)]
        x, f, y, w, dx, df, u, v, *second = (a.astype("f8") for a in raw)
        assert len({a.dtype for a in raw}) == 1
        kind = raw[0].dtype
        at = (stride, padding)
        checks = [
            ("values", y, values, (x, f)),
            ("slope for images", dx, for_images, (f, w, x.shape)),
            ("slope for filters", df, for_filters, (x, w, f.shape)),
            ("second derivative", second[0], for_filters, (u, w, f.shape)),
            ("second derivative", second[1], values, (u, f)),
            ("second derivative", second[2], for_images, (v, w, x.shape)),
            ("second derivative", second[3], values, (x, v)),
        ]
        for name, got, rule, given in checks:
            want = rule(*given, *at)
            assert got.shape == want.shape, (name, got.shape, want.shape)
            count += 1
            if whole:
                np.testing.assert_array_equal(got, want, err_msg=name)
                exact += 1
                continue
            size = rule(*(np.abs(a) if isinstance(a, np.ndarray) else a for a in given), *at)
            gap = np.abs(got - want)
            assert not gap[size == 0].any(), name
            error = np.max(gap[size > 0] / size[size > 0], initial=0)
            worst[name, kind] = max(worst.get((name, kind), 0), error)
            assert error <= LIMITS[kind], (name, kind, x.shape, f.shape, at, error)
    assert count == 7 * 308 and exact == count // 2
    print(f"images: {exact} arrays of whole numbers equal NumPy and {count - exact} others agree; "
          + ", ".join(f"{name} {kind} {error:.1e}" for (name, kind), error in worst.items()))


if __name__ == "__main__":
    main()
