"""Compare convolution, pooling and their derivatives with NumPy sums over sliding windows.

The values are an einsum over `sliding_window_view` of the padded images. The slope for the
filters is another einsum over the same windows. The slope for the images adds one weight of
the filter at a time to the padded images and then cuts the padding off. The second derivatives
are the same three sums with other arrays. Whole numbers must agree exactly, and other values
relative to the same sum over absolute values. NumPy computes in f64 for both element types.

Pools use the same windows. Maxima and their slopes must agree exactly, except where the slopes of
several windows are added. The mean of a window is its exact sum from `math.fsum`, rounded and then
divided, and the error is relative to the mean itself.
"""

import io
import math
import subprocess

import numpy as np

LIMITS = {np.dtype("f8"): 1e-12, np.dtype("f4"): 1e-5}


def arrays(raw):
    # Move a position, because cutting off the front would copy the rest for every array.
    at = 0
    while at < len(raw):
        size = int.from_bytes(raw[at:at + 8], "little")
        yield np.load(io.BytesIO(raw[at + 8:at + 8 + size]))
        at += 8 + size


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


def squares(x, size, stride):
    wide = windows(x, size, size, stride, 0)
    return wide.reshape(*wide.shape[:4], size * size)


def spread(parts, shape, size, stride):
    """Add the parts of every square to the pixels they came from."""
    out = np.zeros(shape)
    down, across = parts.shape[2:4]
    for k in range(size * size):
        r, c = divmod(k, size)
        out[:, :, r:r + down * stride:stride, c:c + across * stride:stride] += parts[..., k]
    return out


def mean(x):
    flat = [math.fsum(row) / x.shape[-1] for row in x.reshape(-1, x.shape[-1]).tolist()]
    return np.array(flat).reshape(x.shape[:-1])


def compare_pools(plan, out, worst):
    size, stride, whole, _ = map(int, plan)
    raw = [next(out) for _ in range(13)]
    kind = raw[0].dtype
    assert {a.dtype for a in raw} == {kind}
    x, *rest = (a.astype("f8") for a in raw)
    pixels = squares(x, size, stride)
    # The first of equal maxima, or the first NaN.
    chosen = np.eye(size * size)[pixels.argmax(-1)] if pixels.size else np.zeros(pixels.shape)

    def check(name, got, want, scale, limit):
        assert got.shape == want.shape, (name, got.shape, want.shape)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), err_msg=name)
        gap = np.abs(got - want)[~np.isnan(want)]
        scale = scale[~np.isnan(want)]
        assert not gap[scale == 0].any(), name
        error = np.max(gap[scale > 0] / scale[scale > 0], initial=0)
        worst[name, kind] = max(worst.get((name, kind), 0), error)
        assert error <= limit, (name, kind, x.shape, size, stride, error)

    exact = 0
    for name, share in ("max pool", chosen), ("mean pool", np.full(pixels.shape, 1 / size ** 2)):
        y, made, w, dx, u, second = rest[:6]
        rest = rest[6:]
        np.testing.assert_array_equal(y, made, err_msg=name)
        slope = spread(share * w[..., None], x.shape, size, stride)
        reach = spread(share * np.abs(w)[..., None], x.shape, size, stride)
        if name == "max pool":
            np.testing.assert_array_equal(y, pixels.max(-1), err_msg=name)
            np.testing.assert_array_equal(second, (squares(u, size, stride) * chosen).sum(-1), err_msg=name)
            exact += 2
        else:
            want = mean(pixels)
            check("mean pool", y, want, np.abs(want), 1e-14 if kind == "f8" else 1e-5)
            want = mean(squares(u, size, stride))
            check("mean pool second derivative", second, want, np.abs(want), LIMITS[kind])
        if name == "max pool" and (whole or stride >= size):
            np.testing.assert_array_equal(dx, slope, err_msg=name)
            exact += 1
        else:
            check(name + " slope", dx, slope, reach, LIMITS[kind])
    return exact


def main():
    out = arrays(subprocess.run(["build/images"], check=True, capture_output=True).stdout)
    worst, exact, count = {}, 0, 0
    pool_worst, pool_exact, pools = {}, 0, 0
    for plan in out:
        if len(plan) == 4:
            pool_exact += compare_pools(plan, out, pool_worst)
            pools += 1
            continue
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
    assert pools == 304
    print(f"pools: {pools} images in both kinds of pool, {pool_exact} arrays equal NumPy and the others agree; "
          + ", ".join(f"{name} {kind} {error:.1e}" for (name, kind), error in pool_worst.items()))


if __name__ == "__main__":
    main()
