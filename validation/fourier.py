"""Compare Fourier transforms with NumPy and with sums in whole numbers of 200 bits.

An error is the largest difference in one line, divided by the root of the summed squares of that line. It is printed as a
multiple of the rounding error of the type, 2^-53 or 2^-24. In f64 the limit is 2 * (2 + log2(n)) against the exact sums, and
twice that against NumPy, which has errors of its own that depend on the processor. In f32 the limit is 4.

These limits hold for normal values. A pure tone puts everything into one number, which is root(n) times larger, and so is its
rounding error. There the limit is that factor times 2 + log2(n) in f64, and times 2 in f32, which is what docs/API.md states.
"""

import io
import math
import subprocess

import numpy as np

UNIT = {"f8": 2.0 ** -53, "f4": 2.0 ** -24}
BITS = 200
PI = 31415926535897932384626433832795028841971693993751058209749445923078164062862089986280 * (1 << BITS) // 10 ** 85


def npy(x):
    out = io.BytesIO()
    np.save(out, x)
    raw = out.getvalue()
    return len(raw).to_bytes(8, "little") + raw


def arrays(raw):
    at = 0
    while at < len(raw):
        size = int.from_bytes(raw[at:at + 8], "little")
        yield np.load(io.BytesIO(raw[at + 8:at + 8 + size]))
        at += 8 + size


def exact_root(j, n):
    """cos and -sin of 2 pi j / n, times 2^200."""
    x = 2 * PI * j // n
    parts, term, k = [0, 0, 0, 0], 1 << BITS, 0
    while term:
        parts[k % 4] += term
        k += 1
        term = (term * x >> BITS) // k
    return parts[0] - parts[2], parts[3] - parts[1]


def exact_numbers(x, y, places):
    """Numbers `places` of the transform of x + iy, for values around 1. Each value becomes a whole number of 2^-80."""
    n = len(x)
    shift = 80
    re = [int(math.ldexp(v, shift)) for v in x.tolist()]
    im = [int(math.ldexp(v, shift)) for v in y.tolist()]
    c, s = exact_root(1, n)
    roots = [(1 << BITS, 0)]
    for _ in range(n - 1):
        a, b = roots[-1]
        roots.append((a * c - b * s >> BITS, a * s + b * c >> BITS))
    out = []
    for k in places:
        p = q = 0
        for j in range(n):
            a, b = roots[j * k % n]
            p += re[j] * a - im[j] * b
            q += re[j] * b + im[j] * a
        out.append(complex(math.ldexp(p >> BITS, -shift), math.ldexp(q >> BITS, -shift)))
    return np.array(out)


def error(got, want, size, unit):
    """The worst line of got - want, where size holds one number for each line."""
    gap = np.abs(got.astype("c16") - want).max(axis=-1)
    return float((gap / np.where(size > 0, size, 1)).max() / unit)


def main():
    rng = np.random.default_rng(159)
    cases = []
    lengths = [*range(1, 129), 211, 243, 256, 361, 500, 512, 625, 961, 997, 1000, 1009, 1024, 1155, 1369, 2018, 2310, 4096, 5040, 7919, 10007, 65536, 100000]
    for i, n in enumerate(lengths):
        axis = i % 3
        shape = [int(s) for s in rng.integers(1, 7 if n < 1000 else 3, 3)]
        shape[axis] = n
        cases.append((axis, tuple(shape)))
    exact = [1000, 1009, 1024, 1125]
    long = [1 << 20, 1000003]
    cases += [(0, (n,)) for n in exact + long]
    tones = [2, 3, 5, 18, 83, 101, 128, 211, 256, 1000, 1009, 1024]
    sent, raw = [], []
    for axis, shape in cases:
        # Sizes from 10^-6 to 10^6, one for each case.
        scale = 10.0 ** rng.integers(-6, 7) if len(shape) == 3 else 1.0
        for kind in ("f8", "f4"):
            x, y = ((scale * rng.normal(size=shape)).astype(kind) for _ in range(2))
            sent.append((axis, kind, x, y))
            raw += [npy(np.array([float(axis)])), npy(x), npy(y)]
    for i, n in enumerate(tones):
        # Every third one is a constant.
        angle = 2 * np.pi * ((n // 3 if i % 3 else 0) * np.arange(n) % n) / n
        for kind in ("f8", "f4"):
            x, y = np.cos(angle).astype(kind), np.sin(angle).astype(kind)
            sent.append((0, kind, x, y))
            raw += [npy(np.array([0.0])), npy(x), npy(y)]
    out = arrays(subprocess.run(["build/fourier-check"], check=True, capture_output=True, input=b"".join(raw)).stdout)

    worst, checked, short, pure = {}, {}, (0, 0), 0
    for i, (axis, kind, x, y) in enumerate(sent):
        n = x.shape[axis]
        tone = i >= len(sent) - 2 * len(tones)
        bound = 2 if tone and kind == "f4" else 4 if kind == "f4" else (1 if tone else 2) * (2 + math.log2(n))
        if tone:
            bound *= math.sqrt(n)
        unit = UNIT[kind]
        got = [next(out) for _ in range(9)]
        assert all(g.dtype == x.dtype for g in got)
        a, b = (np.moveaxis(v, axis, -1).astype("f8") for v in (x, y))
        z = a + 1j * b
        lines = [np.moveaxis(g, axis, -1) for g in got[:7]]
        size = np.sqrt((np.abs(z) ** 2).sum(axis=-1))
        half = z[..., :n // 2 + 1]
        real = np.sqrt((a ** 2).sum(axis=-1))
        # Every number but the first and, for even n, the last stands for two.
        few = 2 * np.sqrt((np.abs(half) ** 2).sum(axis=-1))
        results = {
            "rfft": (lines[0] + 1j * lines[1], np.fft.rfft(a), real),
            "fft": (lines[2] + 1j * lines[3], np.fft.fft(z), size),
            "ifft": (n * (lines[4].astype("f8") + 1j * lines[5]), n * np.fft.ifft(z), size),
            "irfft": (n * lines[6].astype("f8"), n * np.fft.irfft(half, n), few),
        }
        for name, (ours, theirs, by) in results.items():
            assert ours.shape == theirs.shape, (name, ours.shape, theirs.shape)
            e = error(ours, theirs, by, unit)
            assert e <= (bound if kind == "f4" else 2 * bound), (name, kind, n, e)
            if not tone:
                worst[name, kind] = max(worst.get((name, kind), 0), e)
        for g, want in ((got[7], np.fft.rfftfreq(n, 0.1)), (got[8], np.fft.fftfreq(n, 0.1))):
            np.testing.assert_allclose(g, want, rtol=4 * unit, atol=0)
        if n <= 256 and kind == "f8" and not tone:
            # The first line of every short length, all numbers.
            line = (0,) * (x.ndim - 1)
            true = exact_numbers(a[line], b[line], range(n))
            e = error((lines[2] + 1j * lines[3])[line], true, size[line], unit)
            assert e <= bound, (n, e)
            short = max(short, (e / (2 + math.log2(n)), n))
        if x.ndim == 1:
            places = range(n) if n < 2000 else [1, n // 3, n - 1]
            true = exact_numbers(a, b, places)
            ours = error((lines[2] + 1j * lines[3])[places], true, size, unit)
            theirs = error(np.fft.fft((x + 1j * y).astype(f"c{2 * x.itemsize}"))[places], true, size, unit)
            assert ours <= bound, (kind, n, ours)
            if tone:
                pure = max(pure, ours / bound)
            else:
                checked[n, kind] = (round(ours, 2), round(theirs, 2))
    assert next(out, None) is None
    print(f"fourier: {len(sent)} arrays agree with NumPy; largest differences: " + ", ".join(f"{a} {b} {e:.1f}" for (a, b), e in worst.items()))
    print(f"fourier: every length to 128, and 211, 243 and 256, against exact sums: at most {short[0]:.2f} times 2 + log2(n), at n = {short[1]}")
    print(f"fourier: {len(tones)} pure tones and constants reach at most {pure:.2f} of their limit")
    print("fourier: error against exact sums, and that of NumPy: " + ", ".join(f"{n} {k} {a} ({b})" for (n, k), (a, b) in checked.items()))


if __name__ == "__main__":
    main()
