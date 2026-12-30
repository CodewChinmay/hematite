"""Independent byte exchange and fixed-stream distribution checks."""

import io
from pathlib import Path
import subprocess

import numpy as np


BINARY = Path("build/files").resolve()


def encode(a):
    f = io.BytesIO()
    np.save(f, a, allow_pickle=False)
    return f.getvalue()


def run(mode, payload=b""):
    data = subprocess.check_output([BINARY, mode], input=payload, timeout=30)
    f = io.BytesIO(data)
    if np.lib.format.read_magic(f) != (1, 0):
        raise AssertionError("wrong NPY version")
    f.seek(0)
    x = np.load(f, allow_pickle=False)
    if x.dtype.str != "<f8" or not x.flags.c_contiguous or f.read():
        raise AssertionError("unexpected dtype, layout or trailing bytes")
    return x


def main():
    rng = np.random.default_rng(42)
    shapes = [(), (0,), (2, 0, 3), (3, 5), (1,) * 64, (17, 3, 4)]
    for _ in range(32):
        shapes.append(tuple(map(int, rng.integers(1, 6, size=rng.integers(1, 6)))))
    for shape in shapes:
        x = np.frombuffer(rng.bytes(8 * int(np.prod(shape))), dtype="<f8").reshape(shape)
        got = run("reverse", encode(x))
        want = x[..., ::-1] if shape else x
        np.testing.assert_array_equal(got.view(np.uint64), want.view(np.uint64), strict=True)

    valid = encode(np.array([1.0, 2.0]))
    bad = [encode(np.ones(2, dtype=d)) for d in (">f8", "<f4", "i4", "u8", "c16")]
    bad += [encode(np.asfortranarray(np.ones((3, 4)))), valid[:-1], valid + b"x",
            valid.replace(b"<f8", b"|O ")]
    for payload in bad:
        result = subprocess.run([BINARY, "reverse"], input=payload, capture_output=True, timeout=10)
        if result.returncode != 1 or b"hematite.Error" not in result.stderr or result.stdout:
            raise AssertionError(f"expected typed rejection, got {result}")
    print(f"npy: {len(shapes)} exact round trips and {len(bad)} typed rejections")

    # Deterministic sanity checks, not a statistical certification of the generator.
    for mode, mean, var in (("normal", 0.0, 1.0), ("uniform", 0.5, 1 / 12)):
        x = run(mode)
        np.testing.assert_array_equal(x, run(mode))
        if x.shape != (65536,) or not np.isfinite(x).all():
            raise AssertionError("wrong sample size or nonfinite samples")
        if mode == "uniform" and (x.min() < 0 or x.max() >= 1):
            raise AssertionError("sample outside [0, 1)")
        np.testing.assert_allclose(x.mean(), mean, rtol=0, atol=0.02 * np.sqrt(var))
        np.testing.assert_allclose(x.var(), var, rtol=0.04, atol=0)
        print(f"{mode}: {x.size} draws, mean={x.mean():.7f}, variance={x.var():.7f}")


if __name__ == "__main__":
    main()
