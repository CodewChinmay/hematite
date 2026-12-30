"""Compare hematite.Portable products with NumPy in its widest float type."""

import io
import subprocess

import numpy as np

SHAPES = [(1, 1, 1), (3, 5, 7), (6, 8, 16), (37, 41, 53), (96, 256, 48),
          (97, 257, 49), (200, 300, 130), (5, 700, 2100)]


def npy(x):
    out = io.BytesIO()
    np.save(out, x)
    return out.getvalue()


def main():
    rng = np.random.default_rng(20261230)
    for name, kind, limit in (("f64", np.float64, 1e-12), ("f32", np.float32, 1e-5)):
        worst = 0.0
        for m, k, n in SHAPES:
            # Magnitudes spanning five decades expose misplaced terms.
            a = (rng.standard_normal((m, k)) * np.exp(rng.uniform(-6, 6, (m, k)))).astype(kind)
            b = rng.standard_normal((k, n)).astype(kind)
            left = npy(a)
            raw = subprocess.run(["build/products", name], check=True, capture_output=True,
                                 input=len(left).to_bytes(8, "little") + left + npy(b)).stdout
            c = np.load(io.BytesIO(raw))
            assert c.dtype == kind and c.shape == (m, n)
            exact = a.astype(np.longdouble) @ b.astype(np.longdouble)
            size = np.abs(a).astype(np.float64) @ np.abs(b).astype(np.float64)
            worst = max(worst, float(np.max(np.abs(c - exact) / size)))
        print(f"portable {name}: {len(SHAPES)} shapes, worst scaled error {worst:.2e}, limit {limit:.0e}")
        assert worst <= limit


if __name__ == "__main__":
    main()
