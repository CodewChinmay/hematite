"""Check hematite_linalg by residuals and against NumPy, up to condition number 1e12."""

import io
import subprocess

import numpy as np

EPS = np.finfo(float).eps


def npy(x):
    out = io.BytesIO()
    np.save(out, x)
    return out.getvalue()


def probe(a, b):
    left = npy(a)
    raw = subprocess.run(["build/linear"], check=True, capture_output=True,
                         input=len(left).to_bytes(8, "little") + left + npy(b)).stdout
    out = []
    while raw:
        size = int.from_bytes(raw[:8], "little")
        out.append(np.load(io.BytesIO(raw[8:8 + size])))
        raw = raw[8 + size:]
    return out


def matrix(rng, m, n, condition):
    k = min(m, n)
    u = np.linalg.qr(rng.standard_normal((m, k)))[0]
    v = np.linalg.qr(rng.standard_normal((n, k)))[0]
    return (u * np.geomspace(1, 1 / condition, k)) @ v.T


def main():
    rng = np.random.default_rng(20261230)
    worst = {}

    # Errors are in units of machine precision times the longer side,
    # and times the condition number where the problem itself amplifies them.
    def record(name, error, scale):
        worst[name] = max(worst.get(name, 0.0), float(np.max(np.abs(error), initial=0.0)) / (EPS * scale))

    cases = 0
    for condition in (1.0, 1e3, 1e8, 1e12):
        for m, n in ((1, 1), (2, 2), (5, 5), (33, 33), (70, 70), (130, 130), (9, 4), (120, 35), (4, 9), (35, 120)):
            a = matrix(rng, m, n, condition)
            truth = rng.standard_normal((n, 2))
            b = a @ truth
            out = probe(a, b)
            size, cond = max(m, n), np.linalg.cond(a)
            x, sv, q, r, u, s, vt = out[:7]
            eye = np.eye(min(m, n))
            reference = np.linalg.lstsq(a, b, rcond=None)[0]
            record("least squares vs NumPy", x - reference, size * cond * np.abs(reference).max())
            record("singular values vs NumPy", s - np.linalg.svd(a, compute_uv=False), size)
            assert np.array_equal(s, sv)
            record("QR rebuilds", q @ r - a, size)
            record("Q orthonormal", q.T @ q - eye, size)
            record("SVD rebuilds", (u * s) @ vt - a, size)
            record("U orthonormal", u.T @ u - eye, size)
            record("V orthonormal", vt @ vt.T - eye, size)
            if m == n:
                solved, _, _ = out[7:]
                record("solve residual", a @ solved - b, size * max(1.0, np.abs(solved).max()))
                sym = a + a.T
                _, values, vectors = probe(sym, b)[7:]
                record("eigenvalues vs NumPy", values - np.linalg.eigvalsh(sym), size * 2)
                record("eigenvectors", sym @ vectors - vectors * values, size * 2)
            cases += 1
    for name, value in worst.items():
        print(f"  {name}: {value:.2g}")
    print(f"linear algebra: {cases} matrices, worst error {max(worst.values()):.2g} units, limit 10")
    assert max(worst.values()) <= 10


if __name__ == "__main__":
    main()
