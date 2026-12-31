"""Check solve, inverse, cholesky, eigen_symmetric and svd by residuals and against NumPy on easy and hard matrices.

Errors are in units of machine precision times the longer side, relative to the size of the matrix.
A second program, built from another version of Hematite, can be given to compare both.
"""

import io
import subprocess
import sys

import numpy as np

SIZES = (1, 2, 3, 7, 8, 9, 16, 23, 24, 25, 31, 32, 33, 34, 40, 41, 47, 48, 49, 63, 64, 65, 66, 72, 73, 96, 97, 127, 128, 129, 200)
SHAPES = ((9, 4), (4, 9), (40, 33), (33, 40), (65, 64), (64, 65), (120, 35), (35, 120), (129, 70), (70, 129), (300, 40), (40, 300), (130, 1), (1, 130), (200, 33))
ERRORS = {1: "Singular", 2: "NotPositiveDefinite", 3: "NotConverged", 4: "NotFinite", 9: "other"}
LIMIT = 10.0
LARGE_LIMIT = 1.5
# The least singular value of a scaled matrix, in a range that f32 can hold.
SMALLEST = 1e-30


def npy(x):
    out = io.BytesIO()
    np.save(out, np.ascontiguousarray(x))
    data = out.getvalue()
    return len(data).to_bytes(8, "little") + data


def orthogonal(rng, n, k):
    return np.linalg.qr(rng.standard_normal((n, k)))[0]


def with_values(rng, m, n, values):
    k = min(m, n)
    return (orthogonal(rng, m, k) * values) @ orthogonal(rng, n, k).T


def symmetric(rng, values):
    q = orthogonal(rng, len(values), len(values))
    s = (q * values) @ q.T
    return (s + s.T) / 2


def steps_of(n):
    return np.arange(n)


def families(rng, m, n):
    """Name, a general matrix and, for square shapes, a symmetric one."""
    k = min(m, n)
    steps = np.arange(k)
    square = m == n
    noise = rng.standard_normal((m, n))

    def pair(name, a, s=None):
        return name, a, (s if s is not None else (a + a.T) / 2) if square else np.zeros((0, 0))

    yield pair("normal", noise, noise @ noise.T if square else None)
    for condition in (1e3, 1e8, 1e12):
        values = np.geomspace(1, 1 / condition, k)
        yield pair(f"condition {condition:.0e}", with_values(rng, m, n, values), symmetric(rng, values) if square else None)
        values = np.where(steps == k - 1, 1 / condition, 1.0)
        yield pair(f"one small value {condition:.0e}", with_values(rng, m, n, values), symmetric(rng, values) if square else None)
    down = 10.0 ** (-12.0 * np.arange(m) / max(1, m - 1))
    across = 10.0 ** (-12.0 * np.arange(n) / max(1, n - 1))
    yield pair("graded down", down[:, None] * noise, down[:, None] * (noise @ noise.T) * down if square else None)
    yield pair("graded up", down[::-1, None] * noise * across[::-1], down[::-1, None] * (noise @ noise.T) * down[::-1] if square else None)
    # Orthogonal rows or columns, each with its own size: even the smallest singular value is known to all digits.
    even = orthogonal(rng, m, k)
    yield pair("scaled columns", even * np.geomspace(1, SMALLEST, k) if k == n else even @ np.eye(k, n))
    even = orthogonal(rng, n, k).T
    yield pair("scaled rows", even * np.geomspace(1, SMALLEST, k)[:, None] if k == m else np.eye(m, k) @ even)
    half = max(1, k // 2)
    low = rng.standard_normal((m, half)) @ rng.standard_normal((half, n))
    yield pair("half rank", low, low @ low.T if square else None)
    yield pair("one repeated value", with_values(rng, m, n, np.ones(k)), symmetric(rng, np.where(steps % 2, 1.0, -1.0)) if square else None)
    few = np.array([1.0, 1.0, 1.0, 2.0, 5.0])[steps % 5]
    yield pair("five values", with_values(rng, m, n, few), symmetric(rng, few) if square else None)
    near = 1 + 1e-14 * steps
    yield pair("values that almost agree", with_values(rng, m, n, near), symmetric(rng, near) if square else None)
    yield pair("whole numbers", rng.integers(-3, 4, (m, n)).astype(float))
    yield pair("ones", np.ones((m, n)))
    yield pair("zeros", np.zeros((m, n)))
    yield pair("identity", np.eye(m, n))
    away = np.abs(np.arange(m)[:, None] - np.arange(n))
    yield pair("second difference", 2.0 * (away == 0) - (away == 1))
    # Wilkinson's matrices glued together: many values that agree to all digits without being equal.
    peak = np.abs(np.arange(m) % 21 - 10.0)
    beside = np.where(np.minimum(np.arange(m)[:, None], np.arange(n)) % 21 == 20, 1e-8, 1.0)
    yield pair("Wilkinson, glued", np.where(away == 0, peak[:, None], np.where(away == 1, beside, 0.0)))
    arrow = np.where(away == 0, 1.0 + np.arange(m)[:, None], 0.0)
    arrow[0, :] = 1.0
    arrow[:, 0] = 1.0
    yield pair("arrow", arrow)
    blocks = noise.copy()
    blocks[: m // 2, n // 2:] = 0
    blocks[m // 2:, : n // 2] = 0
    yield pair("two blocks", blocks, blocks @ blocks.T if square else None)
    # Blocks of very different size, which divide and conquer meets on their own.
    for power in (-60, -110, -170, -290):
        size = np.where(steps_of(m)[:, None] < m // 3, 1.0, 10.0 ** power) * (steps_of(m)[:, None] // max(1, m // 3) == steps_of(n) // max(1, n // 3))
        yield pair(f"blocks down to 1e{power}", noise * size, (noise + noise.T) * size if square else None)
    powers = 10.0 ** rng.uniform(-250, 0, max(m, n))
    ragged = np.where(away == 0, powers[:m, None], np.where(away == 1, powers[np.minimum(np.arange(m)[:, None], np.arange(n))], 0.0))
    yield pair("diagonals of all sizes", ragged)
    late = noise.copy()
    late[:, :half] = 0
    yield pair("zero columns", late, late @ late.T if square else None)


def cases():
    rng = np.random.default_rng(20261231)
    for m, n in [(n, n) for n in SIZES] + list(SHAPES):
        for name, a, s in families(rng, m, n):
            yield name, 8, a, s
            yield name, 4, a, s
            if name in ("normal", "condition 1e+08", "graded down"):
                for power in (-300, -160, 160, 300):
                    yield f"{name} x 1e{power}", 8, a * 10.0 ** power, s * 10.0 ** power
                for power in (-30, 30):
                    yield f"{name} x 1e{power}", 4, a * 10.0 ** power, s * 10.0 ** power


class Reader:
    def __init__(self, raw):
        self.raw, self.at = raw, 0

    def next(self):
        size = int.from_bytes(self.raw[self.at:self.at + 8], "little")
        self.at += 8
        if size < 10:
            return ERRORS[size]
        self.at += size
        return np.load(io.BytesIO(self.raw[self.at - size:self.at]))


def check(path, prepared):
    raw = subprocess.run([path], check=True, capture_output=True, input=b"".join(p[0] for p in prepared)).stdout
    out = Reader(raw)
    worst, errors = {}, []

    def record(call, kind, name, shape, error, scale):
        value = float(np.max(np.abs(error), initial=0.0)) / scale if scale else float(np.max(np.abs(error), initial=0.0))
        value = value if np.isfinite(value) else np.inf
        key = call, kind, max(shape) > 32
        if value >= worst.get(key, (-1.0,))[0]:
            worst[key] = (value, name, shape)

    for _, name, kind, a, b, s, sv, ev in prepared:
        m, n = a.shape
        k = min(m, n)
        where = (kind, name, m, n)
        unit = np.finfo(f"f{kind}").eps * max(m, n)
        # Work near 1, so that the checks themselves stay in range.
        size, sym_size = np.abs(a).max(), np.abs(s).max(initial=0.0)
        size, sym_size = size or 1.0, sym_size or 1.0
        a, s, sv, ev = a / size, s / sym_size, sv / size, ev / sym_size
        norm = np.linalg.norm(a) or 1.0
        if m == n:
            x, inverse, lower, values = (out.next() for _ in range(4))
            if isinstance(x, str):
                errors.append(("solve", *where, x))
            elif np.isfinite(x).all():
                x = x * size
                record("solve: a x - b", kind, name, a.shape, a @ x - b, unit * (norm * np.linalg.norm(x) + np.linalg.norm(b)))
            else:
                errors.append(("solve", *where, "not finite"))
            if isinstance(inverse, str):
                errors.append(("inverse", *where, inverse))
            elif np.isfinite(inverse).all():
                inverse = inverse * size
                record("inverse: a x - 1", kind, name, a.shape, a @ inverse - np.eye(n), unit * norm * np.linalg.norm(inverse))
            else:
                errors.append(("inverse", *where, "not finite"))
            sym_norm = np.linalg.norm(s) or 1.0
            if isinstance(lower, str):
                errors.append(("cholesky", *where, lower))
            else:
                assert not np.triu(lower, 1).any()
                lower = lower / np.sqrt(sym_size)
                record("cholesky: l lT - a", kind, name, a.shape, lower @ lower.T - s, unit * sym_norm)
            if isinstance(values, str):
                errors.append(("eigen", *where, values))
            else:
                vectors = out.next()
                values = values / sym_size
                assert (np.diff(values) >= 0).all()
                record("eigen: a v - v w", kind, name, a.shape, s @ vectors - vectors * values, unit * sym_norm)
                record("eigen: vT v - 1", kind, name, a.shape, vectors.T @ vectors - np.eye(n), unit)
                record("eigen: w - NumPy", kind, name, a.shape, values - ev, unit * sym_norm)
        u = out.next()
        if isinstance(u, str):
            errors.append(("svd", *where, u))
            continue
        values, vt = out.next(), out.next()
        values = values / size
        assert (np.diff(values) <= 0).all() and (values >= 0).all()
        record("svd: u s vT - a", kind, name, a.shape, (u * values) @ vt - a, unit * norm)
        record("svd: uT u - 1", kind, name, a.shape, u.T @ u - np.eye(k), unit)
        record("svd: vT v - 1", kind, name, a.shape, vt @ vt.T - np.eye(k), unit)
        # A step from 1 to 1e-30 between two rows is too much for any of the solvers here.
        if k > 32 and (name == "scaled columns" and m >= n or name == "scaled rows" and n >= m):
            record("svd: small values", kind, name, a.shape, values * size / np.geomspace(1, SMALLEST, k) - 1, unit)
        # NumPy with Apple's library gives NaN for one of these matrices. The other checks still hold it to account.
        if np.isfinite(sv).all():
            record("svd: s - NumPy", kind, name, a.shape, values - sv, unit * norm)
    assert out.at == len(raw)
    return worst, errors


def prepare():
    rng = np.random.default_rng(7)
    out = []
    for name, kind, a, s in cases():
        a, s = (x.astype(f"f{kind}").astype(float) for x in (a, s))
        m, n = a.shape
        b = rng.standard_normal((m, 1 + len(out) % 6)).astype(f"f{kind}").astype(float)
        size, sym_size = np.abs(a).max() or 1.0, np.abs(s).max(initial=0.0) or 1.0
        lower = np.tril(s)
        low = lower + np.tril(s, -1).T
        # Above the diagonal nothing may be read.
        hidden = np.where(np.triu(np.ones_like(s), 1) > 0, np.nan, s)
        raw = bytes([kind]) + npy(a) + npy(b) + npy(hidden)
        out.append((raw, name, kind, a, b, low, np.linalg.svd(a / size, compute_uv=False) * size, np.linalg.eigvalsh(low / sym_size) * sym_size))
    return out


def main():
    prepared = prepare()
    results = [check(path, prepared) for path in ["build/factor-check", *sys.argv[1:]]]
    worst, errors = results[0]
    for key in sorted(worst):
        line = f"  {key[0]:20} f{8 * key[1]} {'from 33' if key[2] else 'to 32':7}: " + " | ".join(f"{r[0][key][0]:8.2g} ({r[0][key][1]}, {r[0][key][2]})" for r in results)
        print(line)
    for call, kind, name, m, n, error in errors:
        # These calls may fail on singular or indefinite matrices only.
        assert call in ("solve", "inverse", "cholesky"), (call, kind, name, m, n, error)
    for _, other in results[1:]:
        for only, label in ((set(errors) - set(other), "only the new program"), (set(other) - set(errors), "only the older program")):
            for item in sorted(only):
                print(f"  fails in {label}:", item)
    top = max(v[0] for v in worst.values())
    print(f"factorizations: {len(prepared)} matrices, {len(errors)} refused, worst error {top:.2g} units, limit {LIMIT}")
    assert top <= LIMIT
    assert max(v[0] for key, v in worst.items() if key[2] and key[0] != "svd: small values") <= LARGE_LIMIT


if __name__ == "__main__":
    main()
