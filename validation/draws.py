"""Compare random draws with their exact distributions.

Each setting gets 200,000 draws from a fixed seed. Whole numbers are compared with exact chances, and other values with 200 cells of
about equal chance, by a chi-square test. The limit is five standard deviations, which correct draws pass with all but one seed in about
three million. The chances come from recurrences and series in this file, not from the code under test.

The second part needs no draws. Rejection methods are exact only if their bounds hold everywhere, so it reads the constants from the
source and checks the bounds on a fine grid.
"""

import io
import math
from pathlib import Path
import re
import subprocess

import numpy as np

N = 200_000
LOG_ROOT_TAU = 0.5 * math.log(2 * math.pi)


def check(name, counts, chances):
    """Join neighbours until at least 20 are expected, then compare."""
    counts, chances = np.asarray(counts, "f8"), np.asarray(chances, "f8")
    total = counts.sum()
    assert abs(chances.sum() - 1) < 1e-9, (name, chances.sum())
    assert not counts[chances == 0].any(), name
    want = np.cumsum(chances) * total
    cuts, last = [0], 0.0
    for i, w in enumerate(want):
        if w - last >= 20 and total - w >= 20:
            cuts.append(i + 1)
            last = w
    seen, expected = np.add.reduceat(counts, cuts), np.add.reduceat(chances, cuts) * total
    free = len(cuts) - 1
    assert free > 0, name
    square = ((seen - expected) ** 2 / expected).sum()
    part = 2 / 9 / free
    score = ((square / free) ** (1 / 3) - 1 + part) / math.sqrt(part)
    assert score < 5, (name, score)
    return score


def whole(mean, spread, last, ratio):
    """First value and chances of whole numbers, from the ratio of each chance to the one before."""
    middle = min(math.floor(mean), last)
    reach = int(12 * spread + 40)
    first, end = max(0, middle - reach), min(last, middle + reach)
    up = np.cumsum(np.log(ratio(np.arange(middle + 1, end + 1, dtype="f8"))))
    down = -np.cumsum(np.log(ratio(np.arange(middle, first, -1, dtype="f8"))))
    p = np.exp(np.concatenate([down[::-1], [0], up]))
    return first, p / p.sum()


def gamma_below(alpha, x):
    """Chance of at most x, by the series of the incomplete gamma function."""
    term, total, k = np.ones_like(x), np.ones_like(x), alpha
    while (term > total * 1e-17).any():
        k += 1
        term = term * x / k
        total += term
    with np.errstate(divide="ignore"):
        return np.exp(alpha * np.log(x) - x - math.lgamma(alpha + 1)) * total


def draws():
    requests, checks = [], []

    def add(kind, a, b, test):
        # f32 too, unless its numbers are too far apart to count.
        for k in ([kind, kind + 10] if kind < 5 and a < 1e8 else [kind]):
            requests.append([k, a, b, N, 1000 + len(requests)])
            checks.append((f"{k} {a} {b}", test))

    def law(first, p):
        def test(name, x):
            cell = (x - first).astype("i8")
            assert (cell == x - first).all() and cell.min() >= 0 and cell.max() < len(p), name
            return check(name, np.bincount(cell, minlength=len(p)), p)
        return test

    def cells(below):
        def test(name, x):
            # Edges from the data would hide differences, so use every second draw for the edges and the others for the counts.
            edges = np.quantile(x[::2], np.arange(1, 200) / 200)
            p = np.diff(np.concatenate([[0], below(edges), [1]]))
            return check(name, np.bincount(np.searchsorted(edges, x[1::2], side="right"), minlength=200), p)
        return test

    add(0, 0.25, 0, cells(lambda x: -np.expm1(-x / 0.25)))
    for alpha in (0.05, 0.3, 0.9, 0.999, 1.0, 1.001, 1.5, 3.0, 20.0, 1000.0, 50000.0):
        add(1, alpha, 2.0, cells(lambda x, alpha=alpha: gamma_below(alpha, x / 2)))
    for mean in (0.001, 0.5, 5.0, 9.999, 10.0, 10.74, 14.07, 23.55, 27.2, 40.0, 123.4, 1e4, 1e7):
        add(2, mean, 0, law(*whole(mean, math.sqrt(mean), math.inf, lambda k, m=mean: m / k)))
    for n, p in ((1, 0.5), (5, 0.7), (19, 0.5), (20, 0.5), (21, 0.49), (33, 0.3), (34, 0.3), (34, 0.7), (100, 0.0999), (100, 0.1001), (100, 0.9001), (1000, 0.4),
                 (1000, 0.6), (10**6, 9.9e-6), (10**6, 1.01e-5), (10**9, 0.3), (10**12, 1e-8)):
        add(3, n, p, law(*whole(n * p, math.sqrt(n * p * (1 - p)), n, lambda k, n=n, p=p: (n - k + 1) / k * (p / (1 - p)))))
    add(4, -5, 95, law(-5, np.full(100, 0.01)))
    equal, rising = np.full(12, 1 / 12), np.arange(1, 13) / 78

    def pairs(p, group, repeats):
        """Chances of the first two picks of each group."""
        both = np.outer(p, p) if repeats else np.outer(p, p) / (1 - p)[:, None] * (1 - np.eye(len(p)))

        def test(name, x):
            x = x.reshape(-1, group).astype("i8")
            if not repeats:
                assert (np.diff(np.sort(x, axis=1), axis=1) > 0).all(), name
            return check(name, np.bincount(x[:, 0] * len(p) + x[:, 1], minlength=both.size), both.ravel())
        return test

    add(5, 12, 4, pairs(equal, 4, True))
    add(6, 12, 4, pairs(equal, 4, False))
    add(6, 100, 2, pairs(np.full(100, 0.01), 2, False))
    add(7, 12, 4, pairs(rising, 4, True))
    add(8, 12, 4, pairs(rising, 4, False))
    add(9, 8, 8, pairs(np.full(8, 1 / 8), 8, False))
    raw = io.BytesIO()
    np.save(raw, np.array(requests, "f8"))
    out = np.frombuffer(subprocess.run(["build/draws-check"], input=raw.getvalue(), check=True, capture_output=True).stdout, "<f8")
    out = out.reshape(len(requests), N)
    scores = [test(name, x) for (name, test), x in zip(checks, out)]
    print(f"draws: {len(scores)} settings of {N:,} draws agree with their exact distributions; largest score {max(scores):.2f} of 5")


def source(name, first, last):
    """The constants of a function in src/distributions.blood, from one `let` to another, as Python code."""
    text = Path("src/distributions.blood").read_text(encoding="utf-8").split(f"pub fn Tensor.{name}<")[1]
    found = dict(re.findall(r"^ +let (\w+) = (.*)$", text.split("\n}\n")[0], re.M))
    names = list(found)
    lines = [f"{k} = {found[k]}" for k in names[names.index(first):names.index(last) + 1]]
    return compile(re.sub(r"(\w+|\([^=\n]*\))\.sqrt\(\)", r"math.sqrt(\1)", "\n".join(lines)), name, "exec")


def rest(t):
    """ln(1 + t) - t"""
    s = t / (2 + t)
    z = s * s
    p = sum(z ** j / (2 * j + 3) for j in range(12))
    return np.where(np.abs(t) > 0.3, np.log1p(t) - t, 2 * s * z * p - s * t)


SMALL = np.array([0] + [math.lgamma(k + 1) - (0.5 * math.log(k) + LOG_ROOT_TAU + k * math.log(k) - k) for k in range(1, 30)])


def stirling(k):
    k = np.asarray(k, "f8")
    return np.where(k < 30, SMALL[np.minimum(k, 29).astype("i8")], (1 / 12 - (1 / 360 - 1 / 1260 / k**2) / k**2) / k)


def bounds():
    """A try at u is right if the number it is compared with never exceeds 1, and the quick test never accepts what the exact one refuses."""
    tail = np.logspace(-12, -2, 2000)
    u = np.concatenate([np.linspace(-0.5, 0.5, 20001)[1:-1], tail - 0.5, 0.5 - tail])
    edge = 0.5 - np.abs(u)
    middle = edge >= 0.07
    largest, room = 0.0, 1.0

    def look(k, v, fits, log_chance, scale, quick, name):
        nonlocal largest, room
        r = np.where(fits, np.exp(log_chance) * (v["a"] / edge**2 + v["b"]) / scale, 0)
        largest, room = max(largest, r.max()), min(room, (r - quick)[middle].min())
        assert largest <= 1 and room >= 0, (name, largest, room)
        return r

    text = Path("src/distributions.blood").read_text(encoding="utf-8")
    code = source("poisson", "b", "quick")
    narrow = float(re.search(r"edge >= ([\d.]+) \|\| v <= edge", text).group(1))
    for mean in np.concatenate([np.arange(10, 60, 0.05), np.logspace(1.7, 15, 500)]):
        v = {"mean": float(mean), "math": math}
        exec(code, v)
        k = np.floor((2 * v["a"] / edge + v["b"]) * u + mean + 0.43)
        j = np.maximum(k, 1)
        chance = np.where(k == 0, -mean, j * rest((mean - j) / j) - stirling(j) - 0.5 * np.log(j) - LOG_ROOT_TAU)
        r = look(k, v, k >= 0, chance, v["inverse"], v["quick"], f"poisson {mean}")
        assert (r - edge)[edge < narrow].max() <= 0, f"poisson {mean}: a try is refused too early"

    code = source("binomial", "spread", "height")
    for p in (0.5, 0.45, 0.35, 0.25, 0.15, 0.05, 0.01, 1e-4, 1e-9):
        for n in sorted({math.ceil(m / p) for m in np.concatenate([np.arange(10, 40, 0.5), np.logspace(1.6, 9, 40)])}):
            v = {"n": float(n), "p": p, "math": math}
            exec(code, v)

            def chance(k):
                j = np.clip(k, 1, n - 1)
                d = j - n * p
                inside = j * rest(-d / j) + (n - j) * rest(d / (n - j)) + stirling(n) - stirling(j) - stirling(n - j) + 0.5 * np.log(n / j / (n - j)) - LOG_ROOT_TAU
                return np.where(k == 0, n * math.log1p(-p), np.where(k == n, n * math.log(p), inside))

            k = np.floor((2 * v["a"] / edge + v["b"]) * u + v["center"])
            assert k[middle].min() >= 0 and k[middle].max() <= n
            look(k, v, (k >= 0) & (k <= n), chance(k) - chance(np.array(math.floor((n + 1) * p), "f8")), v["height"], v["quick"], f"binomial {n} {p}")
    # The quick test of the gamma method.
    factor = float(re.search(r"1\.0 - ([\d.]+) \* z2 \* z2", text).group(1))
    z = np.linspace(-12, 12, 100001)
    for alpha in np.concatenate([np.linspace(1, 3, 81), np.logspace(0.5, 8, 40)]):
        d = alpha - 1 / 3
        t = z / 3 / math.sqrt(d)
        inside = t > -1
        y, t = z[inside], t[inside]
        exact = np.exp(np.minimum(0.5 * y**2 + d * (3 * rest(t) - (3 + t) * t * t), 1))
        assert (exact - (1 - factor * y**4)).min() > -1e-15, f"gamma {alpha}"
    print(f"draws: the bounds of all rejection methods hold; closest {largest:.4f} of 1 and {room:.4f} above 0")


if __name__ == "__main__":
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        bounds()
        draws()
