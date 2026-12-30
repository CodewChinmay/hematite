"""Compare gradients with exact arithmetic.

For each operation the loss is sum(weights * op(a, b)). Its slopes are added up
here one output element at a time in exact fractions, so broadcasting and the
derivative rules are both independent of Hematite. Errors are relative to the
sum of the absolute terms.
"""

from fractions import Fraction as Q
import io
import itertools
import subprocess

import numpy as np

LIMIT = {np.dtype("f8"): 1e-12, np.dtype("f4"): 1e-5}
CASES = 20

# The slopes of each operation for a and for b.
RULES = [
    ("add", lambda a, b: (Q(1), Q(1))),
    ("sub", lambda a, b: (Q(1), Q(-1))),
    ("mul", lambda a, b: (b, a)),
    ("div", lambda a, b: (1 / b, -a / b**2)),
    ("-a + b^-2", lambda a, b: (Q(-1), -2 / b**3)),
    ("a^3 (a / b)", lambda a, b: (4 * a**3 / b, -a**4 / b**2)),
]


def arrays(raw):
    while raw:
        size = int.from_bytes(raw[:8], "little")
        yield np.load(io.BytesIO(raw[8:8 + size]))
        raw = raw[8 + size:]


def source(index, shape):
    """The position in an array of this shape that broadcasting reads for an output index."""
    return tuple(0 if n == 1 else i for i, n in zip(index[len(index) - len(shape):], shape))


def main():
    out = arrays(subprocess.run(["build/gradients"], check=True, capture_output=True).stdout)
    worst = {}
    cases = 0
    for a in out:
        b, w = next(out), next(out)
        assert w.shape == np.broadcast_shapes(a.shape, b.shape)
        for name, rule in RULES:
            for side, x in enumerate((a, b)):
                got = next(out)
                assert got.dtype == x.dtype and got.shape == x.shape, (name, got.dtype, got.shape, x.shape)
                total = np.full(x.shape, Q(0), dtype=object)
                size = np.full(x.shape, Q(0), dtype=object)
                for index in itertools.product(*map(range, w.shape)):
                    ai, bi = source(index, a.shape), source(index, b.shape)
                    term = Q(float(w[index])) * rule(Q(float(a[ai])), Q(float(b[bi])))[side]
                    at = (ai, bi)[side]
                    total[at] += term
                    size[at] += abs(term)
                for at in np.ndindex(x.shape):
                    gap = abs(Q(float(got[at])) - total[at])
                    # Nothing to add up, as for an empty result, must give exactly zero.
                    error = float(gap / size[at]) if size[at] else (0.0 if gap == 0 else float("inf"))
                    worst[x.dtype] = max(worst.get(x.dtype, 0), error)
                    assert error <= LIMIT[x.dtype], (name, "ab"[side], x.dtype, a.shape, b.shape, at, error)
        cases += 1
    assert cases == CASES, cases
    print(f"gradients: {cases} shape pairs and {len(RULES)} formulas agree with exact fractions; "
          + ", ".join(f"{d} error at most {e:.1e} (limit {LIMIT[d]:.0e})" for d, e in worst.items()))


if __name__ == "__main__":
    main()
