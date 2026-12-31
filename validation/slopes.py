"""Compare slopes of einsum, variance, deviation, running totals, maximum and minimum with differences in 100-digit decimals.

The reference knows no rule for a slope. It only computes values: with a step of 1e-25, central differences of sum(w y) are right to
about 50 digits, and so are differences of differences for the second derivatives. Every input is the exact value of its f32 or f64.
Ties of maximum and minimum have no such difference, so those cases check the documented rule. Errors are relative to the largest
slope of the array, or to the product of the weights if that is larger.
"""

import io
import subprocess
from decimal import Decimal, localcontext

import numpy as np

ROUNDS = 3000
STEP = Decimal("1e-25")
LIMITS = {np.dtype("f8"): 1e-14, np.dtype("f4"): 5e-6}
LETTERS = "ijkXY"
SHAPES = [((4,), (4,)), ((2, 3), (3,)), ((2, 1), (3,)), ((), (3,)), ((2, 1, 3), (2, 1)), ((3, 2), (3, 2))]


def exact(x):
    return np.asarray(np.vectorize(lambda v: Decimal(float(v)), otypes=[object])(x), dtype=object)


def npy(x):
    out = io.BytesIO()
    np.save(out, x)
    body = out.getvalue()
    return len(body).to_bytes(8, "little") + body


def moments(op, x):
    axis = None if op[2] == "9" else int(op[2])
    count = x.size if axis is None else x.shape[axis]
    keep = op[3] == "1" and axis is not None
    d = x - np.sum(x, axis=axis, keepdims=True) / Decimal(count)
    variance = np.asarray(np.sum(d * d, axis=axis, keepdims=keep) / Decimal(count - int(op[1])), dtype=object)
    return variance if op[0] == "V" else np.vectorize(Decimal.sqrt, otypes=[object])(variance)


def value(op, xs):
    """The result in decimals."""
    xs = [np.asarray(x, dtype=object) for x in xs]
    if op[0] == "E":
        return np.asarray(np.einsum(op[1:], *xs), dtype=object)
    if op[0] == "C":
        return np.cumsum(xs[0], axis=int(op[1]))
    if op[0] in "XN":
        return np.asarray((np.maximum if op[0] == "X" else np.minimum)(*xs), dtype=object)
    return moments(op, xs[0])


def moved(xs, k, at):
    """Both neighbours of xs, one step along one element."""
    for sign in (1, -1):
        out = [x.copy() for x in xs]
        out[k][at] += sign * STEP
        yield out


def references(op, xs, w, vs):
    def loss(ys):
        return np.sum(value(op, ys) * w)

    def along(ys):
        return (loss([y + STEP * v for y, v in zip(ys, vs)]) - loss([y - STEP * v for y, v in zip(ys, vs)])) / (2 * STEP)

    for f in (loss, along):
        for k, x in enumerate(xs):
            want = np.zeros(x.shape)
            for at in np.ndindex(x.shape):
                up, down = moved(xs, k, at)
                want[at] = float((f(up) - f(down)) / (2 * STEP))
            yield want


def einsum_case(rng):
    sizes = {c: int(rng.integers(1, 4)) for c in LETTERS}
    letters = list(LETTERS[:rng.integers(1, len(LETTERS) + 1)])
    names = ["".join(rng.choice(letters, rng.integers(0, 4))) for _ in range(rng.integers(1, 3))]
    used = sorted(set("".join(names)))
    output = "".join(c for c in rng.permutation(used) if rng.random() < .5) if used else ""
    return "E" + ",".join(names) + "->" + output, [rng.standard_normal([sizes[c] for c in n]) for n in names]


def random_case(rng):
    kind = rng.choice(["f4", "f8"])
    pick = rng.random()
    if pick < .5:
        op, xs = einsum_case(rng)
    elif pick < .8:
        shape = [(6,), (3, 4), (4, 3), (3, 2, 5), (3, 5, 2)][rng.integers(5)]
        axis = rng.choice(["9", *map(str, range(len(shape)))])
        op = rng.choice(["V", "S"]) + str(rng.integers(0, 2 if axis != "9" and shape[int(axis)] == 2 else 3)) + axis + str(rng.integers(2))
        if op[0] == "V" or axis == "9" or shape[int(axis)] > 2:
            # Also a small spread around a large value.
            shift = rng.choice([0, 1000 if kind == "f4" else 1e9])
        else:
            shift = 0
        xs = [rng.standard_normal(shape) + shift]
    elif pick < .9:
        shape = [(5,), (3, 4), (2, 3, 2)][rng.integers(3)]
        op, xs = "C" + str(rng.integers(len(shape))), [rng.standard_normal(shape)]
    else:
        op, shapes = str(rng.choice(["X", "N"])), SHAPES[rng.integers(len(SHAPES))]
        ties = rng.random() < .5
        xs = [(rng.integers(-1, 2, s) if ties else rng.standard_normal(s)) for s in shapes]
    return op, [np.asarray(x, dtype=kind) for x in xs]


def tie_rule(op, xs, w, vs):
    """The winner takes the slope and equal elements take half of it. The second derivative is zero."""
    for k, x in enumerate(xs):
        mine, other = np.broadcast_arrays(x, xs[1 - k])
        won = mine > other if op == "X" else mine < other
        part = w * np.where(mine == other, .5, won)
        part = part.sum(axis=tuple(range(part.ndim - x.ndim)))
        yield part.sum(axis=tuple(i for i in range(x.ndim) if x.shape[i] == 1), keepdims=True).reshape(x.shape)
    yield from (np.zeros(x.shape) for x in xs)


def main():
    rng = np.random.default_rng(20261231)
    cases, records = [], []
    for _ in range(ROUNDS):
        op, xs = random_case(rng)
        shape = value(op, [exact(x) for x in xs]).shape
        w = np.asarray(rng.standard_normal(shape), dtype=xs[0].dtype)
        vs = [np.asarray(rng.standard_normal(x.shape), dtype=x.dtype) for x in xs]
        cases.append((op, xs, w, vs))
        records.append(bytes([xs[0].itemsize, len(op)]) + op.encode() + bytes([len(xs)]) + b"".join(map(npy, [*xs, w, *vs])))
    raw = io.BytesIO(subprocess.run(["build/slopes"], input=b"".join(records), check=True, capture_output=True).stdout)

    worst, seen = {}, {}
    for op, xs, w, vs in cases:
        got = [np.load(io.BytesIO(raw.read(int.from_bytes(raw.read(8), "little")))) for _ in range(1 + 2 * len(xs))]
        tied = op in "XN" and np.any(np.equal(*np.broadcast_arrays(*xs)))
        with localcontext() as context:
            context.prec = 100
            wide = [exact(x) for x in xs]
            y = value(op, wide).astype("f8")
            if tied:
                wants = [y, *tie_rule(op, xs, w.astype("f8"), vs)]
            else:
                wants = [y, *references(op, wide, exact(w), [exact(v) for v in vs])]
        weight, turn = np.max(abs(w), initial=0), max(np.max(abs(v), initial=0) for v in vs)
        # Each derivative of a deviation divides by it.
        size = max(1, 1 / y.min()) if op[0] == "S" else 1
        floors = [1e-3] + [weight] * len(xs) + [weight * turn * size] * len(xs)
        for name, z, want, floor in zip(["value"] + ["slope"] * len(xs) + ["second"] * len(xs), got, wants, floors, strict=True):
            assert z.dtype == xs[0].dtype and z.shape == want.shape, (op, name, z.dtype, z.shape, want.shape)
            assert np.isfinite(z).all(), (op, name)
            error = float(np.max(abs(z.astype("f8") - want), initial=0) / max(np.max(abs(want), initial=0), floor))
            assert error <= LIMITS[z.dtype], (op, name, z.dtype, [x.shape for x in xs], error)
            worst[z.dtype] = max(worst.get(z.dtype, 0), error)
        family = "ties" if tied else {"E": "einsum", "V": "variance", "S": "deviation", "C": "running total"}.get(op[0], "maximum or minimum")
        seen[family] = seen.get(family, 0) + 1
    assert not raw.read(1)
    assert len(seen) == 6
    print(f"slopes: {ROUNDS} cases agree with 100-digit differences, first and second derivatives; "
          + ", ".join(f"{count} {name}" for name, count in sorted(seen.items())) + "; "
          + ", ".join(f"{d} error at most {e:.1e}" for d, e in worst.items()))


if __name__ == "__main__":
    main()
