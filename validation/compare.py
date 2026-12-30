"""Independent differential tests. Requires NumPy and the release validation binary."""

import argparse
import collections
import json
import math
from pathlib import Path
import subprocess

import numpy as np


def operand(data, order=None, span=None):
    """Return a serialized input and the independently transformed NumPy view."""
    base = np.asarray(data, dtype=np.float64)
    if order is None:
        order = list(range(base.ndim))
    view = base.transpose(order)
    if span is not None:
        key = [slice(None)] * base.ndim
        key[span["axis"]] = slice(span["start"], span["stop"], span["step"])
        view = view[tuple(key)]
    return dict(shape=list(base.shape), bits=base.ravel().view(np.uint64).tolist(),
                order=order, span=span), view


ZERO = operand(0.0)


def case(op, a, expected, b=ZERO, *, axis=0, keep=False, check="exact"):
    want = np.asarray(expected, dtype=np.float64)
    spec = dict(op=op, left=a[0], right=b[0], axis=axis, keep=keep, target=list(want.shape))
    return spec, want, check


def corpus(seed, rounds):
    rng = np.random.default_rng(seed)

    def choose(n):
        return int(rng.integers(n))

    def shape(rank, limit=5):
        return [choose(limit) for _ in range(rank)]

    def arbitrary_view(dims, *, sliced=False):
        order = rng.permutation(len(dims)).tolist()
        original = [dims[i] for i in np.argsort(order)]
        span = None
        if dims and (sliced or choose(3) == 0):
            axis = choose(len(dims))
            if sliced:
                bounds = [None, -30, -4, -1, 0, 1, 4, 30, -(2**63), 2**63 - 1]
                span = dict(axis=axis - len(dims), start=bounds[choose(len(bounds))],
                            stop=bounds[choose(len(bounds))], step=[-3, -1, 1, 2][choose(4)])
            else:
                # Preserve the requested extent but force a negative or non-unit stride.
                step = [-2, 2, -1][choose(3)]
                original[order[axis]] *= abs(step)
                span = dict(axis=axis, start=None, stop=None, step=step)
        return operand(rng.standard_normal(original), order, span)

    def compatible(dims):
        tail = dims[choose(len(dims) + 1):]
        return [1 if choose(3) == 0 else d for d in tail]

    for _ in range(rounds):
        v = arbitrary_view(shape(1 + choose(5)), sliced=True)
        yield case("copy", v, v[1])
        dims = shape(choose(6))
        a = arbitrary_view(compatible(dims))
        b = arbitrary_view(compatible(dims))
        yield case("broadcast", a, np.broadcast_to(a[1], dims))
        for op, fn in (("add", np.add), ("sub", np.subtract),
                       ("mul", np.multiply), ("div", np.divide)):
            yield case(op, a, fn(a[1], b[1]), b)

        dims = [1 + choose(5) for _ in range(1 + choose(4))]
        axis = choose(2 * len(dims)) - len(dims)
        keep = bool(choose(2))
        a = arbitrary_view(dims)
        yield case("total", a, np.sum(a[1]), check="close")
        for op, fn in (("sum", np.sum), ("mean", np.mean), ("min", np.min), ("max", np.max)):
            want = fn(a[1], axis=axis, keepdims=keep)
            yield case(op, a, want, axis=axis, keep=keep,
                       check="close" if op in ("sum", "mean") else "exact")

        # Cover vector-vector, vector-matrix, matrix-vector and stacked products.
        for left_vector, right_vector in ((True, True), (True, False), (False, True), (False, False)):
            batches = shape(choose(4), 4)
            m, n, k = shape(3, 10)
            x = [k] if left_vector else compatible(batches) + [m, k]
            y = [k] if right_vector else compatible(batches) + [k, n]
            a, b = arbitrary_view(x), arbitrary_view(y)
            yield case("matmul", a, np.matmul(a[1], b[1]), b, check="close")

    # Exact sign checks also cover subnormal arithmetic and propagation of infinity.
    a = operand([0.0, -0.0, 1.0, -1.0, 2.0**-1022, np.inf, np.nan, -np.inf, -0.0])
    b = operand([-0.0, 1.0, -0.0, 0.0, 2.0, np.inf, 2.0, -1.0, -3.0])
    with np.errstate(all="ignore"):
        for op, fn in (("add", np.add), ("sub", np.subtract),
                       ("mul", np.multiply), ("div", np.divide)):
            yield case(op, a, fn(a[1], b[1]), b)

    # Well-defined cancellation corpus. Surround a small vector of dyadic
    # fractions with opposite large powers of two. Exact sum remains representable.
    for i in range(max(128, rounds)):
        big = math.ldexp((-1.0)**i, 80 + choose(850))
        small = rng.integers(-10000, 10001, size=1 + choose(64)) / 4096.0
        data = np.concatenate(([big], small, [-big]))
        yield case("total", operand(data), math.fsum(data), check="fsum")


def validate(got, expected, check):
    if tuple(got["shape"]) != expected.shape:
        raise AssertionError(f'wrong shape {got["shape"]}, expected {expected.shape}')
    actual = np.asarray(got["bits"], dtype=np.uint64).view(np.float64).reshape(expected.shape)
    if check == "close":
        if not np.all(np.isfinite(actual)):
            raise AssertionError("unexpected nonfinite output")
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=False)
    elif check == "fsum":
        if not math.isclose(actual.item(), expected.item(), rel_tol=0.0,
                            abs_tol=2 * math.ulp(expected.item())):
            raise AssertionError(f"sum {actual} differs from math.fsum {expected}")
    else:
        # NaN payloads are unspecified. Compare all remaining bits including signed zero.
        nan = np.isnan(expected)
        np.testing.assert_array_equal(np.isnan(actual), nan)
        np.testing.assert_array_equal(actual[~nan].view(np.uint64), expected[~nan].view(np.uint64))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/validate"))
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--rounds", type=int, default=128)
    parser.add_argument("--case", type=int, help="replay a single zero-based corpus index")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    cases = list(enumerate(corpus(args.seed, args.rounds)))
    if args.case is not None:
        cases = [cases[args.case]]
    print(f"NumPy {np.__version__}, seed {args.seed}, rounds {args.rounds}")
    for provider in ("ref", "native"):
        selected = [(i, s, w, c) for i, (s, w, c) in cases
                    if provider == "ref" or s["op"] == "matmul"]
        if not selected:
            continue
        payload = "".join(json.dumps(s, separators=(",", ":")) + "\n" for _, s, _, _ in selected)
        run = subprocess.run([args.binary.resolve(), provider], input=payload, text=True,
                             stdout=subprocess.PIPE, timeout=120)
        rows = run.stdout.splitlines()
        if run.returncode or len(rows) != len(selected):
            index = selected[min(len(rows), len(selected) - 1)][0]
            raise RuntimeError(f"{provider} exit {run.returncode}, {len(rows)} responses, near case {index}")
        for (i, spec, want, check), row in zip(selected, rows, strict=True):
            try:
                validate(json.loads(row), want, check)
            except Exception as exc:
                raise AssertionError(f"{provider} {spec['op']}, replay --seed {args.seed} "
                                     f"--rounds {args.rounds} --case {i}") from exc
        counts = collections.Counter(c for _, _, _, c in selected)
        print(f"{provider}: {len(rows)} passed {dict(counts)}")


if __name__ == "__main__":
    main()
