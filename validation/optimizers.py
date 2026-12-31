"""Compare 100 steps of each optimizer with NumPy.

The library updates running averages. Here each average is written out as one weighted sum over
all earlier gradients, in f64, so the two do not share a recurrence. The log in docs/ENGINEERING.md
records a comparison of `trajectory` with torch.optim.
"""

import io
import subprocess

import numpy as np

STEPS = 100
SHAPES = ((7, 5), (3,), (), (2, 0), (2, 3, 4), (1, 33))
LIMITS = {np.float64: 1e-12, np.float32: 1e-5}
# Rule (0 for gradient descent), rate, momentum or beta1, beta2, epsilon.
CASES = {
    "gradient descent": (0, 0.05, 0.0, 0.0, 1.0),
    "momentum": (0, 0.05, 0.9, 0.0, 1.0),
    "Adam": (1, 0.001, 0.9, 0.999, 1e-8),
    "Adam, other settings": (1, 0.03, 0.7, 0.95, 1e-3),
    "Adam without memory": (1, 0.01, 0.0, 0.0, 1e-8),
}


def weighted(decay, g):
    """For each step n, the sum of decay^(n - i) g_i over the steps i <= n."""
    age = np.subtract.outer(np.arange(len(g)), np.arange(len(g)))
    return np.tensordot(np.where(age >= 0, decay ** np.maximum(age, 0), 0.0), g, 1)


def trajectory(settings, start, gradients):
    """The weight after each step."""
    rule, rate, a, b, epsilon = settings
    g = gradients.astype(np.float64)
    if rule == 0:
        moves = weighted(a, g)
    else:
        n = np.arange(1, len(g) + 1).reshape((-1,) + (1,) * start.ndim)
        mean = (1 - a) * weighted(a, g) / (1 - a ** n)
        square = (1 - b) * weighted(b, g * g) / (1 - b ** n)
        moves = mean / (np.sqrt(square) + epsilon)
    return start.astype(np.float64) - rate * np.cumsum(moves, axis=0)


def problem(rng, dtype):
    """Start values, and gradients whose sizes differ between elements and between steps."""
    for shape in SHAPES:
        size = np.exp(rng.uniform(-6, 2, shape)) * np.exp(rng.uniform(-1, 1, (STEPS,) + shape))
        yield (np.asarray(rng.standard_normal(shape), dtype=dtype),
               np.asarray(rng.standard_normal((STEPS,) + shape) * size, dtype=dtype))


def probe(settings, dtype, weights):
    def packed(x):
        out = io.BytesIO()
        np.save(out, x)
        return len(out.getvalue()).to_bytes(8, "little") + out.getvalue()

    head = np.array([dtype().itemsize, *settings], dtype=np.float64)
    data = packed(head) + b"".join(packed(x) for pair in weights for x in pair)
    raw = subprocess.run(["build/optimizers"], check=True, capture_output=True, input=data).stdout
    out = []
    while raw:
        size = int.from_bytes(raw[:8], "little")
        out.append(np.load(io.BytesIO(raw[8:8 + size])))
        raw = raw[8 + size:]
    assert len(out) == STEPS * len(weights)
    return [np.stack(out[k::len(weights)]) for k in range(len(weights))]


def error(got, want):
    assert got.shape == want.shape, (got.shape, want.shape)
    e = np.abs(got - want) / np.maximum(1, np.abs(want))
    assert np.isfinite(e).all()
    return float(np.max(e, initial=0.0))


def main():
    rng = np.random.default_rng(20261231)
    failed = False
    for dtype, limit in LIMITS.items():
        for name, settings in CASES.items():
            weights = list(problem(rng, dtype))
            results = probe(settings, dtype, weights)
            assert all(r.dtype == dtype for r in results)
            worst = max(error(r, trajectory(settings, *w)) for r, w in zip(results, weights))
            failed |= worst > limit
            print(f"  {name}, {dtype.__name__}: {worst:.2g}, limit {limit:g}")
    assert not failed, "an optimizer differs from NumPy"
    print(f"optimizers: {STEPS} steps of {len(CASES)} settings on {len(SHAPES)} weights in f64 and f32 passed")


if __name__ == "__main__":
    main()
