"""Common input and result schema for the Blood differential tester."""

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


def case(op, a, expected, b=ZERO, *, axis=0, keep=False, check="exact", params=()):
    want = np.asarray(expected, dtype=np.uint64 if check == "uint" else np.float64)
    spec = dict(op=op, left=a[0], right=b[0], axis=axis, keep=keep,
                target=list(want.shape), params=params)
    return spec, want, check
