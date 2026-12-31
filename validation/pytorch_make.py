"""Make pytorch.npz, the reference numbers for pytorch.py. This is the only file here that needs PyTorch, and CI does not run it.

Run it from the repository root, in a virtual environment with torch and numpy: `python validation/pytorch_make.py`. The numbers in the
repository come from PyTorch 2.16.0 on the CPU of an Apple M4. PyTorch works in f64. Every input is also an f32 number, so both types
of Hematite start from the same values. `w` weighs the result, and the weights that start with `d` weigh its slopes.
"""

import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

OUT = {}


def draw(shape, scale=1.0, shift=0.0):
    return (torch.randn(shape, dtype=torch.float32) * scale + shift).double()


def keep(case, **arrays):
    for name, x in arrays.items():
        # Hematite reads row-major arrays only.
        OUT[f"{case}/{name}"] = np.array(x.detach().numpy() if torch.is_tensor(x) else x, dtype=np.float64, order="C")


def slopes(case, inputs, y):
    """Slopes of sum(w y) for each input, and the slopes of the sum of those, weighed by d."""
    w = draw(y.shape)
    names, xs = list(inputs), list(inputs.values())
    first = torch.autograd.grad((y * w).sum(), xs, create_graph=True)
    given = [draw(x.shape) for x in xs]
    second = torch.autograd.grad(sum((s * d).sum() for s, d in zip(first, given)), xs, allow_unused=True)
    keep(case, w=w, y=y, **inputs)
    for name, d, s, b in zip(names, given, first, second):
        keep(case, **{"d" + name: d, "slope_" + name: s, "bend_" + name: torch.zeros_like(s) if b is None else b})


def attention():
    causal = torch.ones(4, 4, dtype=torch.bool).tril()
    cases = [
        # Leading axes of queries, keys and values, then places, others, width, channels, mask and the size of the queries.
        ((), (), (), 3, 5, 4, 2, None, 1.0),
        ((2, 3), (2, 3), (2, 3), 4, 4, 2, 2, causal, 1.0),
        ((2, 1), (3,), (2, 3), 3, 4, 2, 1, None, 1.0),
        ((2, 2), (2, 2), (2, 2), 3, 5, 3, 2, torch.rand(2, 1, 1, 5) < 0.6, 1.0),
        ((1,), (1,), (1,), 4, 3, 2, 3, torch.tensor([[True, False, True], [False] * 3, [True] * 3, [False, True, False]]), 1.0),
        ((2,), (), (2,), 1, 1, 1, 1, None, 1.0),
        ((2,), (2,), (2,), 3, 4, 3, 2, torch.rand(2, 3, 4) < 0.7, 30.0),
        ((), (), (), 3, 4, 2, 2, None, 1e6),
    ]
    for i, (a, b, c, places, others, width, channels, mask, scale) in enumerate(cases):
        q, k, v = draw((*a, places, width), scale), draw((*b, others, width)), draw((*c, others, channels))
        xs = {name: x.requires_grad_() for name, x in (("q", q), ("k", k), ("v", v))}
        with sdpa_kernel(SDPBackend.MATH):
            y = F.scaled_dot_product_attention(q, k, v, mask)
        slopes(f"attention{i}", xs, y)
        if mask is not None:
            keep(f"attention{i}", mask=mask)


def batches():
    cases = [((5, 3), 1.0, 0.0, 1e-5), ((2, 4), 0.01, 0.0, 1e-5), ((6, 2), 1.0, 1000.0, 1e-3), ((3, 2, 4), 1.0, 0.0, 0.1),
             ((2, 3, 3, 2), 1.0, 5.0, 1e-5), ((1, 2, 3, 4), 100.0, 0.0, 1e-5)]
    for i, (shape, scale, shift, epsilon) in enumerate(cases):
        x = draw(shape, scale, shift).requires_grad_()
        channels = shape[1]
        small = [1, channels] + [1] * (len(shape) - 2)
        # With a momentum of 1 the running values are those of the batch.
        mean, variance = torch.zeros(channels).double(), torch.ones(channels).double()
        slopes(f"batch{i}", {"x": x}, F.batch_norm(x, mean, variance, training=True, momentum=1.0, eps=epsilon))
        keep(f"batch{i}", epsilon=epsilon, mean=mean.reshape(small), variance=variance.reshape(small),
             saved=F.batch_norm(x, mean, variance, training=False, eps=epsilon))


def modules():
    """Weights of whole PyTorch modules, moved as docs/TRAINING.md says."""
    width, heads = 6, 2
    layer = torch.nn.MultiheadAttention(width, heads, bias=False, batch_first=True).double()
    x = draw((2, 4, width))
    causal = torch.ones(4, 4, dtype=torch.bool).tril()
    # This module wants the opposite mask: true where a place is hidden.
    y, _ = layer(x, x, x, attn_mask=~causal, need_weights=False)
    q, k, v = layer.in_proj_weight.chunk(3)
    moved = {n: t.T.reshape(width, heads, width // heads) for n, t in (("wq", q), ("wk", k), ("wv", v))}
    keep("heads", x=x, y=y, **moved, wo=layer.out_proj.weight.reshape(width, heads, width // heads))

    norm = torch.nn.BatchNorm2d(3).double()
    with torch.no_grad():
        norm.weight.copy_(draw(3))
        norm.bias.copy_(draw(3))
    x, later = draw((4, 3, 2, 2)), draw((1, 3, 2, 2))
    small = (1, 3, 1, 1)
    keep("image", x=x, later=later, scale=norm.weight.reshape(small), shift=norm.bias.reshape(small), y=norm(x))
    norm.eval()
    keep("image", mean=norm.running_mean.reshape(small), variance=norm.running_var.reshape(small), later_y=norm(later))


def main():
    torch.manual_seed(20261231)
    attention()
    batches()
    modules()
    np.savez_compressed("validation/pytorch.npz", **OUT)
    print(f"PyTorch {torch.__version__}: {len(OUT)} arrays", file=sys.stderr)


if __name__ == "__main__":
    main()
