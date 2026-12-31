---
name: hematite
description: "NumPy-style arrays for Blood (.blood) code: f32 and f64 tensors (ndarrays) with the Hematite package. Use when a Blood program needs numerical computing, statistics, machine learning math, automatic differentiation (autograd), gradients, gradient descent, arrays, matrix multiplication, linear systems, least squares, SVD or eigenvalues, broadcasting, elementwise math, masks, argmax, row selection, row or column sums and means, variance, covariance or correlation, random arrays, .npy files, strided slices or a replacement for hand-written loops over floats. Not for quantized model weights, GPU work, or 2D/3D geometry."
---

# Hematite

CPU arrays of f32 or f64 for Blood. CI covers Blood 0.0.28. v0.2.0 also passed its tests
on macOS arm64 with 0.0.23, 0.0.25 and 0.0.26. Keep the project's `toolchain` pin.

## Add it to a project

```sh
blood pkg add github:desboisGIT/hematite@v0.4.0
blood pkg add blas   # only if you multiply matrices
```

`blood pkg search` lists first-party packages only and will not find Hematite.
Once it is added, read the installed API instead of guessing:
`blood map --sig 'hematite.*'` and `blood show hematite.View.reduce_axis`.

A complete program. Replace `demo` with your package name:

```blood
namespace demo

/// Predictions x * w + bias, for x of shape [rows, features] and w of shape [features].
fn predict(x: hematite.View<f64>, w: hematite.View<f64>, bias: f64) -> hematite.Tensor<f64> needs { blas.Blas } fails { hematite.Error, blas.Error } {
    x.matmul(w)?.view().add(hematite.Tensor.scalar<f64>(bias).view())?
}

pub fn main() fails { hematite.Error, blas.Error } {
    provide { blas.Ref } {
        let x = hematite.Tensor.from_vec<f64>([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?
        let w: Vec<f64> = [0.5, -1.0, 2.0]
        let y = predict(x.view(), hematite.View.from_slice<f64>([3], w)?, 10.0)?
        assert y.shape() == [2]
        assert y.as_slice() == [14.5, 19.0]
    }
}
```

## When the compiler refuses

| Code | Usual cause | Fix |
|---|---|---|
| `undeclared_dep` on `blas.Error` | Only Hematite was added | `blood pkg add blas` |
| `dot_call` no method `.add` on `Tensor` | Arithmetic lives on views | `a.view().add(b.view())?` |
| `invalid_operator` on `a + b` | There are no operators | Use `add`, `sub`, `mul`, `div` or `matmul` |
| `service_wiring` needs `blas.Blas` | No BLAS provider in scope | Add `needs { blas.Blas }` to helpers and `provide { blas.Ref }` in `main` |
| `unhandled_failure` on `blas.Error` | `matmul` has two error types | `fails { hematite.Error, blas.Error }` |
| `untyped_literal` in `from_vec` | No element type, or a nested list | `Tensor.from_vec<f64>(shape, [1.0, 2.0])` with one flat row-major list |
| `type_argument` on a method | An earlier array has no element type | Name it where the array is created: `Tensor.zeros<f32>([2, 3])` |
| `use_after_move` on a view | A list literal such as `[x, y]` takes the views | Write `[a.view(), b.view()]` from the owners |
| `view_escapes` | Returning a view of a local | Return the `Tensor`, or `to_tensor()` |

Use another package for broader SciPy-style routines
([blood-numerics](https://github.com/gamenerds/blood-numerics)) or
2D/3D geometry (`blood pkg add math`).

## Find the call

`x`, `y`, `a`, `b` and `limit` are views. Results are new tensors unless noted.

| Need | Call |
|---|---|
| Math on every value | `x.sqrt()`, `x.exp()`, `x.log()`, `x.pow(2.0)`, `x.abs()`, `x.clip(0.0, 1.0)?` |
| Column means that broadcast back | `x.reduce_axis(0, .Mean, .Keep)?` |
| Spread per column, sample estimate | `x.stddev_axis(0, 1)?`, `x.variance_axis(0, 1)?` |
| Column covariance or correlation | `x.covariance()?`, `x.correlation()?` |
| Position of the largest value | `x.argmax()?` gives u64, `x.argmax_axis(1)?` gives `Indices` |
| Condition, then choose | `x.compare(.Gt, limit)?.where(x, y)?` |
| Find or replace bad values | `x.is_finite().all()`, `x.is_finite().where(x, y)?` |
| Rows by position or by mask | `x.take(0, [2, 0])?`, `x.keep(0, mask)?` |
| Matching values as one list | `x.select_where(mask)?` |
| Write into part of tensor `t` | `t.assign([rows, columns], x)?`, `t.fill([rows], 0.0)?` with `Slice` values |
| Change element type | `x.convert<f64, f32>()` |
| Solve a x = b, or fit it | `a.solve(b)?`, `a.least_squares(b)?.x` |
| Factor a matrix | `a.qr()?`, `a.svd()?`, `a.cholesky()?`, `a.eigen_symmetric()?` |
| Gradient of a loss for weights `w` | See [gradients](#gradients) |
| Join or stack tensors `a`, `b` | `hematite.concatenate([a.view(), b.view()], 0)?`, `hematite.stack([a.view(), b.view()], 0)?` |
| Ranges and random values | `Tensor.arange<f64>(0, 10)?`, `Tensor.linspace<f64>(0.0, 1.0, 5)?`, `Tensor.normal<f32>([2, 3], mut rng)?` |
| Starting weights of a layer, `[inputs, outputs]` | `Tensor.he_normal<f32>([784, 128], mut rng)?` before relu, `Tensor.xavier_uniform<f32>([784, 128], mut rng)?` before tanh or sigmoid |
| NumPy file bytes | `Tensor.from_npy<f64>(bytes)?`, `x.to_npy()?` |

Math methods return a `Tensor`, so chain through `.view()`:
`x.abs().view().reduce(.Max)?`. Variance divides by n unless you pass
`1`. Covariance divides by n - 1.

## Gradients

`hematite.Graph` records operations and returns exact gradients. A function that takes the graph as `mut g: hematite.Graph<f64>`
can build any loss:

```text
let g = hematite.Graph.new<f64>()
let w = g.input(weights.view())
let error = g.sub(g.matmul(g.input(inputs.view()), w)?, g.input(targets.view()))?
let loss = g.reduce(g.mul(error, error)?, .Mean)?
let slope = g.value(g.gradient(loss, [w])?[0])?
weights = weights.view().sub(slope.mul(rate.view())?.view())?
```

- `weights` is an owned tensor, and `rate` a one-value tensor from `Tensor.scalar<f64>(0.1)`. Make a new graph for each step.
- Graph operations take nodes, not views. Turn data and constants into nodes with `g.input(view)`.
- `gradient` needs a `blas` provider even without a product, and the loss must hold one value.
- Test your own function with `hematite.check_gradient(weights.view(), |mut g, w| ...)?`. In f64, `error` should be below 1e-4.

## Not in v0.4

- No neural network layers, optimizers, sort or matrix printing. Loop over `tensor.as_slice()`, which is row-major.
- `Tensor.as_slice()` returns `[T]`. `View.as_slice()` returns
  `Option<[T]>`, because a view may not be contiguous.
- `covariance()` is accurate but slow for many columns. Use
  `covariance_blas()` with a native provider when that matters.

## Choose a representation

- Transfer a dense Vec with `hematite.Tensor.from_vec<f64>(shape, move values)?`
  or borrow the buffer with `hematite.View.from_slice<f64>(shape, values)?`.
  Save the owner before creating a view. Shapes are u64. Signed axes
  and coordinates are i64. A scalar has shape `[]`.
- Arithmetic and transforms are View methods. Use `a.view().mul(b.view())?`
  for elementwise multiplication and `matmul` for contraction. Use
  `reduce_axis(axis, .Mean, .Keep)?` for broadcastable means.
- A view owns metadata only. For independent values use `to_tensor()`.
  For reuse, prepare views outside the loop and pass a separate owner to
  `apply_into` or `matmul_into`. The output shape must match exactly.
- Read [the contracts](https://github.com/desboisGIT/hematite/blob/v0.4.0/docs/API.md) for negative slices, empty groups,
  reshape failures, signed zero and nonfinite inputs. Propagate typed errors.
- When replacing hand-written loops, use the tested translations in
  [the cookbook](https://github.com/desboisGIT/hematite/blob/main/docs/COOKBOOK.md) and check its list of cases to leave alone.
- For large products without FFI, `provide { hematite.Portable }`. For small ones start with [blas.Ref](https://github.com/desboisGIT/hematite/blob/v0.4.0/examples/main.blood). Accelerate and OpenBLAS use
  [a trusted application root](https://github.com/desboisGIT/hematite/blob/v0.4.0/examples/native/main.blood). Preserve the
  consumer's FFI policy. Keep the library itself free of FFI.
