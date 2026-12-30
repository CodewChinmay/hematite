# From loops to Hematite

Common f64 loops and the call that replaces each one. Every row has a
passing test with the same name in
[cookbook_tests.blood](../examples/cookbook_tests.blood). In the table `a`,
`b` and `x` are views, from `tensor.view()` or
`hematite.View.from_slice(shape, values)?`. All calls exist in v0.1.0.

| The loop computes | Use | Test |
|---|---|---|
| `c[i][j] += a[i][l] * b[l][j]` | `a.matmul(b)?` | matrix product |
| `y[i] += a[i][j] * x[j]` | `a.matmul(x)?` | matrix times vector |
| `y[i] = x[i] * s` | `x.mul(hematite.Tensor.scalar(s).view())?` | scale every value |
| `y[i][j] = x[i][j] - mean[j]` | `x.sub(x.reduce_axis(0, .Mean, .Keep)?.view())?` | subtract column means |
| a column gathered into a new Vec | `x.select(1, j)?` | one column without copying |
| `d[i] = x[i + 1] - x[i]` | slice twice, then `sub` | differences between neighbours |
| the same operation into one buffer | `a.apply_into(.Add, b, mut out)?` | reuse one output |

For distances between two sets of points, see the complete
[nearest-type example](../examples/nearest.blood). Run it with
`blood run --release examples.nearest.main`.

## Before you replace a loop

- **Results can change in the last digits.** `.Sum` and `.Mean` compensate
  for rounding, and BLAS may reorder additions. If your tests compare exact
  bits with a plain left-to-right loop, keep the loop or agree on a tolerance.
- **Small fixed sizes rarely benefit.** Each view allocates its shape and
  strides, so a 3 x 3 product in an inner loop is better as a fixed array.
  The first-party `math` package covers small geometry types.
- **`blas.Ref` is a reference, not a fast path.** It suits small products
  and tests. Large ones need a native provider, which means the application
  has to allow FFI. See [Choosing a backend](../README.md#choosing-a-backend).
- **Broadcasting stores the intermediate.** Pairwise distances between n
  and k points in d dimensions allocate n * k * d values, twice. For
  large inputs, process the points in batches.
- **Only f64 is supported.** Converting f32 or quantized model weights to
  f64 costs memory and gains nothing. Look at a library built for them.
- **Check the compiler.** CI covers Blood 0.0.28. v0.1.0 also passed local
  checks on macOS arm64 with 0.0.23, 0.0.25 and 0.0.26.
