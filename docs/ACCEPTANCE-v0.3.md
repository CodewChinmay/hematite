# v0.3 release contract

Written on 2026-12-30 before any v0.3 library code. The only earlier work was a
throwaway prototype of one generic addition, described in the [log](ENGINEERING.md).
Keep the [v0.1](ACCEPTANCE.md) and [v0.2](ACCEPTANCE-v0.2.md) guarantees. Record any change to these
criteria and the reason in the log before applying it.

## Scope

1. **Portable products.** `hematite.Portable`, a provider of Blood's `blas.Blas` service written in Blood,
   with packed SIMD kernels for f32 and f64 products. Any program that uses `blas` can choose it, with or
   without Hematite arrays. No FFI, no capabilities, one thread.
2. **Two element types.** `Tensor<T>` and `View<T>` for f32 and f64 from one implementation. Integer and
   complex arrays, and mixing types in one operation, stay out.
3. **Indexing.** Select positions along an axis by index and by mask, and write a view into a slice of a tensor.
4. **Linear algebra.** Solve, least squares, QR, SVD and symmetric eigenvalues, as part of `hematite`. Reuse
   blood-numerics' solvers, pinned to a release. That package has no dependencies, capabilities or FFI.
   *Changed on 2026-12-30:* first planned as a separate package. See the [log](ENGINEERING.md).

Defer automatic differentiation, neural networks, GPU, sparse arrays, threads and fancy index broadcasting.

## Acceptance checks

1. **Correctness.** Everything in the v0.2 correctness check, on both element types where they apply. Every
   v0.2 test passes for f64 after adding type arguments only, with identical bits.
2. **Products.** Compare `hematite.Portable` with exact integer products for every shape up to 14 × 14 × 18 in all
   four transpose pairs, with padding and with `alpha` and `beta` each in {0, 1, other}. Compare random products with
   NumPy to 1e-12 relative error for f64 and 1e-5 for f32, scaled by the product of absolute values. Same
   validation errors as `blas.Ref`, before any write. Bytes outside the output matrix never change.
3. **f32 accuracy.** Compare with NumPy f32 and with exact fractions rounded once. State tolerances per operation.
4. **Speed.** On the M4, portable f64 products at n = 512 take at most a tenth of the `blas.Ref` time, and no size from
   1 to 64 is slower than `blas.Ref` by more than 10%. No f64 kernel regresses by more than 10% against
   v0.2. f32 elementwise kernels are at least 1.5 times as fast as f64 on large arrays.
5. **Linear algebra.** Residuals within a small multiple of machine precision times the condition number, checked
   against NumPy. Singular, nonconverging and badly shaped inputs return typed errors and never trap.
6. **Applications.** A multi-variable regression from CSV and an f32 network, both without FFI and without
   hand-written matrix loops. A migration guide that takes a v0.2 program to v0.3, tested on our own examples.
7. **Release.** The v0.2 release check, plus an f32 path and the portable provider in CI on both systems.
