---
name: hematite
description: Use or maintain the Hematite f64 tensor package for Blood. Use for borrowed views, broadcasting, reductions, BLAS provider wiring, validation and kernel performance work in .blood projects using hematite.
---

# Hematite

Use Blood 0.0.28. In an existing consumer, check `blood pkg info hematite`
and `blood map --sig 'hematite.*'` before suggesting an API. For a new
dependency, follow the [installation instructions](README.md#install).
Keep the project's compiler and dependency pins explicit.

## Choose a representation

- Transfer a dense Vec with `hematite.Tensor.from_vec(shape, move values)?`
  or borrow the buffer with `hematite.View.from_slice(shape, values)?`.
  Save the owner before creating a view. Shapes are u64. Signed axes
  and coordinates are i64. A scalar has shape `[]`.
- Arithmetic and transforms are View methods. Use `a.view().mul(b.view())?`
  for elementwise multiplication and `matmul` for contraction. Use
  `reduce_axis(axis, .Mean, .Keep)?` for broadcastable means.
- A view owns metadata only. For independent values use `to_tensor()`.
  For reuse, prepare views outside the loop and pass a separate owner to
  `apply_into` or `matmul_into`. The output shape must match exactly.
- Read [the contracts](docs/API.md) for negative slices, empty groups,
  reshape failures, signed zero and nonfinite inputs. Propagate typed errors.
- When replacing hand-written loops, use the tested translations in
  [the cookbook](docs/COOKBOOK.md) and check its list of cases to leave alone.
- Start with [blas.Ref](examples/main.blood). Accelerate and OpenBLAS use
  [a trusted application root](examples/native/main.blood). Preserve the
  consumer's FFI policy. Keep the library itself free of FFI.

## Modify and check

Run `blood pkg fetch`, then `blood test` while iterating. Before shipping
run `make verify` on a committed checkout. Its external consumer tests
the current Git HEAD. Run `make compare ROUNDS=1024` for more cases.
Replay oracle failures using the seed, round count and case index emitted
by [the validator](validation/compare.py). Add a failing case as a Blood
regression before fixing a kernel.

Keep checked shape creation in tensor.blood, slice invariants in
view.blood, and broadcasting in broadcast.blood. For kernel edits
test empty shapes, offsets, singleton and negative strides, SIMD tails,
nonfinite values and output reuse. Preserve sum compensation and call
Blood's existing BLAS service. Follow [the release gates](docs/ACCEPTANCE.md)
and [measurement protocol](benchmarks/README.md). Record findings,
including unsuccessful experiments, in [the log](docs/ENGINEERING.md).
