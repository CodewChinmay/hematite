# Engineering log

Chronological decisions, experiments and failures for [v0.1](ACCEPTANCE.md).
Times are UTC. A local pass describes a single machine unless stated otherwise.

## 2026-12-30 · 11:37–11:43 · Scope and prototype

- Read the [Blood skill](https://github.com/anomalyco/blood/blob/v0.0.28/skills/blood/SKILL.md),
  style rules, package guide, first-party catalog and contribution policy.
  Used the official macOS arm64 archive, verified against the release SHA-256.
  The toolchain reports Blood 0.0.28, compiler 43475fb3. First-party packages
  resolve at c3b7430d145ebedb7248e0b92a86780d14c8c211.
- [nd](https://github.com/gamenerds/blood-numerics/tree/main/nd) covers a
  wide range of NumPy operations. Its published semantics copy slices and
  terminate on incompatible shapes. [blood-tensor](https://github.com/0xZKnw/blood-tensor)
  covers checked f32 CPU tensors. Focus here on fallible f64 views and
  selectable providers. Reuse [blas](https://github.com/anomalyco/blood/tree/v0.0.28/pkg/blas)
  for dense kernels and std.simd for lanes. Keep native FFI outside the
  library package. No attempt to duplicate FFT, solvers, model loading or RNG.
- Prototype used borrowed element slices and owned shape/stride metadata.
  Explicitly constraining every view transform to borrow its receiver
  refused otherwise valid chains on temporary views. Letting Blood infer the
  returned borrow fixed composition. A separate invalid function returning
  a view of a local tensor was rejected with view_escapes. Preserve this
  check in CI.
- Eight prototype tests passed locally. A release sweep passed 150 generated
  transpose/slice cases. This was exploratory. The release gates were
  recorded here before further implementation.
- No external PRs to anomalyco/blood per [CONTRIBUTING](https://github.com/anomalyco/blood/blob/v0.0.28/CONTRIBUTING.md).
  Community directories have their own rules. Several unrelated projects
  share the name Hematite. Use the full Git URL to disambiguate.

## 2026-12-30 · 11:44–11:48 · Scalar baseline and outside judges

- Implemented checked four-operation broadcasting and an output reuse path,
  Neumaier summation, NaN-propagating IEEE extrema, vector promotion and
  batched matrix products. Slice syntax on a mutable output produces an
  immutable borrow in Blood. Passing the owned Vec internally and taking
  slice_mut gives BLAS an actual exclusive batch slice.
- 25 tests passed locally in dev, release and guarded native modes. The four
  generated properties passed 256 release seeds each. Fixed an early weak
  negative test that could have missed an unexpected success.
- NumPy 2.6.0 differential run, seed 20261230 and 128 rounds. The reference
  process passed 1,028 exact cases, 896 tolerance comparisons and 128
  cancellation comparisons to math.fsum. The native process passed the same
  512 matrix cases with Accelerate. The bridge exchanges u64 bits, so signed
  zero and unrounded operands survive the JSON round trip.
- The example compiled in release mode and printed four 8s. The core has no
  host capabilities. The validation executable opts into trusted CBLAS.

## 2026-12-30 · 11:50 · CI bootstrap

[The first hosted run](https://github.com/desboisGIT/hematite/actions/runs/52743888490)
passed on macOS. Linux stopped before extraction. I copied the arm64 checksum
into the x86-64 matrix row. The revised workflow looks up each full filename
in a checked-in subset of the official release checksums. Verification
remains mandatory.
