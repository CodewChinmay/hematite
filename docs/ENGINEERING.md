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
