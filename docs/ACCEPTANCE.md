# v0.1 release contract

Recorded on 2026-12-30 after a shape and view prototype and before writing
arithmetic, reductions, matrix dispatch, benchmarks or CI. These gates also
apply to the prototype. Record changes to these criteria and the reason in
[the engineering log](ENGINEERING.md) before applying them.

## Scope

A CPU library for dense, row-major f64 owners and read-only borrowed views.
Include checked shape arithmetic, signed indexing and slicing, axis permutation,
reshape, broadcasting, four binary operations, total and single-axis reductions
and vector, matrix and batched products. Use Blood SIMD where measurements
justify it. Use the existing Blood BLAS service for reference and native execution.
Exclude GPU, automatic differentiation, other dtypes, general linear solvers,
I/O formats, random generators and mutable overlapping views from this release.

## Pass conditions

1. **Build.** Pin the compiler and dependencies. On Blood 0.0.28, check and
   lint the entire workspace with zero errors or warnings. Run all tests in
   development and release modes and a guarded native run. No skipped or
   quarantined failures in the applicable suite. Confirm a deliberately escaping
   view is rejected in a separate negative compile check.
2. **Properties.** Exercise at least 256 seeds per generated Blood property in
   release mode. Include odd SIMD tails, singleton and zero extents, negative
   strides, rank-zero, invalid axes, dimension overflow and mismatched shapes.
   Verify failed validation preserves output. Test reference and native BLAS
   with the same nontrivial inputs.
3. **Independent accuracy.** Compare complete shapes and values against NumPy
   on at least 1,000 deterministic generated examples, including noncontiguous
   layouts, empty contractions, vector promotion and broadcast batches. Check
   both BLAS providers. Require exact finite values for copies, permutations
   and basic elementwise arithmetic. For reductions and products on bounded
   random inputs require relative and absolute tolerances of 1e-12 each.
   Compare compensated sums with Python math.fsum on at least 100 cancellation
   cases, within two ulps for the stated corpus. Test NaN, infinity, signed
   zeros and empty reductions explicitly. Preserve failing seeds as regressions.
4. **Performance.** Profile before optimizing. Benchmark release kernels and
   NumPy on the same host, dtype, shapes and thread settings. Include direct
   native BLAS and the portable provider for matrix work. Verify results before
   timing, warm up, collect at least seven samples and publish raw observations,
   median, spread, sizes, environment and allocation policy. Investigate every
   measured gap above 2× against the relevant baseline. Keep extra complexity
   only with a repeatable gain or a correctness benefit. There is no required
   win over NumPy.
5. **Usability.** Compile and run every complete Blood example in the docs.
   Exercise a separate consumer using a Git package pin, including a clean
   install of the published tag. Document API, failure modes, ownership,
   precision limits, FFI trust, repro commands, measured tradeoffs and gaps.
   Ship an agent guide.
6. **Publication.** Run hosted CI on Linux x86-64 with OpenBLAS and macOS
   arm64 with Accelerate. Require green checks on the release commit before
   tagging v0.1.0, verify the remote tag and repeat the independent consumer
   check. Submit only relevant directory changes that satisfy their rules.
   Do not treat submission as acceptance. Record any permission blockers
   explicitly. Do not claim cross-platform verification without actual jobs.

Numerical comparisons check shape before values and reject unexpected
nonfinite results. Release evidence belongs in the engineering log and
benchmark report. Actual memory exhaustion is a runtime limit, outside the
recoverable shape-validation contract.
