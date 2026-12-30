# v0.2 release contract

Set before v0.2 implementation on 2026-12-30. The starting tree is
[ddb6256](https://github.com/desboisGIT/hematite/commit/ddb62561207785a60b66c2a8462c65bde43cfe84).
Keep [v0.1 guarantees](ACCEPTANCE.md) and its regression suite. Record
any change to these criteria and the reason in the [log](ENGINEERING.md)
before applying it.

## Scope

Build three small scientific applications in Blood. Keep the CPU f64
ownership model and the pinned Blood 0.0.28 BLAS service. Reuse Blood's
math, random and CSV facilities. New data representations are limited
to boolean masks and integer indices. Keep the library free of FFI and
host capabilities. Defer general dtypes, fancy indexing, solvers,
automatic differentiation, neural networks and GPU work.

- Required coverage includes elementwise math, broadcast comparisons
  and selection, finite and NaN masks, checked sequences and like-shaped
  arrays, concatenate, stack, singleton axes, variance and standard
  deviation with degrees of freedom, covariance and correlation.
- Include seeded uniform and normal samples, clip, first differences,
  cumulative sums, extrema indices, CSV integration and safe NumPy
  exchange. Limit the binary format to C-order little-endian f64 NPY
  1.0. Reject unsupported inputs. Use no Python object loading.
- Document operation shapes, ownership, errors, trust boundaries and
  numerical limits. Keep v0.1 programs working. Document any source
  migration such as new variants for exhaustive error matches.

## Acceptance checks

1. **Correctness.** Frozen check and lint with zero findings on the full
   workspace. All tests must pass in development, release and guarded
   native modes. Also run AddressSanitizer locally and both external
   compile-failure tests. Run at least 256 seeds per generated property
   in CI and 4,096 locally. Include empty, scalar, singleton, noncontiguous,
   reversed and broadcast layouts, extreme shapes, IEEE specials, invalid
   axes and degrees of freedom, and preservation of caller state on errors.
2. **Independent validation.** At least 100,000 deterministic full cases
   in the extended run, including at least 50,000 exercising new APIs.
   Count each input and expected result once even when both providers
   are tested. Check shapes first. Compare copies, masks, indices, basic
   arithmetic and file payloads exactly, including zero signs where
   specified. Compare finite bounded math, statistics, reductions and
   products with both relative and absolute tolerances of 1e-12. Verify
   nonfinite classifications explicitly. Preserve the v0.1 two-ulp
   cancellation corpus and exact rational dot tests. Include independent
   rational or high-precision checks for large-offset low-variance inputs.
   Exercise both NPY directions with NumPy and reject malformed files.
   Test deterministic sampling against the seeded standard library and
   check mean and variance on at least 50,000 draws per distribution.
3. **Applications.** Build and run every complete example, including a
   CSV sensor analysis with invalid data, a noisy exponential decay fit
   and a two-dimensional heat simulation. Validate them against independent
   references in CI. The apps themselves require no Python or native BLAS.
   Verify the decay estimate to within 5% on the fixed fixture and the
   heat stencil against a scalar or analytic solution to 1e-12. Check
   documented public operations with executable examples or tests.
4. **Performance.** Profile before changing hot loops. Preserve compensated
   reduction order. Compare release builds with NumPy, direct native BLAS,
   the portable provider and the v0.1 implementation for shared kernels
   on the same host. Include column centering, strided access and new
   statistics. Verify outputs before timing, warm up, record at least nine
   samples, median, quartiles, allocation policy and environment. Investigate
   median regressions above 10% versus v0.1 and gaps above 2× versus NumPy.
   Record failures and uncertainty. Require a reproducible benefit for any
   additional performance complexity.
5. **Release.** Update API docs, installation, examples, benchmarks, agent
   guidance and engineering log. Require passing CI on macOS arm64 with
   Accelerate and Linux x86-64 with OpenBLAS at the exact release commit.
   Tag only after both pass. Verify the public tag, locked SHA and new
   programs from an isolated downstream project and check the GitHub
   release. Leave published v0.1.0 intact.
