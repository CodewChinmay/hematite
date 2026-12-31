# From v0.2 to v0.3

Arrays now hold f32 or f64, so the element type is part of the type name. Method calls stay the same.

1. Commit your work, then change the version: `blood pkg add github:desboisGIT/hematite@v0.3.0`.
2. Name the type where you create an array and where you declare one:

   | v0.2 | v0.3 |
   |---|---|
   | `hematite.Tensor.zeros([2, 3])` | `hematite.Tensor.zeros<f64>([2, 3])` |
   | `hematite.View.from_slice([3], xs)` | `hematite.View.from_slice<f64>([3], xs)` |
   | `fn f(x: hematite.View) -> hematite.Tensor` | `fn f(x: hematite.View<f64>) -> hematite.Tensor<f64>` |

   [tools/migrate_v03.py](../tools/migrate_v03.py) does this for you: `python3 migrate_v03.py *.blood`.
   It edits files in place and goes by names only, so read the diff.
3. Run `blood check`. If you match every variant of `hematite.Error`, add the new ones:
   `MaskShape`, `NotSquare`, `RightSide`, `NotFinite`, `Singular`, `NotPositiveDefinite` and `NotConverged`.
4. If your project uses the `linalg` package of blood-numerics directly, pin it to v0.3.2, the version Hematite uses.

With `f64`, v0.3 kept the bits of the v0.2.0 examples. The current migration test still checks
every output byte, with one recorded change. Four-lane `exp` moved the decay fit's root mean
square error from 0.010248990417698377 to 0.010248990417698379.

## Worth changing afterwards

- **`blas.Ref` for large products.** `provide { hematite.Portable }` gives the same products much faster, still without FFI.
  Rounding can differ in the last digits.
- **Loops that pick rows.** Use `take`, `keep` or `select_where`.
- **f32 data that you widened to f64.** Load it as `Tensor<f32>`. Arithmetic then rounds to f32 at every step, while
  sums, statistics and math functions still work in f64 and round once.
