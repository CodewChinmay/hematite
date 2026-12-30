# CPU measurements

These are observations from [commit b80a2e8](https://github.com/desboisGIT/hematite/commit/b80a2e8000c3895649075d4fa5a7f291c714016d)
on 2026-12-30. The
[hosted run](https://github.com/desboisGIT/hematite/actions/runs/52780738805)
includes both operating systems. Full results below include the slower
cases. Different machines, load, thread policies and BLAS builds can
substantially change these measurements.

## Reproduce

Install Blood 0.0.28 with its matching std-store and Clang 16+. Native
runs require Apple's Accelerate or LP64 OpenBLAS. From the repository root,
use a Python environment with NumPy 2.6.0 and run the following.

```sh
blood pkg fetch
make verify
make benchmark
```

[The Blood executable](main.blood) times kernels internally using
`std.perf.now_ns()`. [The driver](run.py) times NumPy in process with
`time.perf_counter_ns()`. The JSON report in `build/results.json`
contains elapsed nanoseconds for each sample, repetitions per sample,
Blood thread-local allocation counts, toolchains and environment.
Each table cell below gives **median microseconds per call [Q1–Q3]**.
Divide each raw elapsed time by iterations and by 1,000 to recover the
individual observations. Quartiles use linear interpolation.

For a paired comparison, keep the old executable outside the build tree
and pass its path to `python3 benchmarks/run.py --baseline PATH`. Use
`--only add row reverse` to restrict the workloads and `--samples 15`
for more repetitions. Example profiling commands follow.

```sh
blood profile benchmarks.main --release --no-checksum --lines -- row 128 20000 3
blood profile benchmarks.main --release --fn hematite.row --asm
```

## Protocol

- Square, C-order f64 arrays use the flattened index modulo 17 or 13,
  offset by 8 or 6 and divided by 8. Products and sums are exactly
  representable for these cases. No conversion, generation, process
  startup, verification or printing is timed.
- Before timing, check each result against an independent computation.
  Blood checks every output using scalar loops. NumPy uses einsum for
  matrix products and subtraction of a negated operand for addition.
  A separate differential test covers less regular inputs.
- Each implementation runs in two blocks in opposite order. Each block
  starts with a correctness call and three warm-ups. Collect four samples
  then five. A sample repeats small elementwise kernels 128 times and
  large ones eight times. Native matrix calls repeat 50 and five times
  respectively. The reference provider runs once per sample.
- The driver sets VECLIB_MAXIMUM_THREADS, OPENBLAS_NUM_THREADS,
  MKL_NUM_THREADS and OMP_NUM_THREADS to one before process start or
  NumPy import. These are requests. Actual provider thread counts were
  not measured. The hosted machines are shared and may be virtualized.
- Input views and the destination are prepared outside the timer.
  **Allocate** includes fresh result allocation in both languages.
  Other array-producing cases reuse a destination and include Hematite
  shape checks and any internal allocations. Row adds a length-n vector.
  Reverse reads the left operand in reverse column order. Sum uses
  Hematite's compensated order and NumPy's default reduction.
- Matmul calls `matmul_into`. Direct CBLAS goes through Blood's official
  `blas.cblas.Live` service without Hematite matrix planning. The reference
  column uses `blas.Ref` through the same Hematite interface. Native
  Hematite and direct CBLAS share a backend. NumPy also uses Accelerate
  on the Macs and its own OpenBLAS build on Linux.

## Reading the results

On all three systems, native 512×512 products ran within 10% of NumPy's
median. Matrix throughput largely reflects the BLAS provider. The
portable three-loop reference took tens to hundreds of times as long
as a native call. Use native BLAS for heavy matrix workloads when allowed.

The accuracy-oriented sum was 5–10× slower than NumPy on this corpus.
Profiling located the work in the loop-carried compensated accumulator.
It preserves the unit term in `[1e30, 1, -1e30]`. This tradeoff is deliberate.
No speed or accuracy result here generalizes to every shape or value.

The hosted Mac's 128×128 row case had two clusters, 5.13–5.33 and
12.76–15.57 µs, versus 5.75–6.26 µs for NumPy. Its median was 2.14×
NumPy's. The same code on the local M4 and Linux runner was faster than
NumPy for that case. The M4 profile put 23 of 26 samples in the vector
loop and 3 in row addressing. Broadcasting allocated three metadata
buffers per call. The virtual machine slowdown's cause remains uncertain.
See the [engineering log](../docs/ENGINEERING.md) for experiments.

## Apple M4, local macOS

[Raw samples](results/apple-m4.json) · Apple Accelerate · Python 3.15.2 · NumPy 2.6.0

| Operation | n | Hematite | NumPy |
|---|---:|---:|---:|
| Add | 128 | 3.78 [3.76–7.36] | 4.29 [4.28–4.29] |
| Add | 1024 | 240.26 [230.55–240.64] | 237.13 [236.92–237.66] |
| Allocate | 128 | 4.53 [4.53–4.53] | 4.02 [4.02–4.02] |
| Allocate | 1024 | 312.96 [310.12–317.65] | 237.15 [236.02–237.44] |
| Row | 128 | 3.30 [3.30–3.31] | 4.96 [4.95–4.98] |
| Row | 1024 | 193.85 [193.20–194.44] | 204.97 [203.92–207.62] |
| Reverse | 128 | 9.34 [9.32–9.34] | 9.96 [9.95–10.00] |
| Reverse | 1024 | 528.16 [526.71–531.11] | 560.42 [555.74–564.59] |
| Sum | 128 | 12.32 [12.31–12.33] | 2.32 [2.30–2.34] |
| Sum | 1024 | 823.18 [789.82–824.46] | 134.67 [134.53–136.04] |

| Matmul n | Hematite native | NumPy | Direct CBLAS | Hematite reference |
|---:|---:|---:|---:|---:|
| 128 | 10.48 [10.47–10.51] | 13.27 [13.26–13.27] | 10.45 [10.44–10.46] | 2,207.92 [2,207.62–2,210.92] |
| 512 | 763.14 [682.96–763.67] | 717.97 [715.65–720.25] | 762.33 [762.01–762.47] | 146,886.17 [146,053.62–153,699.71] |

## Intel Xeon 6975P-C, hosted Linux

[Raw samples](results/ci-linux.json) · OpenBLAS · Python 3.13.18 · NumPy 2.6.0

| Operation | n | Hematite | NumPy |
|---|---:|---:|---:|
| Add | 128 | 4.52 [4.49–4.62] | 3.49 [3.33–7.57] |
| Add | 1024 | 863.01 [851.70–864.07] | 901.43 [854.74–904.20] |
| Allocate | 128 | 6.65 [6.59–6.65] | 3.62 [3.62–3.67] |
| Allocate | 1024 | 1,134.92 [1,134.24–1,135.10] | 860.87 [859.93–861.79] |
| Row | 128 | 6.50 [6.46–6.55] | 8.74 [8.64–8.85] |
| Row | 1024 | 571.02 [570.71–571.68] | 728.04 [726.32–732.85] |
| Reverse | 128 | 9.65 [9.64–9.66] | 11.21 [11.07–11.28] |
| Reverse | 1024 | 858.83 [855.32–859.12] | 1,126.81 [1,125.62–1,130.60] |
| Sum | 128 | 19.64 [19.46–19.79] | 3.18 [3.14–3.24] |
| Sum | 1024 | 1,531.37 [1,519.14–1,534.32] | 285.82 [285.16–286.23] |

| Matmul n | Hematite native | NumPy | Direct CBLAS | Hematite reference |
|---:|---:|---:|---:|---:|
| 128 | 61.30 [60.76–61.73] | 60.76 [60.20–60.94] | 60.05 [59.57–60.58] | 2,379.31 [2,360.11–2,405.92] |
| 512 | 3,149.88 [3,137.95–3,157.75] | 3,140.88 [3,135.60–3,142.03] | 3,142.97 [3,138.27–3,155.60] | 319,482.31 [306,987.95–333,662.12] |

## Virtual Apple M1, hosted macOS

[Raw samples](results/ci-macos.json) · Apple Accelerate · Python 3.13.17 · NumPy 2.6.0

| Operation | n | Hematite | NumPy |
|---|---:|---:|---:|
| Add | 128 | 4.74 [4.51–5.10] | 5.12 [5.05–5.25] |
| Add | 1024 | 517.06 [479.77–532.32] | 528.97 [494.22–544.89] |
| Allocate | 128 | 6.77 [5.82–9.32] | 4.95 [4.94–5.10] |
| Allocate | 1024 | 1,460.93 [1,437.80–1,532.17] | 1,225.16 [1,200.57–1,478.74] |
| Row | 128 | 12.76 [5.22–14.88] | 5.96 [5.78–6.14] |
| Row | 1024 | 330.17 [324.69–339.11] | 298.97 [295.35–303.72] |
| Reverse | 128 | 13.25 [12.13–15.83] | 12.68 [12.63–13.18] |
| Reverse | 1024 | 911.58 [884.95–970.17] | 994.92 [945.49–1,092.25] |
| Sum | 128 | 32.14 [32.01–40.27] | 3.37 [3.37–3.40] |
| Sum | 1024 | 1,950.93 [1,948.09–1,959.92] | 205.01 [203.29–205.74] |

| Matmul n | Hematite native | NumPy | Direct CBLAS | Hematite reference |
|---:|---:|---:|---:|---:|
| 128 | 105.81 [105.05–111.09] | 112.78 [107.62–136.50] | 104.35 [104.23–105.23] | 2,614.71 [2,611.83–2,620.62] |
| 512 | 7,945.24 [7,196.23–8,162.62] | 7,301.32 [6,539.62–7,524.98] | 8,657.12 [7,232.06–10,452.29] | 247,590.38 [234,857.33–272,981.92] |
