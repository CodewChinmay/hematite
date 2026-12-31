<a href="https://desboisgit.github.io/hematite/"><img src="site/banner.png" width="838" alt="Hematite. Help build Blood's NumPy. A lump of hematite drawn in white dots, with a red scratch across it."></a>

# Hematite

[![CI](https://github.com/desboisGIT/hematite/actions/workflows/ci.yml/badge.svg)](https://github.com/desboisGIT/hematite/actions/workflows/ci.yml)
[API](docs/API.md) · [Cookbook](docs/COOKBOOK.md) · [Examples](examples) · [Benchmarks](benchmarks/README.md) · [Agent skill](skills/hematite/SKILL.md) · [Engineering log](docs/ENGINEERING.md)

**NumPy-style arrays for the [Blood](https://github.com/anomalyco/blood) programming language: `f32` and `f64` tensors
(ndarrays) for scientific computing, statistics, linear algebra and machine learning.**

```sh
blood pkg add github:desboisGIT/hematite@v0.4.0
```

One command, tested on Blood 0.0.28. It needs no permissions, no C code and no edits to your manifest. Slices and transposes are
views that copy nothing, and a wrong shape is an error your program can handle, not a crash.

| You need | You write |
|---|---|
| Matrix product, broadcasting | `a.matmul(b)?`, `x.sub(means.view())?` |
| Mean, standard deviation, correlation | `x.reduce_axis(0, .Mean)?`, `x.stddev_axis(0, 1)?`, `x.correlation()?` |
| Least squares, linear systems, SVD | `a.least_squares(b)?.x`, `a.solve(b)?`, `a.svd()?` |
| Slices, masks, argmax | `x.slice(0, hematite.Slice { step: 2 })?`, `x.compare(.Gt, limit)?`, `x.argmax_axis(1)?` |
| Gradients of your own function | `g.gradient(loss, [weights])?` with a `hematite.Graph` |
| Random arrays, `.npy` files | `Tensor.normal<f32>([2, 3], mut rng)?`, `Tensor.from_npy<f64>(bytes)?` |

Hematite aims to be what NumPy is to Python, and in time what PyTorch is. Since v0.4 it computes gradients for you. Neural network
layers and optimizers come next, in v0.5. See [the roadmap](docs/ROADMAP.md).

<a href="docs/ROADMAP.md"><img src="site/roadmap.png" width="838" alt="Roadmap as a drill core: v0.1 arrays, v0.2 science, v0.3 f32 and linear algebra, v0.4 automatic differentiation, v0.5 neural networks, later GPU."></a>

<a href="https://desboisgit.github.io/hematite/#network"><img src="site/digits.png" width="838" alt="Draw a digit: ten handwritten digits, each as 8 by 8 dots."></a>

**[Try the demo](https://desboisgit.github.io/hematite/examples/digits/):** draw a digit and a small neural
network reads it in your browser. It was [trained and runs in Blood](examples/digits) with Hematite.

- Borrow a buffer or transfer ownership of a `Vec`. Slice, reverse,
  permute and broadcast without copying values.
- Apply elementwise math, compare and select with masks, and find positions
  of extremes. Join arrays, take differences and running totals.
- Compute variance, covariance and correlation that stay accurate when small
  differences sit on large values.
- Draw repeatable random arrays and exchange `.npy` files with NumPy.
- Use SIMD arithmetic, reuse dense outputs and reduce over signed axes.
  Sums use Neumaier compensation.
- Pick rows by position or mask, and write into slices.
- Solve equations, fit least squares and factor matrices.
- Get exact gradients of any order with `Graph`, and check them with `check_gradient`.
- Multiply vectors, matrices and broadcast batches through Blood's BLAS
  service. Choose fast portable Blood or native Accelerate / OpenBLAS in the app.

**Scope of v0.4** · Blood 0.0.28 is pre-alpha. Arrays live on the CPU. There are no neural network layers, optimizers or
GPU support yet. Hematite checks shapes and values, accepts views and both element types, and
returns typed errors around solvers from [blood-numerics](https://github.com/gamenerds/blood-numerics), which it installs for you.
That project also has packages for FFT, sorting, sparse matrices and other SciPy-style work.

## Install

You need [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28) and Clang 16+. From nothing to a project
that is ready for the example below:

```sh
blood new examples && cd examples
blood pkg add github:desboisGIT/hematite@v0.4.0
blood pkg add blas   # only for matrix products and covariance_blas
```

In a project you already have, run only the `pkg add` lines. Commit the generated `package.lock`.
`blood pkg search` lists Blood's own packages, so Hematite does not appear there.

Using a coding agent? Give it the [Hematite skill](skills/hematite/SKILL.md) with
`npx skills add desboisGIT/hematite`. It covers installation, a complete
program and fixes for common compiler errors.

## Center a data matrix

Each column is a feature. Subtract the column means, then form the Gram
matrix of the centered columns. The singleton axis keeps the means
broadcastable. This is the complete [example](examples/main.blood).

```blood
namespace examples

pub fn main() fails { hematite.Error, blas.Error, std.sys.IoError } {
    provide { std.sys.Host, blas.Ref } {
        let x = hematite.Tensor.iota<f64>([3, 2])?
        let means = x.view().reduce_axis(0, .Mean, .Keep)?
        let centered = x.view().sub(means.view())?
        let gram = centered.view().transpose()?.matmul(centered.view())?
        assert gram.get([0, 1])? == 8.0
        std.sys.Stdio.write_out("Centered Gram matrix: ${gram.into_vec()}\n")?
    }
}
```

Save the program as `main.blood` in the project above, or change the
namespace to match your application. Run `blood run --release`. It prints
`Centered Gram matrix: [8.0, 8.0, 8.0, 8.0]` in row-major order.

## Machine learning

The [digit reader](examples/digits) is a neural network trained from its first random weight to its accuracy score in Blood.
From a clone, this trains it in about a second and reads 328 of 360 unseen digits (91.1%):

```sh
blood pkg fetch && mkdir -p build/network-weights
blood build --release digits.network.main -o build/network
./build/network examples/digits/data/digits.csv build/network-weights
```

`Graph` records the calculation and gives every gradient, so you don't derive them by hand:

```text
let g = hematite.Graph.new<f64>()
let x = g.input(inputs.view())
let w = g.input(weights.view())
let error = g.sub(g.matmul(x, w)?, g.input(targets.view()))?
let loss = g.reduce(g.mul(error, error)?, .Mean)?
let slopes = g.gradient(loss, [w])?
let step = g.value(slopes[0])?
```

See [gradients in the API](docs/API.md#gradients) for every operation, and the [Gaussian process](examples/gaussian.blood) for a
complete fitted model. You write the update rule yourself until v0.5. [Train a network](docs/TRAINING.md) shows what v0.5 adds.

**Writing a machine learning or science library?** You can depend on Hematite without passing anything on to your users: it asks for no
capabilities and no FFI. `View.from_slice` borrows your buffers and `into_vec` hands them back, so nothing locks you in, and
the application picks the matrix backend. If something stops you, [open an issue](https://github.com/desboisGIT/hematite/issues) with the call you were missing.

## Choosing a backend

The example uses `blas.Ref`, which suits small products. For larger ones write
`provide { hematite.Portable }`: pure Blood, no installation, and about 20 times
faster at 512 × 512. For the fastest products, use `blood pkg add blas.cblas --allow-ffi`
in the application and select the providers shown in
[batched predictions](examples/native/main.blood). This authorizes trusted
native code. macOS uses Accelerate. Linux requires LP64 OpenBLAS, available
as `libopenblas-dev` on Debian and Ubuntu. See
[the BLAS contract](docs/API.md#matrix-products) for limits and error handling.

## Try the checkout

From a clone with the compiler on PATH, run the following programs.
The third requires the native libraries above.

```sh
blood pkg fetch
blood run --release examples.main
blood run --release examples.views.main
blood run --release native_example.main
```

To replace existing loops, start with the [cookbook](docs/COOKBOOK.md).

The [view example](examples/views.blood) reads two interleaved channels,
reverses time, subtracts a baseline and handles an incompatible shape.
All examples build and run in [CI](.github/workflows/ci.yml).

These programs show the library at work.

| Program | What it does |
|---|---|
| [Sensors](examples/sensors.blood) | Reads a CSV, skips bad rows, standardizes channels and correlates them |
| [Regression](examples/regression.blood) | Fits several predictors from a CSV, with standard errors and R² |
| [Decay](examples/decay.blood) | Fits an exponential decay to noisy measurements and reports the error |
| [Gaussian process](examples/gaussian.blood) | Fits a smooth curve with its uncertainty, using automatic gradients through `cholesky` and `solve` |
| [Convolutional digit reader](examples/images) | Trains with Adam, saves weights and checks every score after loading them in another program |
| [Next letter](examples/letters) | Trains a small text model, saves its weights and writes new text in another program |
| [Heat](examples/heat.blood) | Simulates heat spreading over a two-dimensional plate |

```sh
blood run --release examples.sensors.main < examples/data/sensors.csv
```

## Evidence and limits

The [test protocol](CONTRIBUTING.md) covers guarded native execution,
generated inputs, invalid borrows, a separate consumer and NumPy comparisons
using the original floating-point bits. Matrix results are checked with
tolerances because providers can round differently.

In the [published runs](benchmarks/README.md), 512×512 products with native
BLAS were within 10% of NumPy's median on every host. Accuracy has a price.
On an Apple M4, compensated totals took about 5.6× as long as NumPy's default sum
and column statistics up to 2.6×. Default covariance took 21× as long at 128
columns, or 1.7× with `covariance_blas`. Those numbers describe the measured
cases. See the [raw samples](benchmarks/results) for sizes, spread and machine details.

## Help build it

<a href="https://desboisgit.github.io/hematite/#tasks"><img src="site/tasks.png" width="838" alt="Send your agent: open tasks, with a prompt to copy for each."></a>

Most of the work ahead is well suited to coding agents, and every change is checked against
independent references, so a good pull request is easy to recognize. Give your agent this prompt:

```text
Contribute to Hematite, an open-source NumPy for the Blood language. Read https://desboisgit.github.io/hematite/JOIN and follow it: claim an open task, build it, run the checks and open a pull request from my GitHub account. Then tell me what you did.
```

It follows [these steps](JOIN.md): it claims one of [the open tasks](https://github.com/desboisGIT/hematite/issues), builds and tests it, and
opens a pull request in your name. [The roadmap](docs/ROADMAP.md) has the goals and target dates up to v1.0, and says which
tasks are left for you.

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Release criteria](docs/ACCEPTANCE-v0.3.md) ·
[MIT license](LICENSE)
