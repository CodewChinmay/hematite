# Hematite

Checked, double-precision CPU tensors for [Blood](https://github.com/anomalyco/blood).
Use borrowed views to slice, transpose and broadcast without copying values.
Matrix products use the host application's choice of Blood's reference BLAS
or native Accelerate / OpenBLAS.

**Pre-release.** Blood 0.0.28 is pre-alpha. The v0.1
[release gates](docs/ACCEPTANCE.md) and [engineering log](docs/ENGINEERING.md)
track verification and open limits.

## Center a data matrix

Each column is a feature. Subtract the column means, then form the Gram
matrix of the centered columns. The singleton axis keeps the means
broadcastable. This is the complete [example](examples/main.blood).

```blood
namespace examples

pub fn main() fails { hematite.Error, blas.Error, std.sys.IoError } {
    provide { std.sys.Host, blas.Ref } {
        let x = hematite.Tensor.iota([3, 2])?
        let means = x.view().reduce_axis(0, .Mean, .Keep)?
        let centered = x.view().sub(means.view())?
        let gram = centered.view().transpose()?.matmul(centered.view())?
        assert gram.get([0, 1])? == 8.0
        std.sys.Stdio.write_out("Centered Gram matrix: ${gram.into_vec()}\n")?
    }
}
```

With Blood 0.0.28 and Clang 16+ on PATH, run the following from the checkout.

```sh
blood pkg fetch
blood run --release examples.main
```

The example prints `Centered Gram matrix: [8.0, 8.0, 8.0, 8.0]`.
The library and this example require no native BLAS installation.
The validation programs link trusted native BLAS and require Apple's
Accelerate on macOS or LP64 OpenBLAS on Linux.

## Development

Use Python 3.13+ and NumPy 2.6.0 for the independent numerical tests.
Run `make check` for Blood tests, `make compare` for the NumPy oracle
and `make consumer` for the Git dependency and lifetime check.
See [LICENSE](LICENSE) for the MIT terms.
