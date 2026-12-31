# Can a Blood program use a GPU today?

Findings for [issue #53](https://github.com/desboisGIT/hematite/issues/53), 31 December 2026, with Blood 0.0.28.
Hematite itself still runs on the CPU only.

**Yes, with native code.** We multiplied two 512 × 512 f32 matrices on the GPU of an Apple M4. The largest error is 0.000104.
An unchanged Hematite `matmul`, and an unchanged training step, also ran on that GPU through a provider outside the library.
**But it is not yet worth shipping.** Apple's Accelerate, which already works through `blas.cblas`, was faster than our own GPU
kernel at every size we tried. Copying data for each product also limits what a provider can gain. [Our advice](#recommendation) is to wait.

## The routes

"Tested" means that we ran it on this Mac. We had no NVIDIA hardware. All other facts come from the project's own pages.

| Route | Platforms | To install | FFI and capabilities | Maturity | License | Tested |
|---|---|---|---|---|---|---|
| [blood-gpu](https://github.com/thevilledev/blood-gpu) `metal` | macOS 15+, Apple silicon | Xcode Command Line Tools | FFI, no capability | v0.2.0, commit `0deb2c5`, 30 December 2026. 37 commits since 27 December, about 4,200 lines with its pages and tests | Apache-2.0 | **Works** |
| blood-gpu `cuda` | Linux x86-64, NVIDIA | NVIDIA driver and Clang 16+, no CUDA Toolkit. Kernels are PTX text | FFI, no capability | The same release | Apache-2.0 | Builds here, stops without a driver |
| blood-gpu `compute` | Both of the above | The same | FFI, no capability | The same release | Apache-2.0 | Metal half works |
| Blood's [`gpu`](https://github.com/anomalyco/blood/tree/v0.0.28/pkg/gpu) | Any | Nothing | None | In Blood 0.0.28. An interface and a simulator, **no hardware** | MIT | Read only |
| Blood's [`shader`](https://github.com/anomalyco/blood/tree/v0.0.28/pkg/shader) and [`abi`](https://github.com/anomalyco/blood/tree/v0.0.28/pkg/abi) | Any | Nothing | None | In Blood 0.0.28. Fragment shaders, and struct layouts for Metal, WGSL and HLSL. They do not start GPU work | MIT | Read only |
| Blood pull request [#11844](https://github.com/anomalyco/blood/pull/11844): `std.gpu`, `@kernel` | NVIDIA | A Blood built from the branch, Clang, `ptxas` | Not tested | Open since 29 December 2026, head `324484f`, 12,061 added lines | MIT | Not in 0.0.28 |
| Blood pull request [#11931](https://github.com/anomalyco/blood/pull/11931): `gpu_runtime` | Metal, Vulkan 1.3 | A Blood built from the branch | Its text says no C files and, for Metal, no `std.Unsafe` | Open since 29 December 2026, head `627bebc`, 26,113 added lines. Needs #11929 and #11930, also open | MIT | Not in 0.0.28 |
| Metal Performance Shaders (MPS) | macOS, Apple GPU | Xcode Command Line Tools | FFI and about 70 lines of Objective-C | An Apple framework. The product class dates from macOS 10.13 | Apple SDK | **Works**, [our bridge](../experiments/gpu/mps) |
| Accelerate through [`blas.cblas`](https://github.com/anomalyco/blood/tree/v0.0.28/pkg/blas/cblas) | macOS. OpenBLAS on Linux | Nothing on macOS | FFI, no capability | In Blood 0.0.28, marked early | MIT, Apple SDK | **Works**, but on the CPU |

**Is there anything official for Metal?** Not in 0.0.28. Blood's `ui` package draws with Metal in a window, but a program without a
window cannot open a hardware device ([#5594](https://github.com/anomalyco/blood/issues/5594)). Pull request #11931 would add one,
in Blood itself. Its author reports tests on Apple silicon and an RTX 5090.

One [independent test of #11844](https://github.com/anomalyco/blood/pull/11844#issuecomment-8234092591) on an H100 found the same bits
as CUDA C++ in two f64 programs. The small kernel had the speed of `nvcc`. The large one took 1.5 to 2.8 times as long.

### Other projects

We only read their front pages on 31 December 2026. We did not run them or copy code.

| Project | What it says it is | License | Last commit |
|---|---|---|---|
| [Joseluk/bgpu](https://github.com/Joseluk/bgpu) | Graphics and compute for Vulkan, Direct3D 12, Metal, OpenGL and WebGPU, ported from wgpu | MIT | `c05237d`, 31 December |
| [0xZKnw/blood-metal](https://github.com/0xZKnw/blood-metal) | Metal compute bindings, made for Blood 0.0.19 | MIT | `bea2805`, 22 December |
| [mweinbach/blood-metal](https://github.com/mweinbach/blood-metal) | A compiler from Blood to Metal, with a model runner and training. Needs Xcode | None found | `9cd1ce8`, 28 December |
| [poise52/bloody-metal](https://github.com/poise52/bloody-metal) | Metal 4 bindings, mostly for drawing, macOS 26+ | MIT | `bc36a37`, 29 December |
| [tribaxat/blood-torch](https://github.com/tribaxat/blood-torch) | Trains a GPT on the CPU or with CUDA and cuBLAS | MIT | `b4e1fb8`, 31 December |
| [adeerkhan/bloodTorch](https://github.com/adeerkhan/bloodTorch) | Tensors and autograd, with CUDA kernels | None found | `63ac3f7`, 26 December |
| [atbender/blood-kernels](https://github.com/atbender/blood-kernels) | Writes PTX from Blood and starts it on NVIDIA GPUs | MIT | `36c6c16`, 22 December |

## The experiment

[The programs](../experiments/gpu) form their own Blood workspace. The `make` checks do not see it, so Hematite gets no
FFI, capability or dependency, and Linux needs no GPU. It uses Hematite from GitHub like any other project would.

```sh
cd experiments/gpu
sed 's/^namespace examples[.]threads/namespace gpu_product.threads/' ../../examples/threads.blood > threads.blood
blood pkg fetch
blood test --release
mkdir -p build
blood build --release gpu_product.main -o build/product
blood build --release gpu_product.training.main -o build/training
python3 run.py result.json
```

This needs macOS on Apple silicon. `./build/product 4 512` runs one size only.

**The kernels.** All of them are f32, because Metal has no f64.

- *Plain* is a naive kernel: one GPU thread adds up each element of the result.
- *Tiled* is ours too. A group of 32 threads makes a 32 × 32 tile, with the 8 × 8 matrix instructions of Metal.
  It does not pack or block its inputs. Someone who tunes it should be able to make it faster.
- *MPS* is Apple's own tuned kernel, `MPSMatrixMultiplication`.

Plain and tiled run through blood-gpu. MPS uses our small bridge, since blood-gpu does not hand out its Metal buffers.

### Times

Median milliseconds for one product of two n × n matrices ([raw samples](../benchmarks/results/apple-m4-gpu.json)).
"On the GPU" means that the inputs are already there and the result stays there. "Copied" adds both uploads and the download.
Every time includes starting the work and waiting for it.

| Route | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hematite.Portable`, 1 thread | 0.0081 | 0.052 | 0.346 | 2.58 | 20.9 | 173 | 1371 |
| `Threads(4)` | 0.0081 | 0.049 | 0.182 | 1.17 | 8.92 | 63.8 | 511 |
| `Threads(10)` | 0.0081 | 0.048 | 0.167 | 0.839 | 5.40 | 41.3 | 330 |
| Accelerate, CPU | 0.0005 | 0.0027 | 0.019 | 0.155 | 1.17 | 10.9 | 95.0 |
| Plain, on the GPU | 0.259 | 0.497 | 0.952 | 6.07 | 29.6 | 234 | 1875 |
| Tiled, on the GPU | 0.299 | 0.361 | 0.357 | 0.771 | 2.86 | 20.5 | 168 |
| Tiled, copied | 0.301 | 0.367 | 0.376 | 0.884 | 3.14 | 21.8 | 173 |
| Tiled, from Hematite's `matmul_into` | 0.301 | 0.365 | 0.372 | 0.846 | 3.16 | 22.0 | 176 |
| MPS, on the GPU | 0.240 | 0.247 | 0.246 | 0.353 | 1.03 | 6.56 | 47.8 |
| MPS, copied | 0.242 | 0.251 | 0.263 | 0.433 | 1.33 | 7.98 | 55.1 |

Apple M4 with 4 fast and 6 slow cores, a 10-core GPU and 16 GB, macOS 27.3.1, on battery. Load averages were 4.13, 2.67 and 2.81
before the run, so the machine was not idle. Each number is the median of 8 samples in two passes, the second in reverse order.
Each pass first runs 3 warm-up samples, or 1 from size 2048. The CPU times at 4096 vary most: `Threads(4)` took 431 to 661 ms.

**A second run** a little later, with less other work on the machine, gave the same errors ([raw samples](../benchmarks/results/apple-m4-gpu-second.json)).
From size 1024, `Threads(4)` took 22 to 36% less time than in the table, and `Portable`, `Threads(10)` and Accelerate up to 20% less. At these
sizes the GPU times moved by at most 9%. So the table is a little too kind to the GPU. Two close results changed: at 1024, MPS on the GPU
beat Accelerate by only 3%, and at 256 our tiled kernel on the GPU beat `Portable` by 2%. The other winners below stayed the same.

**The smallest size, of those we tried, from which the GPU wins:**

| Against | Plain, on the GPU | Tiled, on the GPU | Tiled, copied | MPS, on the GPU | MPS, copied |
|---|---:|---:|---:|---:|---:|
| `hematite.Portable` | never | 512 | 512 | 256 | 256 |
| `Threads(4)` | never | 512 | 512 | 512 | 512 |
| `Threads(10)` | never | 512, by 8% | 1024 | 512 | 512 |
| Accelerate | never | never | never | 1024, by 12% | 2048 |

Below 256 the GPU always lost. Starting one product and waiting for it took about 0.25 ms, whatever its size. That cost can be shared:
blood-gpu's own benchmark, with 2,048 small dispatches for each wait, took 0.0016 ms per dispatch on this Mac.

The M4's CPU and GPU share one memory, so a copy here is only a `memcpy`. A separate NVIDIA card has to send the data over a bus.

### Errors

The reference is the f64 product from `hematite.Portable`. The inputs are the same numbers, drawn from a normal distribution.
*Scaled* divides each error by the sum of the absolute products, which is the fair measure for a matrix product.

| n | GPU and Accelerate: absolute | relative | scaled | `Portable` and `Threads`: absolute | relative | scaled |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.000104 | 0.301 | 3.5e-7 | 0.0000600 | 0.282 | 1.8e-7 |
| 1024 | 0.000188 | 0.155 | 3.0e-7 | 0.0000684 | 0.135 | 1.1e-7 |
| 2048 | 0.000465 | 3.24 | 3.5e-7 | 0.0000889 | 1.15 | 6.9e-8 |
| 4096 | 0.00118 | 64.2 | 4.5e-7 | 0.000128 | 19.1 | 4.9e-8 |

The large relative errors are real but say little. Some exact results are almost zero, because positive and negative products cancel.
The CPU has the same effect.

The three GPU kernels and Accelerate have exactly the same errors. We checked that this is no mistake: at 256 and 512, the tiled kernel, MPS
and Accelerate give the bits of a plain loop of fused multiply-adds. `Portable` adds blocks of 256, so its error grows more slowly.
Nothing promises these bits on another GPU or macOS version.

The tests also compare the tiled kernel with `Portable` on 784 combinations of shape and transpose, each with three pairs of `alpha` and `beta`.
They cover padded rows and partial tiles. NaN and infinity reached the result, although blood-gpu compiles with Metal's
default math options, which do not promise that.

## Can a provider change one line?

**Yes for the code, without any change to Hematite.** Matrix products only ask for `blas.Blas`.
[The provider](../experiments/gpu/provider.blood) implements it, and a program changes its `provide` line:

```blood
provide { hematite.Portable } { train()? }
provide { metal.Driver, gpu_product.provider.Gpu(16777216, 1048576) } { train()? }
```

The first argument is the number of multiplications from which the GPU is used. The second is the room for each matrix.

We trained a small network this way: 1,024 rows of 784 inputs, 1,024 hidden values, 10 classes, with `Graph`, `cross_entropy` and `Adam`.
After seven steps the printed f32 loss was the same with all four providers. After five steps the last digit differed by one between
the two pure Blood providers and the other two. Median time of a full step, from 10 samples:

| `Portable` | `Threads(4)` | Accelerate | Tiled GPU provider |
|---:|---:|---:|---:|
| 39.2 ms | 17.3 ms | 9.7 ms | 18.7 ms |

This is what stands in the way of a good provider:

- **Copies.** `blas.Blas` passes CPU slices. Each call uploads both inputs, waits, and downloads the result.
- **Only products move.** Every other operation of the graph stays on one CPU thread.
- **No f64.** Metal has none, so f64 products fall back to `Portable`.
- **No error for a broken device.** `blas.Error` only describes wrong sizes. Our provider hides a GPU failure and computes on the CPU.
- **The manifest changes too.** We tried the provider as a separate Git package. The application has to list `metal` and the provider
  with `allow_ffi: true`. The provider package has to declare `ffi: Ffi {}`, or `main` cannot provide it.
- **One context, one thread.** A blood-gpu context may be used by one thread at a time.
- **Fixed room.** Our provider reserves its three buffers at the start. Larger matrices run on the CPU.

Capabilities are no obstacle. blood-gpu asks for none, and Git dependencies with native code work once they are allowed.

## What training would need

To keep data on the GPU between steps, a graph has to hold arrays that live there. Today a `Graph` owns `Tensor` values, and
a `Tensor` is a `Vec` in CPU memory. A provider for products cannot change that. It needs a new array type or a new backend interface.

These operations of the v0.5 networks would have to run on the GPU, forwards and backwards:

- matrix products, also with transposed inputs
- addition, subtraction, multiplication and division with broadcasting, and the sums that undo broadcasting in gradients
- `relu`, `exp`, `log` and `sqrt`
- sums and means over an axis, for `layer_norm`
- `log_softmax` and `cross_entropy`
- `take` for embeddings, and its gradient, which adds rows that may repeat
- reshape, permute, slice and join
- random masks for `dropout`, or an upload of each mask
- the update of `Adam` and `GradientDescent`, with their stored averages
- `conv2d` and pooling, for image models only

The program would then upload each batch, and download the loss now and then and the weights at the end. It could also send a whole step
as one batch of GPU work and wait once. We have not built or timed this.

## What failed

| Route | What happened |
|---|---|
| `std.gpu` in Blood 0.0.28 | `rejected unbound_name: std.gpu.Error is not bound` |
| `@kernel` in Blood 0.0.28 | ``rejected syntax_error: attribute `@kernel` is not allowed on a `fn` declaration`` |
| blood-gpu `cuda` on this Mac | It builds, then prints `SKIP: libcuda.so.1 unavailable` and exits with 77, as its page says |
| Compiling Metal code ahead of time | `xcrun: error: unable to find utility "metal", not a developer tool or in PATH`. This needs Xcode. blood-gpu compiles when the program runs, so it does not |
| A helper function that provides `blas.cblas.Live` | ``cannot provide `blas.cblas.Live`: package does not declare capability `.Ffi` ``. Fixed with `ffi: Ffi {}` in the manifest |

## Not tested

- Anything on NVIDIA, AMD or Intel GPUs, or on Linux
- The two open Blood pull requests. We only read their text and comments
- Other Apple chips, a Mac on mains power, or a long run that heats the machine
- MPSGraph and the tensor operations of Metal 4. Apple's Metal specification now recommends the latter over the 8 × 8 instructions we used
- MPS behind the Hematite provider, a training step that stays on the GPU, half precision

## Recommendation

**Wait, and do not add a GPU backend to Hematite now.**

1. The routes are days old. blood-gpu is well made and did all we asked, but its first commit is from 27 December 2026.
   Blood's own answer is still in open pull requests.
2. A provider for products alone gains little. On this Mac, Accelerate trains faster than our GPU provider and needs no new code.
   Use `blas.cblas` for speed on a Mac today, as [the native example](../examples/native) shows.
3. The useful step is a backend interface that keeps arrays on the device. It can be designed and tested on the CPU first.
   That is the first goal of [v0.8](ROADMAP.md#v08-gpu-and-other-backends) and needs no GPU.

Look again when Blood releases `gpu_runtime` or `std.gpu`, or by mid-February 2027. If neither is there by then, a backend on blood-gpu, in a
package outside Hematite, is the best route we know. The goal of "one line" holds for the code. It should also mention the manifest.
