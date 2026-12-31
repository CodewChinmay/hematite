# Handwritten digits

A neural network with one hidden layer, trained and run in Blood. Hematite does the matrix products,
broadcasting and reductions. ReLU, exponentials and the parameter update are plain loops.

From the repository root:

```bash
blood build --release digits.train.main -o build/train && ./build/train
```

This rewrites `model.csv` and prints accuracy. The committed model reads 341 of 360 held-out digits
correctly (94.7%) and 1,436 of 1,437 training digits. The held-out rows are the last 360 of the file. Training
settings were chosen on part of the training rows. A library made for machine learning can do better.

Training slightly rotates, slants, stretches and moves each digit, which matters more for new handwriting
than for the held-out rows. The page crops a drawing, scales it and thickens thin strokes to match the
training data.

## The same task in f32

[network.blood](network.blood) trains a network of the same size in f32. Every matrix step is a library call and
products run on `hematite.Portable`, so it needs no native code. Each step builds a fresh `Graph` for the two layers,
`relu` and `cross_entropy`. One call to `gradient` gives both weight and bias updates,
and `Tensor.apply` changes the weights in place.

```bash
mkdir -p build/network-weights
blood build --release digits.network.main -o build/network
./build/network examples/digits/data/digits.csv build/network-weights
```

It reads 328 of 360 held-out digits (91.1%). It does not shift or stretch the training digits, which the
model on the page does. Weights are saved as `.npy` files.

Append `check` to the network command to compare all 2,410 first-step gradients with the manual
calculation in each precision. Append `manual` to train with the v0.3 reference instead.
Both trainers start with seed 20261230 and use the same 4,000 batches of 32 rows drawn with
replacement from the first 1,437 images, with a learning rate of 0.2.

### Training on Apple M4

Run from the root on macOS after `blood pkg fetch`. The driver builds the release executable.

```bash
python3 benchmarks/digits.py > digits-results.json
```

| Method | Training ms, median [Q1–Q3] | Median peak RSS | Correct |
|---|---:|---:|---:|
| Manual | 128.93 [128.30–131.19] | 4.31 MiB | 328/360 |
| Graph | 141.52 [139.85–147.19] | 4.42 MiB | 328/360 |

The median paired time ratio was 1.09×. [Raw runs and environment](../../benchmarks/results/apple-m4-digits.json)
cover nine pairs on macOS 27.3.1 with Blood 0.0.28. Four pairs ran manual first and five ran Graph
first. Each block began with a correctness run and three warm-ups per method. Each run starts a
new process. Blood times initialization and training only. Peak RSS from macOS `/usr/bin/time -l`
covers the entire process, including CSV loading, saving weights and scoring.

## Rebuild the browser version

To rebuild the browser version you need `wasm-ld` (part of LLVM's lld):

```bash
blood build --release digits.web --emit cdylib --target wasm32-unknown-unknown -o examples/digits/digits.wasm
```

Then serve this folder over HTTP and open `index.html`.

`data/digits.csv` is scikit-learn's copy of the test part of
[Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
by E. Alpaydin and C. Kaynak, licensed CC BY 4.0, with pixels divided by 16.
