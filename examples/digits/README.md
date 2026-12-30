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
products run on `hematite.Portable`, so it needs no native code. Only the gradients are derived by hand.

```bash
mkdir -p build/network-weights
blood build --release digits.network.main -o build/network
./build/network examples/digits/data/digits.csv build/network-weights
```

It reads 328 of 360 held-out digits (91.1%). It does not shift or stretch the training digits, which the
model on the page does. Weights are saved as `.npy` files.

## Rebuild the browser version

To rebuild the browser version you need `wasm-ld` (part of LLVM's lld):

```bash
blood build --release digits.web --emit cdylib --target wasm32-unknown-unknown -o examples/digits/digits.wasm
```

Then serve this folder over HTTP and open `index.html`.

`data/digits.csv` is scikit-learn's copy of the test part of
[Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
by E. Alpaydin and C. Kaynak, licensed CC BY 4.0, with pixels divided by 16.
