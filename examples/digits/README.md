# Handwritten digits

A neural network with one hidden layer, trained and run in Blood. Hematite does the matrix products,
broadcasting and reductions. ReLU, exponentials and the parameter update are plain loops.

From the repository root:

```bash
blood build --release digits.train.main -o build/train && ./build/train
```

This rewrites `model.csv` and prints accuracy. The committed model reads 333 of 360 held-out digits
correctly (92.5%) and all 1,437 training digits. The held-out rows are the last 360 of the file. Training
settings were chosen on part of the training rows. A library made for machine learning can do better.

To build the browser version you need `wasm-ld` (part of LLVM's lld):

```bash
blood build --release digits.web --emit cdylib --target wasm32-unknown-unknown -o examples/digits/digits.wasm
```

Then serve this folder over HTTP and open `index.html`.

`data/digits.csv` is scikit-learn's copy of the test part of
[Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
by E. Alpaydin and C. Kaynak, licensed CC BY 4.0, with pixels divided by 16.
