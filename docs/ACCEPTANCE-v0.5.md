# v0.5 release contract

Written on 2026-12-31 before any v0.5 library code.
Keep the [v0.1](ACCEPTANCE.md), [v0.2](ACCEPTANCE-v0.2.md), [v0.3](ACCEPTANCE-v0.3.md) and [v0.4](ACCEPTANCE-v0.4.md) guarantees.
Record any change to these criteria and the reason in the [log](ENGINEERING.md) before applying it.

## The program we want to be able to write

Names may still change while we build. The shape of the program should not.

```text
let adam = hematite.Adam.new(weights, 0.001)?
for step in 0..steps {
    let g = hematite.Graph.new<f32>()
    let w = g.inputs(weights)
    let h = g.max_pool2d(g.relu(g.conv2d(g.input(images), w[0])?)?, 2)?
    let scores = g.matmul(g.reshape(h, [batch, features])?, w[1])?
    let loss = g.cross_entropy(scores, classes)?
    let slopes = g.gradient(loss, w)?
    adam.step(mut weights, g.values(slopes)?)?
}
let bytes = hematite.to_safetensors(weights)?
```

## Design

- **A model is a list of named tensors.** `NamedTensor<T>` holds a name and a `Tensor<T>`. The same list goes into the graph, the
  optimizer and the file. There is no module class, no registration and no hidden state.
- **A layer is a graph operation.** Its weights are ordinary nodes. A dense layer is `matmul` and `add`, and an embedding is `take`,
  so they need documentation and not new functions.
- **One optimizer holds the state of all weights.** `step` takes the weights and their gradients in the same order. It checks
  everything before it changes anything.
- **Randomness is passed in.** Dropout and starting weights take a `std.rand.Rng`. Nothing draws numbers behind the user's back.
- **Files are bytes.** The library reads and writes `Vec<u8>` and asks for no permission. The program opens the file.

Considered and set aside: layer objects that own their weights, which make saving and updating a network need one method per
layer type; and one optimizer state per tensor, which every program would have to keep in a list of its own.

## Scope

1. **Scores and losses:** `log_softmax` and `cross_entropy` for arrays and graphs, and `relu` in graphs.
2. **Images:** two-dimensional convolution, max pooling and mean pooling, for arrays and graphs.
3. **Training aids:** dropout, and layer normalization over the last axes.
4. **Starting weights:** He and Xavier.
5. **Optimizers:** gradient descent, momentum and Adam.
6. **Files:** safetensors in f32 and f64.
7. **Example:** a small convolutional network that trains, saves, loads and predicts.

Defer batch normalization, which needs running averages and a training switch; learning rate schedules; recurrent and attention layers;
`.npz` files (v0.7); threads and SIMD math (v0.6); and other element types. *This changes the first roadmap, which listed `.npz` for v0.5.*
`safetensors` already moves weights to and from Python.

## Acceptance checks

1. **Forward values** match an independent NumPy calculation: exactly for integer inputs and maxima, to 1e-12 in f64 and 1e-5 in f32
   otherwise, scaled by the sum of absolute values where terms can cancel.
2. **Large scores are safe.** `log_softmax` of `[0, 1000]` is `[-1000, 0]`, and `cross_entropy` is finite for every finite input whose
   result can be represented.
3. **Gradients** of every new operation pass `check_gradient` at its documented limits, for first and second derivatives where they exist, and match an
   independent formula to 1e-12 in f64 and 1e-5 in f32.
4. **Optimizers.** 100 steps match a NumPy version to 1e-12 in f64 and 1e-5 in f32. That version was compared once with `torch.optim`, and the log names the
   settings and versions. A refused step changes neither weights nor state.
5. **Files.** Python's `safetensors` package reads ours and we read its files, bit for bit. Damaged files give typed errors, never a trap, and are
   refused before memory is allocated for their values.
6. **The network trains in Blood** with no hand-written gradient and no FFI. Settings are chosen without the 360 held-out digits. Accuracy and training
   time over five seeds are published beside the same network in PyTorch, with raw results, also where we are slower. The mean accuracy is within one
   percentage point of PyTorch's. A separate program loads the saved weights and predicts the same bits.
7. **Deliberate faults are caught** in every new rule: a wrong sign, a missing factor, and a wrong stride or offset.
8. **Nothing gets slower.** No v0.4 workload regresses by more than 10%, and the dense digit reader stays within 1.5 times its hand-written version.
9. **Release.** The v0.4 release check, plus the new checks in CI on all three systems.
