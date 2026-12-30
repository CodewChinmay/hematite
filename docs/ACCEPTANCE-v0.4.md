# v0.4 release contract

Written on 2026-12-30 before any v0.4 library code. The only earlier work was a throwaway prototype that checked
two things: nested calls such as `g.add(g.matmul(x, w)?, b)?` compile, and a function can take a user's own graph function.
Keep the [v0.1](ACCEPTANCE.md), [v0.2](ACCEPTANCE-v0.2.md) and [v0.3](ACCEPTANCE-v0.3.md) guarantees. Record any
change to these criteria and the reason in the [log](ENGINEERING.md) before applying it.

## The program we want to be able to write

```blood
let g = hematite.Graph.new<f64>()
let x = g.input(inputs)
let w = g.input(weights)
let error = g.sub(g.matmul(x, w)?, g.input(targets))?
let loss = g.reduce(g.mul(error, error)?, .Mean)?
let slopes = g.gradient(loss, [w])?
let step = g.value(slopes[0])?
```

## Design

- **A graph records values as they are computed.** `Graph<T>` owns every array. A `Node` is a small copyable handle to one
  of them. There is no global state, no reference counting and no hidden graph.
- **A gradient is made of ordinary nodes.** Each rule is written with the same graph operations, so `gradient` can be
  applied to a gradient. That gives second derivatives without a second set of rules.
- **Only what a wanted value influences is followed.** Everything else costs nothing on the way back.
  *Changed on 2026-12-30:* first planned with separate variables and constants. See the [log](ENGINEERING.md).
- **Programs drop the graph after each step.** Nothing is reused behind the user's back.

Considered and set aside: overloading `View` methods, which needs hidden shared state; and a separate list of hand-written
backward kernels, which is faster to run but cannot be differentiated again.

## Scope

1. **Graph.** `input`, `value`, and `gradient(loss, nodes)`.
2. **Arithmetic** with broadcasting: add, sub, mul, div, neg, and pow with a fixed exponent.
3. **Math:** exp, expm1, log, log1p, sqrt, sin, cos, tan and abs.
4. **Choice:** clip, and `where` with a fixed mask. That covers relu.
5. **Reductions:** sum, mean, min and max, over everything or along one axis.
6. **Shape:** reshape, permute, transpose, broadcast_to, slice, take, concatenate and stack.
7. **Products:** matmul for every rank that `View.matmul` accepts.
8. **Linear algebra:** solve and cholesky.
9. **Checking:** a public function that compares a gradient with finite differences for the user's own function.
10. **Example:** the digit reader without hand-written gradients, and a fitted model whose loss uses `solve` or `cholesky`.

Defer layers, optimizers and fused losses (v0.5), reusing memory between steps (v0.6), forward mode, complex numbers,
and rules for QR, SVD, eigenvalues, cumulative sums and statistics. Contributors are welcome to add those rules once the graph is in.

## Rules at special points

These are choices, so they are written down and tested.

- `abs` has slope 0 at 0.
- `clip` passes the gradient where the value is inside the bounds or equal to one of them, and 0 outside.
- `min` and `max` share the gradient equally between tied elements.
- `take` adds up the gradients of a position that was picked more than once.
- A node that the loss does not depend on has a gradient of zeros.
- A slope that is infinite or NaN is returned as it is, for example `sqrt` at 0. Nothing is hidden or replaced.

## Acceptance checks

1. **Every rule is checked in f64 against central differences**, on seeded random inputs for each supported shape pattern: scalars,
   broadcast axes, empty arrays, axes of length one and ranks one to three. The largest error is at most 1e-6 relative to the size of the gradient.
2. **Every rule is checked against an independent formula** in NumPy, to 1e-12 relative error in f64 and 1e-5 in f32.
   Solve and cholesky scale the limit by the condition number.
3. **Second derivatives** of each smooth rule are checked against central differences of the first, to 1e-5.
4. **Deliberate faults are caught.** Changing the sign, dropping a factor and skipping the sum over a broadcast axis each
   make a check fail, for each family of rules.
5. **Errors are typed and never trap:** a loss that is not a single value, a handle outside the graph, and every shape
   error that the array operation itself reports. A failed operation leaves the graph as it was.
6. **The digit reader trains without hand-written gradients.** Its first gradient matches the hand-derived one to 1e-5 in f32
   and 1e-12 in f64, and it reads at least as many held-out digits as v0.3 (328 of 360), less 1%.
7. **Speed.** Training the digit reader takes at most 1.5 times as long as the hand-written version on the M4.
   We publish the time and the peak memory of both.
8. **Nothing gets slower.** No v0.3 workload regresses by more than 10%.
9. **Release.** The v0.3 release check, plus the new checks in CI on both systems.

## Known limit

A `Node` is only a position. Using one from another graph is an error when it is out of range, and gives the wrong
value when it is not. We document this and look for a way to have the compiler refuse it.
