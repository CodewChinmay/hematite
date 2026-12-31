"""Independent checks for the standalone scientific applications."""

import csv
import io
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


DATA = Path("examples/data")


def run(app, payload=b""):
    raw = subprocess.check_output([f"build/{app}"], input=payload, timeout=30)
    return json.loads(raw)


def refuse(app, payload):
    raw = subprocess.run([f"build/{app}"], input=payload, capture_output=True, timeout=30)
    if raw.returncode != 1 or b"blood failure:" not in raw.stderr or raw.stdout:
        raise AssertionError(f"{app} did not return a typed failure: {raw}")


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12, equal_nan=False, strict=True)


def sensors():
    payload = (DATA / "sensors.csv").read_bytes()
    result = run("sensors", payload)
    reader = csv.reader(io.StringIO(payload.decode()))
    columns = next(reader)
    raw = np.array([[float(s or "nan") for s in row] for row in reader])
    x = raw[np.isfinite(raw).all(axis=1)]
    if result["columns"] != columns or result["rows"] != 8 or result["skipped"] != 2:
        raise AssertionError("incorrect CSV interpretation")
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
    close(result["means"], mean)
    close(result["sample_stddev"], sd)
    close(result["peak_abs_z"], np.abs((x - mean) / sd).max(axis=0))
    close(result["correlation"], np.corrcoef(x, rowvar=False).ravel())
    # One variable, UTF-8 BOM, escaped quotes, CRLF and nonnumeric data.
    single = run("sensors", b'\xef\xbb\xbf"V""1"\r\n1\r\noops\r\n3\r\n')
    if single["columns"] != ['V"1'] or single["skipped"] != 1 or single["correlation"] != [1]:
        raise AssertionError("bad single-channel report")
    for bad in (b"", b"x,y\n1\n2,3\n", b"x\n1\n", b"x\n1\n1\n", b"x\nnan\ninf\n"):
        refuse("sensors", bad)
    print("sensors: means, sample SD, peak scores, correlations and CSV handling passed")


def regression():
    payload = (DATA / "regression.csv").read_bytes()
    got = run("regression", payload)
    x = np.genfromtxt(io.BytesIO(payload), skip_header=1, delimiter=",")
    x = x[np.isfinite(x).all(axis=1)]
    if got["rows"] != 59 or got["skipped"] != 1 or got["terms"][-1] != "intercept" or got["outcome"] != "heating":
        raise AssertionError("incorrect regression input")
    y = x[:, -1].copy()
    design = np.column_stack([x[:, :-1], np.ones(len(x))])
    # Independent route: normal equations on centered, scaled predictors.
    mid, spread = design[:, :-1].mean(axis=0), design[:, :-1].std(axis=0)
    z = (design[:, :-1] - mid) / spread
    slopes = np.linalg.solve(z.T @ z, z.T @ (y - y.mean())) / spread
    beta = np.append(slopes, y.mean() - slopes @ mid)
    rest = y - design @ beta
    variance = rest @ rest / (len(y) - design.shape[1])
    np.testing.assert_allclose(got["coefficients"], beta, rtol=1e-11)
    np.testing.assert_allclose(got["standard_errors"], np.sqrt(np.diag(np.linalg.inv(design.T @ design)) * variance), rtol=1e-10)
    np.testing.assert_allclose(got["r_squared"], 1 - rest @ rest / ((y - y.mean()) ** 2).sum(), rtol=1e-12)
    np.testing.assert_allclose(got["residual_sd"], np.sqrt(variance), rtol=1e-12)
    for bad in (b"y\n1\n2\n3\n", b"a,b,y\n1,2,3\n2,3,4\n4,4,4\n",
                b"a,b,y\n1,2,3\n2,4,4\n3,6,4\n4,8,1\n5,10,2\n"):
        refuse("regression", bad)
    print("regression: coefficients, standard errors, fit and refusals passed")


def decay():
    payload = (DATA / "decay.csv").read_bytes()
    t, y = np.loadtxt(io.BytesIO(payload), skiprows=1, delimiter=",").T
    got = run("decay", payload)
    # Independent joint Gauss-Newton fit. The Blood program eliminates
    # amplitude analytically and bisects a one-dimensional derivative.
    amplitude, rate = float(y[0]), 0.5
    for _ in range(25):
        e = np.exp(-rate * t)
        jacobian = np.column_stack([e, -amplitude * t * e])
        delta, *_ = np.linalg.lstsq(jacobian, y - amplitude * e, rcond=None)
        amplitude += delta[0]
        rate += delta[1]
        if np.max(np.abs(delta)) < 1e-14:
            break
    else:
        raise AssertionError("independent fit did not converge")
    rmse = np.sqrt(np.mean((y - amplitude * np.exp(-rate * t)) ** 2))
    close([got[k] for k in ("rate", "amplitude", "half_life", "rmse")],
          [rate, amplitude, np.log(2) / rate, rmse])
    np.testing.assert_allclose([got["amplitude"], got["rate"]], [2.5, 0.65], rtol=0.05, atol=0)
    for k in [0.1, 1.4]:
        data = "time,signal\n" + "".join(f"{i},{3*np.exp(-k*i):.17g}\n" for i in range(6))
        fit = run("decay", data.encode())
        close([fit["amplitude"], fit["rate"]], [3.0, k])
    for bad in (b"x,y\n0,1\n1,2\n", b"x,y\n0,1\n1,-2\n", b"x\n1\n2\n"):
        refuse("decay", bad)
    print(f"decay: rate={rate:.9g}, amplitude={amplitude:.9g}, RMSE={rmse:.9g}")


def gaussian_loss(p, x, y):
    """Loss and gradient by the textbook formulas, with an explicit inverse and no Cholesky factor."""
    length, signal, noise = np.exp(p)
    squares = (x[:, None] - x) ** 2
    smooth = signal**2 * np.exp(-squares / (2 * length**2))
    covariance = smooth + noise**2 * np.eye(len(x))
    inverse = np.linalg.inv(covariance)
    weights = inverse @ y
    size = np.log(np.linalg.eigvalsh(covariance)).sum()
    loss = 0.5 * (y @ weights + size + len(x) * np.log(2 * np.pi))
    changes = (smooth * squares / length**2, 2 * smooth, 2 * noise**2 * np.eye(len(x)))
    slopes = [0.5 * (np.trace(inverse @ d) - weights @ d @ weights) for d in changes]
    return loss, np.array(slopes), inverse, weights


def gaussian():
    payload = (DATA / "gaussian.csv").read_bytes()
    x, y = np.loadtxt(io.BytesIO(payload), skiprows=1, delimiter=",").T
    got = run("gaussian", payload)
    if got["rows"] != 40 or got["skipped"] != 0 or got["x"] != [2.5, 5, 7, 12]:
        raise AssertionError("incorrect Gaussian process input")
    center = y.mean()
    y = y - center
    # Newton steps from the values that made the data. The Blood program uses gradient descent from another start.
    p = np.log([1.5, 1.5, 0.2])
    for _ in range(30):
        slopes = gaussian_loss(p, x, y)[1]
        curvature = np.column_stack([(gaussian_loss(p + h, x, y)[1] - gaussian_loss(p - h, x, y)[1]) / 2e-5
                                     for h in 1e-5 * np.eye(3)])
        step = np.linalg.solve(curvature, slopes)
        p -= step
        if np.abs(step).max() < 1e-11:
            break
    else:
        raise AssertionError("independent fit did not converge")
    if np.linalg.eigvalsh((curvature + curvature.T) / 2).min() <= 0:
        raise AssertionError("the independent fit is not a minimum")
    fitted = np.array([got[k] for k in ("length_scale", "signal", "noise")])
    np.testing.assert_allclose(fitted, np.exp(p), rtol=1e-8)
    # The program stops when every slope is below 1e-8. Check that at its own answer, with room for rounding.
    after, slopes, inverse, weights = gaussian_loss(np.log(fitted), x, y)
    np.testing.assert_allclose(slopes, 0, atol=2e-8)
    close([got["loss_before"], got["loss_after"]], [gaussian_loss(np.array([0, 0, -1.0]), x, y)[0], after])
    cross = fitted[1]**2 * np.exp(-(np.array(got["x"])[:, None] - x) ** 2 / (2 * fitted[0]**2))
    mean = center + cross @ weights
    sd = np.sqrt(fitted[1]**2 - np.einsum("ij,jk,ik->i", cross, inverse, cross))
    np.testing.assert_allclose(got["mean"], mean, rtol=1e-11)
    np.testing.assert_allclose(got["sd"], sd, rtol=1e-11)
    # A constant outcome has no best fit: the signal and the noise shrink toward zero.
    for bad in (b"x\n1\n2\n", b"x,y\n1,2\n", b"x,y\n0,1\n1,1\n2,1\n"):
        refuse("gaussian", bad)
    errors = (np.abs(fitted / np.exp(p) - 1).max(), np.abs(slopes).max(),
              abs(got["loss_after"] - after), np.abs(got["mean"] - mean).max(), np.abs(got["sd"] - sd).max())
    print("gaussian: errors of the fit {:.2g}, slope {:.2g}, loss {:.2g}, mean {:.2g}, sd {:.2g}".format(*errors))


def heat():
    got = run("heat")
    m, n, steps, r = (got[k] for k in ("rows", "cols", "steps", "r"))
    if (m, n, steps, r) != (25, 33, 40, 0.2):
        raise AssertionError("unexpected grid or time step")
    x = np.asarray(got["field"]).reshape(m, n)
    if np.any(x[[0, -1], :]) or np.any(x[:, [0, -1]]) or x.min() < 0:
        raise AssertionError("invalid boundary or negative temperature")
    initial = np.outer(np.sin(np.linspace(0, np.pi, m)), np.sin(np.linspace(0, np.pi, n)))
    factor = 1 - 4*r + 2*r*(np.cos(np.pi / (m-1)) + np.cos(np.pi / (n-1)))
    analytic = initial * factor**steps
    close(x, analytic)
    print(f"heat: {x.size} cells at step {steps}, max absolute error {np.max(np.abs(x - analytic)):.3g}")


def network():
    """Reload the saved f32 weights and repeat the predictions in NumPy."""
    table = np.loadtxt("examples/digits/data/digits.csv", delimiter=",")
    x, labels = table[:, :64], table[:, 64].astype(int)
    with tempfile.TemporaryDirectory() as tmp:
        command = ["build/network", "examples/digits/data/digits.csv", tmp]
        errors = json.loads(subprocess.check_output([*command, "check"], timeout=60))
        for dtype, limit in (("f32", 1e-5), ("f64", 1e-12)):
            if not 0 <= errors[dtype] <= limit:
                raise AssertionError(f"first gradient differs from manual reference: {errors}")
        print(f"network: maximum absolute errors on the first batch {errors}")
    for mode in ("graph", "manual"):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["build/network", "examples/digits/data/digits.csv", tmp]
            if mode == "manual":
                args.append(mode)
            got = json.loads(subprocess.check_output(args, timeout=60))
            check_network_weights(mode, tmp, got, x, labels)


def check_network_weights(mode, tmp, got, x, labels):
    w1, b1, w2, b2 = (np.load(Path(tmp) / f"{name}.npy") for name in ("w1", "b1", "w2", "b2"))
    if [w.dtype for w in (w1, b1, w2, b2)] != [np.float32] * 4 or w1.shape != (64, 32) or w2.shape != (32, 10):
        raise AssertionError("incorrect weights")
    scores = np.maximum(x @ w1 + b1, 0) @ w2 + b2
    right = scores.argmax(axis=1) == labels
    likelihood = np.exp(scores - scores.max(axis=1, keepdims=True))
    likelihood /= likelihood.sum(axis=1, keepdims=True)
    loss = -np.log(likelihood[np.arange(1437), labels[:1437]]).mean()
    np.testing.assert_allclose(got["train_loss"], loss, rtol=1e-4)
    for name, part in (("train_accuracy", right[:1437]), ("held_out_accuracy", right[1437:])):
        # NumPy works in f64 here, so allow one digit on the border between two classes.
        if abs(got[name] * len(part) - part.sum()) > 1.001:
            raise AssertionError(f"{name}: {got[name]} but NumPy finds {part.mean()}")
    if not got["held_out_accuracy"] >= 325 / 360 or right[1437:].sum() < 325:
        raise AssertionError(f"the network did not learn: {got}")
    print(f"network ({mode}): f32 weights give the same loss and accuracy in NumPy, {right[1437:].sum()} of 360 held-out digits")


def images():
    """Train on a prefix and compare all validation score bits across processes."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        data = folder / "validation.csv"
        with open("examples/digits/data/digits.csv") as source:
            data.write_text("".join(next(source) for _ in range(1437)))
        result = json.loads(subprocess.check_output(
            ["build/train-images", data, folder, "1200", "42", "5"], timeout=10))
        scores = folder / "scores.npy"
        reload = folder / "reload.npy"
        subprocess.run(["build/predict-images", data, folder / "model.safetensors", "1200", reload],
                       check=True, timeout=10)
        if scores.read_bytes() != reload.read_bytes():
            raise AssertionError("reloaded scores differ")
        y = np.load(scores)
        if y.shape != (237, 10) or y.dtype != np.float32 or not np.isfinite(y).all():
            raise AssertionError("invalid digit scores")
        correct = int((y.argmax(axis=1) == np.loadtxt(data, delimiter=",")[1200:, -1]).sum())
        if correct < 210 or result["correct"] != correct or result["total"] != 237:
            raise AssertionError(result)
        print(f"images: {correct}/237 validation digits, identical scores after reload")



def letters():
    """Train briefly, reload the weights in the other program and compute the losses again."""
    alphabet = "\n !\"'(),-.:;?abcdefghijklmnopqrstuvwxyz"
    path = "examples/letters/alice.txt"
    text = np.array([alphabet.index(c) for c in Path(path).read_text(encoding="ascii").lower()])
    cut = len(text) * 9 // 10
    answers = text[cut + 8:]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        got = json.loads(subprocess.check_output(["build/train-letters", path, folder, "1", "300"], timeout=30))
        story = subprocess.check_output(["build/generate-letters", path, folder / "model.safetensors",
                                         folder / "reload.npy", "7", "50"], timeout=30, text=True)
        if (folder / "scores.npy").read_bytes() != (folder / "reload.npy").read_bytes():
            raise AssertionError("reloaded scores differ")
        y = np.load(folder / "scores.npy")
    if y.shape != (len(answers), len(alphabet)) or y.dtype != np.float32 or got["letters"] != len(answers):
        raise AssertionError("invalid letter scores")
    y = y.astype(np.float64)
    top = y.max(axis=1)
    loss = (np.log(np.exp(y - top[:, None]).sum(axis=1)) + top - y[np.arange(len(y)), answers]).mean()
    counts = np.bincount(text[:cut], minlength=len(alphabet)) + 1
    by_frequency = -np.log(counts / counts.sum())[answers].mean()
    np.testing.assert_allclose(got["after"], loss, rtol=1e-6)
    np.testing.assert_allclose(got["by_frequency"], by_frequency, rtol=1e-12)
    if not loss < by_frequency - 0.3 or len(story) != len("Alice was ") + 50 + 1:
        raise AssertionError(f"the letter model did not learn: {got}, {story!r}")
    print(f"letters: held-out loss {loss:.3f} against {by_frequency:.3f} by letter frequency, identical scores after reload")


def recall():
    """The model with attention must answer nearly everything, and the one without it no more than a guess explains."""
    got = run("recall")
    if got["questions"] != 2000 or len(got["attention"]) != 3 or len(got["equal_weights"]) != 3:
        raise AssertionError(f"incomplete report: {got}")
    if min(got["attention"]) < 1950 or max(got["equal_weights"]) > 1000 or not 600 < got["most_frequent_digit"] < 1000:
        raise AssertionError(f"attention made no clear difference: {got}")
    print(f"recall: {got['attention']} of 2000 right with attention, {got['equal_weights']} with equal weights")


if __name__ == "__main__":
    sensors()
    regression()
    decay()
    gaussian()
    heat()
    network()
    images()
    letters()
    recall()
