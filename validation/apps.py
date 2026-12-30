"""Independent checks for the three standalone scientific applications."""

import csv
import io
import json
from pathlib import Path
import subprocess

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


if __name__ == "__main__":
    sensors()
    decay()
    heat()
