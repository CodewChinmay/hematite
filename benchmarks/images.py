"""Compare the Blood and PyTorch digit readers on macOS, one process per run."""

from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
from statistics import mean, median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

THREADS = {name: "1" for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
                                  "MKL_NUM_THREADS", "OMP_NUM_THREADS")}
os.environ.update(THREADS)

import numpy as np

DATA = "examples/digits/data/digits.csv"
CUT, BATCH, EPOCHS = 1437, 64, 30


def pytorch(folder, data, cut, epochs):
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    table = torch.from_numpy(np.loadtxt(data, delimiter=",", dtype=np.float32))
    x = table[:, :64].contiguous().view(-1, 1, 8, 8)
    labels = table[:, 64].long()
    weights = load_file(folder / "start.safetensors")
    filters, output = (weights[name].requires_grad_() for name in ("filters", "output"))

    def scores(batch):
        maps = F.conv2d(batch, filters, padding=1)
        return F.max_pool2d(F.relu(maps), 2).flatten(1) @ output

    if epochs == 0:
        loss = F.cross_entropy(scores(x[:BATCH]), labels[:BATCH])
        loss.backward()
        first = dict(blood_loss=np.load(folder / "loss.npy").item(), torch_loss=loss.item())
        first["loss_error"] = abs(first["blood_loss"] - first["torch_loss"])
        for name, value in weights.items():
            ref = np.load(folder / f"{name}.npy")
            actual = value.grad.numpy()
            np.testing.assert_allclose(actual, ref, atol=1e-5, rtol=0, equal_nan=False)
            first[name + "_max_abs_error"] = float(np.max(np.abs(actual - ref)))
        if not first["loss_error"] <= 1e-5:
            raise ValueError(first)
        return first

    adam = torch.optim.Adam([filters, output], lr=0.01)
    start = perf_counter_ns()
    for _ in range(epochs):
        for i in range(0, cut, BATCH):
            end = min(i + BATCH, cut)
            adam.zero_grad()
            loss = F.cross_entropy(scores(x[i:end]), labels[i:end])
            loss.backward()
            adam.step()
    elapsed = perf_counter_ns() - start
    with torch.no_grad():
        correct = (scores(x[cut:]).argmax(1) == labels[cut:]).sum().item()
    return dict(nanoseconds=elapsed, correct=correct, total=len(labels) - cut)


def measure(command):
    result = subprocess.run(["/usr/bin/time", "-l", *command], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    rss = re.search(r"(\d+)\s+maximum resident set size", result.stderr)
    row = json.loads(result.stdout)
    if row["total"] != 360 or not 0 <= row["correct"] <= 360:
        raise ValueError(row)
    return dict(row, peak_rss_bytes=int(rss[1]), accuracy=row["correct"] / 360)


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def main():
    if platform.system() != "Darwin":
        raise SystemExit("Peak RSS uses macOS /usr/bin/time -l")
    Path("build").mkdir(exist_ok=True)
    builds = [["blood", "build", "--release", "--frozen", f"images.{name}.main",
               "-o", f"build/{name}-images"] for name in ("train", "predict")]
    for command in builds:
        subprocess.run(command, check=True, stdout=sys.stderr)
    report = dict(commit=output("git", "rev-parse", "HEAD"),
                  tracked_changes=bool(output("git", "status", "--porcelain", "--untracked-files=no")),
                  cpu=output("sysctl", "-n", "machdep.cpu.brand_string"), system=platform.platform(),
                  cores=os.cpu_count(), blood_version=output("blood", "--version"), build=builds,
                  clang=output("clang", "--version").splitlines()[0], python=platform.python_version(),
                  torch_version=version("torch"), numpy=np.__version__, safetensors=version("safetensors"),
                  threads=THREADS, provider="hematite.Portable", train_rows=CUT, batch=BATCH,
                  epochs=EPOCHS, adam=dict(lr=0.01, betas=[0.9, 0.999], eps=1e-8), pairs=[])
    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(1, 6):
            folder = Path(tmp) / str(seed)
            folder.mkdir()
            train = ["build/train-images", DATA, folder, str(CUT), str(seed)]
            subprocess.run([*train, "0"], check=True)
            first = pytorch(folder, DATA, CUT, 0)
            report["pairs"].append(dict(seed=seed, first=first))

        for pair in report["pairs"]:
            seed = pair["seed"]
            folder = Path(tmp) / str(seed)
            commands = dict(blood=["build/train-images", DATA, folder, str(CUT), str(seed), str(EPOCHS)],
                            torch=[sys.executable, __file__, "--torch", folder])
            pair["order"] = ["blood", "torch"] if seed % 2 else ["torch", "blood"]
            for name in pair["order"]:
                load = os.getloadavg()
                pair[name] = dict(measure(commands[name]), load_before=load)
            reload = folder / "reload.npy"
            subprocess.run(["build/predict-images", DATA, folder / "model.safetensors", str(CUT), reload],
                           check=True)
            original = folder / "scores.npy"
            scores = np.load(original)
            if (scores.shape != (360, 10) or not np.isfinite(scores).all()
                    or original.read_bytes() != reload.read_bytes()):
                raise ValueError(f"invalid or changed scores for seed {seed}")
            pair["identical_scores"] = True

    for name in ("blood", "torch"):
        rows = [pair[name] for pair in report["pairs"]]
        report[name] = dict(mean_accuracy=mean(row["accuracy"] for row in rows),
                            median_ns=median(row["nanoseconds"] for row in rows),
                            median_peak_rss_bytes=median(row["peak_rss_bytes"] for row in rows))
    print(json.dumps(report, indent=2, allow_nan=False))
    if abs(report["blood"]["mean_accuracy"] - report["torch"]["mean_accuracy"]) > 0.01:
        raise SystemExit("Mean accuracies differ by more than one percentage point")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--torch"]:
        print(json.dumps(pytorch(Path(sys.argv[2]), DATA, CUT, EPOCHS)))
    else:
        main()
