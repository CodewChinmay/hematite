"""Build the same shared benchmark code against the pinned v0.1.0 tree."""

import io
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


REVISION = "42c95238996f854b51265f41f30a327effb643ca"


def main():
    archive = subprocess.check_output(["git", "archive", "--format=tar", REVISION])
    binary = Path("build/measure-v01").resolve()
    binary.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(tmp, filter="data")
        # No library source, manifest or lockfile is changed in this copy.
        shutil.copyfile("benchmarks/main.blood", Path(tmp) / "benchmarks/main.blood")
        subprocess.run(["blood", "pkg", "fetch"], cwd=tmp, check=True)
        subprocess.run(["blood", "build", "--release", "--frozen", "benchmarks.main",
                        "-o", binary], cwd=tmp, check=True)
    print(f"v0.1 baseline {REVISION} at {binary}")


if __name__ == "__main__":
    main()
