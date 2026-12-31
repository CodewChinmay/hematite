"""Build the benchmark programs of the pinned v0.3.0 release.

The release's own copy runs the same workloads. No file of the release is changed.
"""

import io
from pathlib import Path
import subprocess
import tarfile
import tempfile


REVISION = "09f18685cf04bb566c747dad455030c7e11c32fa"
BINARY = Path("build/measure-v03")
SCIENCE_BINARY = Path("build/measure-science-v03")


def main():
    archive = subprocess.check_output(["git", "archive", "--format=tar", REVISION])
    BINARY.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(tmp, filter="data")
        subprocess.run(["blood", "pkg", "fetch"], cwd=tmp, check=True)
        for entry, binary in (("benchmarks.main", BINARY), ("benchmarks.science.main", SCIENCE_BINARY)):
            subprocess.run(["blood", "build", "--release", "--frozen", entry,
                            "-o", binary.resolve()], cwd=tmp, check=True)
    print(f"v0.3 baseline {REVISION} at {BINARY} and {SCIENCE_BINARY}")


if __name__ == "__main__":
    main()
