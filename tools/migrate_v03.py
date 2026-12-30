"""Rewrite Blood source from Hematite v0.2 to v0.3 by naming the f64 element type.

    python3 tools/migrate_v03.py FILE.blood ...

Files are changed in place, so commit first and read the diff. The rules look at
names only. If your project has its own type called View or Tensor, undo those edits.
"""

from pathlib import Path
import re
import sys

MAKERS = "zeros|ones|full|scalar|eye|iota|arange|linspace|uniform|normal|from_vec|from_npy"
RULES = [
    # Constructors: Tensor.zeros(shape) -> Tensor.zeros<f64>(shape)
    (re.compile(rf"\b(Tensor\.(?:{MAKERS}))\("), r"\1<f64>("),
    (re.compile(r"\b(View\.from_slice)\("), r"\1<f64>("),
    # Types: x: hematite.View -> x: hematite.View<f64>
    (re.compile(r"(?<=[\s:\[<(])((?:hematite\.)?(?:View|Tensor))\b(?![.<\w])(?=[\s,)\]>=]|$)"), r"\1<f64>"),
]


def migrate(text):
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if not line.lstrip().startswith("//"):
            for pattern, new in RULES:
                line = pattern.sub(new, line)
            lines[i] = line
    return "\n".join(lines)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for name in sys.argv[1:]:
        path = Path(name)
        old = path.read_text(encoding="utf-8")
        new = migrate(old)
        if new != old:
            path.write_text(new, encoding="utf-8")
            print(f"changed {name}")


if __name__ == "__main__":
    main()
