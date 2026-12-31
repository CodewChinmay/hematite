"""Draw site/speed.png from benchmarks/results/apple-m4-functions.json with headless Chrome.

Usage: python3 benchmarks/banner.py [path to Chrome]
"""

import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SIZE, BITS = 1024, 64
WIDTH, HEIGHT = 838, 206
# Six columns by ten rows, like the other banners.
FONT = {
    "F": "111111 111111 110000 110000 111110 111110 110000 110000 110000 110000",
    "A": "011110 111111 110011 110011 111111 111111 110011 110011 110011 110011",
    "S": "011111 111111 110000 110000 111110 011111 000011 000011 111111 111110",
    "T": "111111 111111 001100 001100 001100 001100 001100 001100 001100 001100",
    "E": "111111 111111 110000 110000 111110 111110 110000 110000 111111 111111",
    "R": "111110 111111 110011 110011 111111 111110 110011 110011 110011 110011",
    "M": "11000011 11100111 11111111 11111111 11011011 11011011 11000011 11000011 11000011 11000011",
    "H": "110011 110011 110011 110011 111111 111111 110011 110011 110011 110011",
    "0": "011110 111111 110011 110011 110011 110011 110011 110011 111111 011110",
    "1": "0110 1110 1110 0110 0110 0110 0110 0110 1111 1111",
    "2": "011110 111111 110011 000011 000110 001100 011000 110000 111111 111111",
    "3": "111110 111111 000011 000011 011110 011110 000011 000011 111111 111110",
    "4": "110011 110011 110011 110011 111111 111111 000011 000011 000011 000011",
    "5": "111111 111111 110000 110000 111110 111111 000011 000011 111111 111110",
    "6": "011111 111111 110000 110000 111110 111111 110011 110011 111111 011110",
    "7": "111111 111111 000011 000011 000110 000110 001100 001100 001100 001100",
    "8": "011110 111111 110011 110011 011110 011110 110011 110011 111111 011110",
    "9": "011110 111111 110011 110011 111111 011111 000011 000011 111111 111110",
    ".": "00 00 00 00 00 00 00 00 11 11",
    "x": "00000 00000 00000 00000 11011 11111 01110 01110 11111 11011",
}


def letters(word, x, y, width, height):
    """Rectangles of a word stretched to a box."""
    rows = [FONT[c].split() for c in word]
    columns = sum(len(r[0]) + 1 for r in rows) - 1
    w, h, path = width / columns, height / 10, []
    for glyph in rows:
        for j, row in enumerate(glyph):
            for run in re.finditer("1+", row):
                path.append(f"M{x + run.start() * w:.2f} {y + j * h:.2f}h{len(run[0]) * w + .3:.2f}v{h + .3:.2f}h{-len(run[0]) * w - .3:.2f}z")
        x += (len(glyph[0]) + 1) * w
    return "".join(path)


def page(rows, press):
    left, step, big = 392, 107, []
    for i, r in enumerate(rows):
        for key, y, height, ink in (("plain", 54, 50, "#e25237"), ("numpy", 125, 38, "#e9e4da")):
            word = f"{r[key]:.1f}x"
            columns = sum(len(FONT[c].split()[0]) + 1 for c in word) - 1
            big.append(f'<path fill="{ink}" d="{letters(word, left + i * step, y, columns * height / 12.5, height)}"/>')
    return f"""<!doctype html><meta charset="utf-8"><style>
html,body {{ margin:0; background:#0b0a0a }} body {{ width:{WIDTH}px; height:{HEIGHT}px; position:relative; overflow:hidden }}
svg {{ position:absolute; left:0; top:0 }} text {{ font:13px "SF Mono",ui-monospace,Menlo,"DejaVu Sans Mono",monospace; fill:#9c9790 }}
.name {{ font-size:16px; fill:#e9e4da }}
</style>
<svg width="{WIDTH}" height="{HEIGHT}"><defs>{press}</defs>
<g filter="url(#press)"><path fill="#e9e4da" d="{letters('FASTER', 26, 24, 232, 50)}"/>
<path fill="#e25237" d="M26 86h232v68h-232z"/><path fill="#0b0a0a" d="{letters('MATH', 39, 95, 206, 50)}"/>{"".join(big)}</g>
{"".join(f'<text class="name" x="{left + i * step}" y="40">{r["name"]}</text>' for i, r in enumerate(rows))}
<text class="name" x="290" y="76">vs raw</text><text class="name" x="290" y="95">Blood</text><text class="name" x="290" y="150">vs NumPy</text>
<text x="26" y="184">higher is faster</text>
<text x="{left}" y="184">f64, 1024 × 1024 values, one thread, Apple M4</text></svg>"""


def main():
    report = json.loads((ROOT / "benchmarks/results/apple-m4-functions.json").read_text())
    ratio = lambda r, side: statistics.median(r[f"{side}_us"]) / statistics.median(r["head_us"])
    rows = [dict(name=r["function"], plain=ratio(r, "plain"), numpy=ratio(r, "numpy"))
            for r in report["results"] if r["n"] == SIZE and r["bits"] == BITS]
    # The ink effect of the project page.
    press = re.search(r'<filter id="press".*?</filter>', (ROOT / "index.html").read_text(), re.S)[0]
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "speed.html"
        source.write_text(page(rows, press))
        subprocess.run([sys.argv[1] if len(sys.argv) > 1 else CHROME, "--headless", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={folder}/chrome",
                        "--force-device-scale-factor=2", f"--window-size={WIDTH},{HEIGHT}", f"--screenshot={ROOT / 'site/speed.png'}",
                        source.as_uri()], check=True, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
