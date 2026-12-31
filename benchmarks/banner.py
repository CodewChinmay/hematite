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
    data = json.dumps(rows)
    return f"""<!doctype html><meta charset="utf-8"><style>
html,body {{ margin:0; background:#0b0a0a }} body {{ width:{WIDTH}px; height:{HEIGHT}px; position:relative; overflow:hidden }}
svg,canvas {{ position:absolute; left:0; top:0 }} text {{ font:13px "SF Mono",ui-monospace,Menlo,"DejaVu Sans Mono",monospace; fill:#9c9790 }}
</style>
<canvas id="c" width="{WIDTH * 2}" height="{HEIGHT * 2}" style="width:{WIDTH}px;height:{HEIGHT}px"></canvas>
<svg width="{WIDTH}" height="{HEIGHT}"><defs>{press}</defs>
<g filter="url(#press)"><path fill="#e9e4da" d="{letters('FASTER', 26, 24, 232, 50)}"/>
<path fill="#e25237" d="M26 86h232v68h-232z"/><path fill="#0b0a0a" d="{letters('MATH', 39, 95, 206, 50)}"/></g>
<text x="26" y="181">f64, one thread, Apple M4</text><g id="t"></g></svg>
<script>
const rows = {data}, left = 356, wide = 400, top0 = 42, step = 34, dot = 2;
const most = Math.max(...rows.flatMap(r => [r.hematite, r.numpy]));
const B = [0,32,8,40,2,34,10,42,48,16,56,24,50,18,58,26,12,44,4,36,14,46,6,38,60,28,52,20,62,30,54,22,3,35,11,43,1,33,9,41,51,19,59,27,49,17,57,25,15,47,7,39,13,45,5,37,63,31,55,23,61,29,53,21].map(v => (v + .5) / 64);
const g = document.getElementById("c").getContext("2d"), t = document.getElementById("t");
g.scale(2, 2);
const say = (x, y, s, fill, end) => {{ const e = document.createElementNS("http://www.w3.org/2000/svg", "text"); e.setAttribute("x", x); e.setAttribute("y", y); e.style.fill = fill; if (end) e.setAttribute("text-anchor", "end"); e.textContent = s; t.append(e); }};
// Dots get denser towards the end of a bar. The last columns are solid, so the length stays exact.
const bar = (x, y, w, h, ink, low, high) => {{
  g.fillStyle = ink;
  const columns = Math.round(w / dot);
  for (let c = 0; c < columns; c++) for (let r = 0; r < h / dot; r++)
    if (c >= columns - 2 || low + (high - low) * c / columns > B[(r & 7) * 8 + (c & 7)]) g.fillRect(x + c * dot, y + r * dot, dot, dot);
}};
bar(left, 21, 12, 10, "#e25237", 1, 1); say(left + 18, 31, "hematite", "#e9e4da");
bar(left + 102, 21, 12, 10, "#9c9790", 1, 1); say(left + 120, 31, "numpy", "#e9e4da");
say({WIDTH - 26}, 31, "shorter is faster", "#9c9790", true);
rows.forEach((r, i) => {{
  const y = top0 + i * step;
  say(left - 12, y + 18, r.name, "#e9e4da", true);
  const a = wide * r.hematite / most, b = wide * r.numpy / most;
  bar(left, y, a, 12, "#e25237", .55, 1.05); say(left + a + 8, y + 11, r.hematite.toFixed(2) + " ms", "#e9e4da");
  bar(left, y + 14, b, 10, "#9c9790", .3, .75); say(left + b + 8, y + 24, r.numpy.toFixed(2), "#9c9790");
}});
say(left, 193, "one call on 1024 × 1024 values", "#9c9790");
</script>"""


def main():
    report = json.loads((ROOT / "benchmarks/results/apple-m4-functions.json").read_text())
    rows = [dict(name=r["function"], hematite=statistics.median(r["head_us"]) / 1000, numpy=statistics.median(r["numpy_us"]) / 1000)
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
