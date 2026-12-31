"""Check every 101st result against Decimal. The stride is coprime to both exponent counts."""
import math
import struct
import subprocess
import sys
from decimal import Decimal, getcontext


def unpack(bits):
    return struct.unpack(">d", int(bits).to_bytes(8, "big"))[0]


getcontext().prec = 80
count = int(sys.argv[1])
rows = iter(subprocess.check_output(["build/check-log", str(count)], text=True).splitlines())
for group in ("near one", "0.5 to 2", "0.001 to 1000", "normal", "subnormal"):
    for width in (64, 32):
        worst = Decimal(0)
        for i in range(0, count, 101):
            x, y = map(unpack, next(rows).split())
            exact = Decimal(x).ln()
            nearest = float(exact)
            if width == 32:
                nearest = struct.unpack(">f", struct.pack(">f", nearest))[0]
                spacing = max(2.0 ** -149, math.ulp(nearest) * 2**29)
            else:
                spacing = math.ulp(nearest)
            error = abs(Decimal(y) - exact) / Decimal(spacing)
            assert error <= 1, (x, y, error)
            worst = max(worst, error)
        steps = int(next(rows))
        print(f"log f{width} {group}: {count} scalar checks (max {steps} steps), "
              f"{(count + 100) // 101} Decimal checks (max {worst:.8f} ulp)")
assert next(rows, None) is None
