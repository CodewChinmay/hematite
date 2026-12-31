"""Compare one in every hundred exp results with 80-digit Decimal."""
import math
import struct
import subprocess
import sys
from decimal import Decimal, getcontext


def unpack(bits):
    return struct.unpack(">d", int(bits).to_bytes(8, "big"))[0]


getcontext().prec = 80
count = int(sys.argv[1])
rows = subprocess.check_output(["build/check-exp", str(count)], text=True).splitlines()
assert len(rows) == 5 * ((count + 99) // 100)
worst = Decimal(0)
for row in rows:
    x, y, scalar = map(unpack, row.split())
    exact = Decimal(x).exp()
    nearest = float(exact)
    if math.isinf(nearest):
        assert y == scalar == nearest, row
        continue
    error = abs(Decimal(y) - exact) / Decimal(math.ulp(nearest))
    assert error <= 1, (x, y, error)
    worst = max(worst, error)
print(f"exp: {5 * count} scalar checks, {len(rows)} Decimal checks, max {worst:.8f} ulp")
