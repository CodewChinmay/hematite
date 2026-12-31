"""Compare every 101st pair with independent Decimal reduction and series."""
import math
import struct
import subprocess
import sys
from decimal import Decimal, getcontext, localcontext


def atan_inverse(n):
    term = Decimal(1) / n
    total = term
    for i in range(1, 400):
        term /= -n * n
        updated = total + term / (2 * i + 1)
        if updated == total:
            return total
        total = updated
    raise ArithmeticError("arctangent did not converge")


# Machin's formula. Keep at least 90 decimal places after reducing max f64.
with localcontext() as ctx:
    ctx.prec = 410
    half_pi = 8 * atan_inverse(5) - 2 * atan_inverse(239)


def reference(x):
    with localcontext() as ctx:
        ctx.prec = 410
        n = (Decimal(x) / half_pi).to_integral_value()
        r = Decimal(x) - n * half_pi
        quadrant = int(n % 4)
    s = ds = +r
    c = dc = Decimal(1)
    z = -s * s
    for k in range(2, 100, 2):
        ds = ds * z / (k * (k + 1))
        dc = dc * z / (k * (k - 1))
        if s + ds == s and c + dc == c:
            return ((s, c), (c, -s), (-s, -c), (-c, s))[quadrant]
        s += ds
        c += dc
    raise ArithmeticError("series did not converge")


def unpack(bits):
    return struct.unpack(">d", int(bits).to_bytes(8, "big"))[0]


def main():
    getcontext().prec = 80
    sin1, cos1 = reference(1)
    assert abs(sin1 - Decimal("0.84147098480789650665250232163029899962256306079837")) < Decimal("1e-50")
    assert abs(cos1 - Decimal("0.54030230586813971740093660744297660373231042061792")) < Decimal("1e-50")
    huge_sin, _ = reference(sys.float_info.max)
    assert abs(huge_sin - Decimal("0.00496195478918406179050267119707470575076469995679")) < Decimal("1e-50")
    count = int(sys.argv[1])
    rows = iter(subprocess.check_output(["build/check-sincos", str(count)], text=True).splitlines())
    for group in ("pi/4", "10", "8192", "near multiples", "large", "subnormal"):
        for width in (64, 32):
            worst = [Decimal(0), Decimal(0)]
            for i in range(0, count, 101):
                x, s, c = map(unpack, next(rows).split())
                for j, exact in enumerate(reference(x)):
                    nearest = float(exact)
                    if width == 32:
                        nearest = struct.unpack(">f", struct.pack(">f", nearest))[0]
                        spacing = max(2.0 ** -149, math.ulp(nearest) * 2**29)
                    else:
                        spacing = math.ulp(nearest)
                    y = (s, c)[j]
                    error = abs(Decimal(y) - exact) / Decimal(spacing)
                    assert error <= 1, (x, y, error)
                    worst[j] = max(worst[j], error)
            steps = int(next(rows))
            print(f"f{width} {group}: {count} scalar pairs (max {steps} steps), "
                  f"{(count + 100) // 101} Decimal pairs (sin {worst[0]:.8f}, cos {worst[1]:.8f} ulp)")
    assert next(rows, None) is None


if __name__ == "__main__":
    main()
