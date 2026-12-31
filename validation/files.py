"""Independent byte exchange and fixed-stream distribution checks."""

import io
import json
import math
from pathlib import Path
import subprocess
import warnings
import zipfile

import numpy as np


BINARY = Path("build/files").resolve()


def encode(a):
    f = io.BytesIO()
    np.save(f, a, allow_pickle=False)
    return f.getvalue()


def run(mode, payload=b""):
    data = subprocess.check_output([BINARY, mode], input=payload, timeout=30)
    f = io.BytesIO(data)
    if np.lib.format.read_magic(f) != (1, 0):
        raise AssertionError("wrong NPY version")
    f.seek(0)
    x = np.load(f, allow_pickle=False)
    if x.dtype.str != "<f8" or not x.flags.c_contiguous or f.read():
        raise AssertionError("unexpected dtype, layout or trailing bytes")
    return x


# The safetensors format, written from its description and without the package.
KINDS = {"F32": "<f4", "F64": "<f8"}


def pack(header, data=b""):
    text = header if isinstance(header, bytes) else json.dumps(header).encode()
    return len(text).to_bytes(8, "little") + text + data


def write_tensors(tensors, kind, rng, ascii_names):
    """Values in one random order, and the header in another, with metadata and without alignment."""
    header, data = {}, b""
    for k in rng.permutation(len(tensors)):
        name, x = list(tensors.items())[k]
        header[name] = {"dtype": kind, "shape": x.shape, "data_offsets": [len(data), len(data) + x.nbytes]}
        data += x.tobytes()
    names = [list(header)[k] for k in rng.permutation(len(header))]
    order = {"__metadata__": {"format": "np", "é": "\n"}} | {name: header[name] for name in names}
    text = json.dumps(order, ensure_ascii=ascii_names).encode() + b" " * int(rng.integers(0, 8))
    return pack(text, data), names


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise AssertionError("repeated key")
    return dict(pairs)


def read_tensors(raw, kind):
    start = 8 + int.from_bytes(raw[:8], "little")
    if start % 8 or raw[8:9] != b"{":
        raise AssertionError("unaligned values or wrong first byte")
    out, at = {}, start
    for name, item in json.loads(raw[8:start].decode(), object_pairs_hook=unique).items():
        first, last = (start + x for x in item.pop("data_offsets"))
        shape = item.pop("shape")
        if item != {"dtype": kind} or first != at or last - first != math.prod(shape) * int(KINDS[kind][2]):
            raise AssertionError(f"wrong entry for {name!r}")
        out[name] = np.frombuffer(raw[first:last], dtype=KINDS[kind]).reshape(shape)
        at = last
    if at != len(raw):
        raise AssertionError("bytes that no tensor owns")
    return out


def random_model(kind, rng):
    """Random bits, so NaN payloads and signed zeros too. Always a scalar, an empty tensor and unusual names."""
    names = ["layer.0.weight", "", "é 😀", 'quote " and \\', "\n\t\0\x7f", "a/b", "dtype", "__metadata", "0"]
    shapes = [(), (2, 0, 3), (1,) * 64, (17, 3, 4)]
    while len(shapes) < len(names):
        shapes.append(tuple(map(int, rng.integers(0, 6, size=rng.integers(1, 5)))))
    size = int(KINDS[kind][2])
    out = {n: np.frombuffer(rng.bytes(size * math.prod(s)), dtype=KINDS[kind]).reshape(s) for n, s in zip(names, shapes)}
    out["special"] = np.array([-0.0, np.nan, np.inf, -np.inf], dtype=KINDS[kind])
    return out


def same_tensors(got, want):
    if got.keys() != want.keys():
        raise AssertionError(f"{list(got)} is not {list(want)}")
    for name, x in want.items():
        if got[name].dtype != x.dtype or got[name].shape != x.shape or got[name].tobytes() != x.tobytes():
            raise AssertionError(f"{name!r} changed")


def refuse(mode, payload):
    result = subprocess.run([BINARY, mode], input=payload, capture_output=True, timeout=10)
    if result.returncode != 1 or b"hematite.Error" not in result.stderr or result.stdout:
        raise AssertionError(f"expected typed rejection, got {result}")


def safetensors(rng):
    files = 0
    for kind in KINDS:
        for turn in range(16):
            model = random_model(kind, rng)
            raw, names = write_tensors(model, kind, rng, turn % 2 == 0)
            got = read_tensors(subprocess.check_output([BINARY, kind], input=raw, timeout=30), kind)
            same_tensors(got, model)
            if list(got) != names[::-1]:
                raise AssertionError("the tensors are not in the order of the header")
            files += 1

    def entry(shape, first, last, kind="F64"):
        return {"dtype": kind, "shape": shape, "data_offsets": [first, last]}

    good, data = entry([1], 0, 8), bytes(16)
    bad = [pack({"a": good}, data), pack({"a": good, "b": good}, data), pack({"a": good, "b": entry([1], 4, 12)}, data),
           pack({"a": entry([2], 0, 8)}, data[:8]), pack({"a": entry([1], 8, 0)}, data[:8]), pack({"a": entry([1], 0, 8)}),
           pack({"a": entry([2**60], 0, 2**63)}, data), pack({"a": entry([2**32, 2**32], 0, 0)}),
           pack({"a": entry([2], 0, 8, "F32")}, data[:8]), pack({"a": entry([1], 0, 8, "I64")}, data[:8]),
           pack(b'{"a":%s,"\\u0061":%s}' % ((json.dumps(entry([0], 0, 0)).encode(),) * 2)),
           pack(b'{"a":' + b"[" * 100_000), pack(b"{")[:-1], (2**64 - 1).to_bytes(8, "little") + b"{}", b""]
    for payload in bad:
        refuse("F64", payload)
    print(f"safetensors: {files} exact round trips and {len(bad)} typed rejections")


class Pipe(io.BytesIO):
    """A stream without a position, for which zipfile writes the sizes after the bytes."""

    def seekable(self):
        return False

    def tell(self):
        raise io.UnsupportedOperation

    seek = tell


def write_npz(arrays, form):
    f = Pipe() if form == "pipe" else io.BytesIO()
    limits = zipfile.ZIP64_LIMIT, zipfile.ZIP_FILECOUNT_LIMIT
    if form == "zip64":
        # With these limits Python writes zip64 records for a small file.
        zipfile.ZIP64_LIMIT, zipfile.ZIP_FILECOUNT_LIMIT = 10, 1
    try:
        (np.savez_compressed if form == "compressed" else np.savez)(f, **arrays)
    finally:
        zipfile.ZIP64_LIMIT, zipfile.ZIP_FILECOUNT_LIMIT = limits
    return f.getvalue()


def read_npz(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if z.testzip() is not None or any(i.date_time != (1980, 1, 1, 0, 0, 0) or i.compress_type for i in z.infolist()):
            raise AssertionError("wrong checksum, date or compression")
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        return {name: f[name] for name in f.files}


def npz(rng):
    files = 0
    for mode, kind in (("npz32", "<f4"), ("npz64", "<f8")):
        size = int(kind[2])
        for form in ("stored", "compressed", "pipe", "zip64"):
            for _ in range(4):
                names = ["w", "", "é 😀", "a/b", "x.npy", 'quote " and \\', "large", "zeros"]
                shapes = [(), (2, 0, 3), (1,) * 32]
                shapes += [tuple(map(int, rng.integers(1, 6, size=rng.integers(1, 5)))) for _ in range(3)] + [(150, 200)]
                arrays = {n: np.frombuffer(rng.bytes(size * math.prod(s)), dtype=kind).reshape(s) for n, s in zip(names, shapes)}
                arrays["zeros"] = np.zeros((400, 300), dtype=kind)
                raw = write_npz(arrays, form)
                got = read_npz(subprocess.check_output([BINARY, mode], input=raw, timeout=30))
                same_tensors(got, arrays)
                if list(got) != list(arrays)[::-1]:
                    raise AssertionError("the arrays are not in the order of the file")
                files += 1

    x = np.arange(12.0).reshape(3, 4)
    others = {"i": np.arange(3), "b": np.ones(2, bool), "s": np.array(["é"]), "f": np.float32(1), "o": np.asfortranarray(x)}
    for form in ("stored", "compressed", "pipe", "zip64"):
        mixed = write_npz({"x": x} | others, form)
        np.testing.assert_array_equal(run("npz-first", mixed), x, strict=True)
        refuse("npz64", mixed)
        for name in others:
            refuse("npz-first", write_npz({name: others[name]}, form))

    # More files than a short record can count.
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("x.npy", encode(x))
        for k in range(70_000):
            z.writestr(str(k), b"")
    np.testing.assert_array_equal(run("npz-first", f.getvalue()), x, strict=True)

    good = encode(x)
    bad = [write_npz({"x": x}, "stored")[:-1], b"", good]
    for method in (zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
        f = io.BytesIO()
        with zipfile.ZipFile(f, "w", method) as z:
            z.writestr("x.npy", good)
        bad.append(f.getvalue())
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w") as z, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z.writestr("x.npy", good)
        z.writestr("x.npy", good)
    bad.append(f.getvalue())
    for payload in bad:
        refuse("npz64", payload)
    print(f"npz: {files} exact round trips, 4 mixed files, 70001 files in one archive and {len(bad) + 4 * (len(others) + 1)} typed rejections")


def main():
    rng = np.random.default_rng(42)
    shapes = [(), (0,), (2, 0, 3), (3, 5), (1,) * 64, (17, 3, 4)]
    for _ in range(32):
        shapes.append(tuple(map(int, rng.integers(1, 6, size=rng.integers(1, 6)))))
    for shape in shapes:
        x = np.frombuffer(rng.bytes(8 * int(np.prod(shape))), dtype="<f8").reshape(shape)
        got = run("reverse", encode(x))
        want = x[..., ::-1] if shape else x
        np.testing.assert_array_equal(got.view(np.uint64), want.view(np.uint64), strict=True)

    valid = encode(np.array([1.0, 2.0]))
    bad = [encode(np.ones(2, dtype=d)) for d in (">f8", "<f4", "i4", "u8", "c16")]
    bad += [encode(np.asfortranarray(np.ones((3, 4)))), valid[:-1], valid + b"x",
            valid.replace(b"<f8", b"|O ")]
    for payload in bad:
        refuse("reverse", payload)
    print(f"npy: {len(shapes)} exact round trips and {len(bad)} typed rejections")
    safetensors(rng)
    npz(rng)

    # Deterministic sanity checks, not a statistical certification of the generator.
    for mode, mean, var in (("normal", 0.0, 1.0), ("uniform", 0.5, 1 / 12)):
        x = run(mode)
        np.testing.assert_array_equal(x, run(mode))
        if x.shape != (65536,) or not np.isfinite(x).all():
            raise AssertionError("wrong sample size or nonfinite samples")
        if mode == "uniform" and (x.min() < 0 or x.max() >= 1):
            raise AssertionError("sample outside [0, 1)")
        np.testing.assert_allclose(x.mean(), mean, rtol=0, atol=0.02 * np.sqrt(var))
        np.testing.assert_allclose(x.var(), var, rtol=0.04, atol=0)
        print(f"{mode}: {x.size} draws, mean={x.mean():.7f}, variance={x.var():.7f}")


if __name__ == "__main__":
    main()
