"""Compare einsum with NumPy on random letters, sizes and strided views, and on texts that both or only Hematite refuse.

Whole numbers must agree exactly. Normal draws may differ by LIMITS times the einsum of the absolute values, computed in f64.
"""

import io
import subprocess

import numpy as np

ROUNDS = 3000
LIMITS = {np.dtype("f8"): 1e-14, np.dtype("f4"): 1e-6}
LETTERS = "ijkXYz"

# Text and shapes. NumPy refuses these as well.
REFUSED = [("ij->ii", [(2, 3)]), ("ij->k", [(2, 3)]), ("ij->i", [(2,)]), ("i->i", [(2, 3)]), ("ii->i", [(2, 3)]), ("ij,jk->ik", [(2, 3), (2, 3)]),
           ("ij,jk->ik", [(2, 3)]), ("ij->i", [(2, 3), (2, 3)]), ("i1->i", [(2, 3)]), ("ij-i", [(2, 3)]), ("ij->i->j", [(2, 3)]), ("ij->i,j", [(2, 3)])]
# These work in NumPy. docs/API.md names each of them.
LEFT_OUT = [("ij,jk", [(2, 3), (3, 2)]), ("...ij->...ji", [(2, 2, 3)]), ("i,j,k->ijk", [(2,), (2,), (2,)]), ("ij,j->i", [(2, 3), (1,)])]


def npy(x):
    out = io.BytesIO()
    np.save(out, x)
    return out.getvalue()


def record(text, arrays, layouts):
    """The bytes of one case. `arrays` are the dense bases of views that `layouts` describe."""
    out = bytes([arrays[0].itemsize, len(text)]) + text.encode() + bytes([len(arrays)])
    for x, (order, steps) in zip(arrays, layouts, strict=True):
        body = npy(x)
        out += bytes([x.ndim, *order, *(s + 8 for s in steps)]) + len(body).to_bytes(8, "little") + body
    return out


def random_case(rng):
    sizes = {c: int(rng.integers(1, 7)) if rng.random() > .04 else 0 for c in LETTERS}
    letters = list(LETTERS[:rng.integers(1, len(LETTERS) + 1)])
    names = ["".join(rng.choice(letters, rng.integers(0, 5))) for _ in range(rng.integers(1, 3))]
    used = sorted(set("".join(names)))
    output = "".join(c for c in rng.permutation(used) if rng.random() < .5) if used else ""
    text = ",".join(names) + "->" + output
    whole, kind = rng.random() < .5, rng.choice(["f4", "f8"])
    bases, layouts, views = [], [], []
    for name in names:
        order = rng.permutation(len(name)).tolist()
        steps = rng.choice([1, 1, -1, 2, -2], len(name)).tolist()
        shape = [0] * len(name)
        for axis, step, c in zip(order, steps, name):
            shape[axis] = sizes[c] * abs(step)
        x = rng.integers(-8, 9, shape) if whole else rng.standard_normal(shape)
        x = np.asarray(x, dtype=kind)
        bases.append(x)
        layouts.append((order, steps))
        views.append(x.transpose(order)[tuple(slice(None, None, s) for s in steps)])
    return text, whole, bases, layouts, views


def results(records):
    raw = subprocess.run(["build/einsum-check"], input=b"".join(records), check=True, capture_output=True).stdout
    at = 0
    while at < len(raw):
        size = int.from_bytes(raw[at:at + 8], "little")
        yield np.load(io.BytesIO(raw[at + 8:at + 8 + size])) if size else None
        at += 8 + size


def main():
    rng = np.random.default_rng(20261231)
    cases = [random_case(rng) for _ in range(ROUNDS)]
    refused = [(text, [np.ones(s) for s in shapes]) for text, shapes in REFUSED + LEFT_OUT]
    records = [record(text, bases, layouts) for text, _, bases, layouts, _ in cases]
    records += [record(text, xs, [(range(x.ndim), [1] * x.ndim) for x in xs]) for text, xs in refused]
    got = list(results(records))
    assert len(got) == len(records)

    worst, exact = dict.fromkeys(LIMITS, 0.0), 0
    for (text, whole, _, _, views), z in zip(cases, got):
        assert z is not None, text
        wide = [v.astype("f8") for v in views]
        want = np.einsum(text, *wide)
        assert z.dtype == views[0].dtype and z.shape == want.shape, (text, z.shape, want.shape)
        if whole:
            np.testing.assert_array_equal(z, want, err_msg=text)
            exact += 1
            continue
        scale = np.einsum(text, *map(np.abs, wide))
        gap = np.abs(z - want)
        assert not gap[scale == 0].any(), text
        error = np.max(gap[scale > 0] / scale[scale > 0], initial=0)
        worst[z.dtype] = max(worst[z.dtype], error)
        assert error <= LIMITS[z.dtype], (text, z.dtype, error)

    for i, ((text, xs), z) in enumerate(zip(refused, got[ROUNDS:])):
        assert z is None, text
        try:
            np.einsum(text, *xs)
            accepted = True
        except ValueError:
            accepted = False
        assert accepted == (i >= len(REFUSED)), text
    print(f"einsum: {exact} cases exact and {ROUNDS - exact} within limits, {len(refused)} refused, "
          + ", ".join(f"worst scaled error {error:.1e} in {kind}" for kind, error in worst.items()))


if __name__ == "__main__":
    main()
