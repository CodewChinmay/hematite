"""Count static NumPy calls in pinned PyPI source archives. Never extract or import them."""
import ast
from collections import Counter
import hashlib
import io
import json
import tarfile
import urllib.request

import numpy as np

SOURCES = {
    "scikit-learn/1.6.1": ("sklearn", "b4fc2525eca2c69a59260f583c56a7557c6ccdf8deafdba6e060f94c1c59738e"),
    "scikit-image/0.25.0": ("skimage", "58d94fea11b6b3306b3770417dc1cbca7fa9bcbd6a13945d7910399c88c2018c"),
    "matplotlib/3.10.0": ("lib/matplotlib", "b886d02a581b96704c9d1ffe55709e49b4d2d52709ccebc4be42db856e511278"),
    "statsmodels/0.14.4": ("statsmodels", "5d69e0f39060dc72c067f9bb6e8033b6dccdb0bae101d76a7ef0bcc94e898b67"),
}


def calls(tree):
    aliases = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for item in node.names:
                aliases[item.asname or item.name.split('.')[0]] = item.name if item.asname else item.name.split('.')[0]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            for item in node.names:
                aliases[item.asname or item.name] = f"{node.module}.{item.name}"

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        parts = []
        while isinstance(func, ast.Attribute):
            parts.append(func.attr)
            func = func.value
        if isinstance(func, ast.Name):
            path = ".".join([aliases.get(func.id, ""), *reversed(parts)])
            if path.startswith("numpy."):
                yield path[6:]


def count(project, root, digest):
    with urllib.request.urlopen(f"https://pypi.org/pypi/{project}/json") as response:
        source, = (f for f in json.load(response)["urls"] if f["packagetype"] == "sdist")
    with urllib.request.urlopen(source["url"]) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{project}: unexpected archive")
    counts = Counter()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            path = member.name.partition("/")[2]
            if not (member.isfile() and path.startswith(root + "/") and path.endswith(".py")):
                continue
            if "tests" in path.split("/") or path.split("/")[-1].startswith("test_"):
                continue
            counts.update(calls(ast.parse(archive.extractfile(member).read(), filename=path)))
    return counts


if __name__ == "__main__":
    if np.__version__ != "2.6.0":
        raise SystemExit("Use NumPy 2.6.0")
    public = set()
    for module in (np, np.linalg, np.fft, np.random, np.ma):
        for name in module.__all__:
            obj = getattr(module, name)
            if callable(obj) and not isinstance(obj, type):
                public.add(f"{module.__name__}.{name}"[6:])
    totals = sum((count(p, *args) for p, args in SOURCES.items()), Counter())
    ranked = sorted(public & totals.keys(), key=lambda key: (-totals[key], key))
    print("rank,function,calls")
    for rank, name in enumerate(ranked[:100], 1):
        print(f"{rank},{name},{totals[name]}")
